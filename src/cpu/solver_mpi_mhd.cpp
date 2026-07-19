#include "solver_mhd.hpp"

#include "boundary_mhd.hpp"
#include "cases_mhd.hpp"
#include "constants_mhd.hpp"
#include "domain_mhd.hpp"
#include "io_mhd.hpp"
#include "mpi_domain_mhd.hpp"
#include "row_fused_mhd.hpp"
#include "timestep_mhd.hpp"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "timer.hpp"

namespace solver_mhd {
namespace {

constexpr int NCOMP = 9;

// The Cartesian-topology decomposition (MpiDomainMHD2D + make_mpi_domain_2d) now
// lives in mpi_domain_mhd.hpp, mirroring Euler's mpi_domain_euler.hpp.

inline std::vector<double>* field_ptrs(MHDGrid2D& g, std::vector<double>* (&fp)[NCOMP]) {
    fp[0] = &g.rho_data(); fp[1] = &g.mx_data(); fp[2] = &g.my_data();
    fp[3] = &g.mz_data();  fp[4] = &g.by_data(); fp[5] = &g.bz_data();
    fp[6] = &g.E_data();   fp[7] = &g.bx_data(); fp[8] = &g.psi_data();
    return *fp;
}

// Persistent halo channels: neighbors, tags, buffers and message sizes are
// identical every step, so the eight requests are created once with
// MPI_Send_init/MPI_Recv_init and each exchange is just Startall + Waitall
// (no per-step request setup). MPI_PROC_NULL neighbors are legal no-ops.
struct HaloBuffers {
    std::vector<double> x_send_w, x_send_e, x_recv_w, x_recv_e;
    std::vector<double> y_send_s, y_send_n, y_recv_s, y_recv_n;
    MPI_Request x_req[4]{};
    MPI_Request y_req[4]{};

    void init(const MHDGrid2D& g, const MpiDomainMHD2D& dom) {
        const std::size_t x_per = static_cast<std::size_t>(g.total_ny()) * g.ng();
        const std::size_t y_per = static_cast<std::size_t>(g.ng()) * g.total_nx();
        const std::size_t x_total = x_per * NCOMP;
        const std::size_t y_total = y_per * NCOMP;
        x_send_w.resize(x_total); x_send_e.resize(x_total);
        x_recv_w.resize(x_total); x_recv_e.resize(x_total);
        y_send_s.resize(y_total); y_send_n.resize(y_total);
        y_recv_s.resize(y_total); y_recv_n.resize(y_total);

        MPI_Recv_init(x_recv_e.data(), x_total, MPI_DOUBLE, dom.east, 20,
                      dom.cart_comm, &x_req[0]);
        MPI_Recv_init(x_recv_w.data(), x_total, MPI_DOUBLE, dom.west, 21,
                      dom.cart_comm, &x_req[1]);
        MPI_Send_init(x_send_w.data(), x_total, MPI_DOUBLE, dom.west, 20,
                      dom.cart_comm, &x_req[2]);
        MPI_Send_init(x_send_e.data(), x_total, MPI_DOUBLE, dom.east, 21,
                      dom.cart_comm, &x_req[3]);
        MPI_Recv_init(y_recv_n.data(), y_total, MPI_DOUBLE, dom.north, 10,
                      dom.cart_comm, &y_req[0]);
        MPI_Recv_init(y_recv_s.data(), y_total, MPI_DOUBLE, dom.south, 11,
                      dom.cart_comm, &y_req[1]);
        MPI_Send_init(y_send_s.data(), y_total, MPI_DOUBLE, dom.south, 10,
                      dom.cart_comm, &y_req[2]);
        MPI_Send_init(y_send_n.data(), y_total, MPI_DOUBLE, dom.north, 11,
                      dom.cart_comm, &y_req[3]);
    }

    void free_requests() {
        for (auto& r : x_req) MPI_Request_free(&r);
        for (auto& r : y_req) MPI_Request_free(&r);
    }
};

// Halo exchange. Like Euler's batched exchange, all 9 MHD components are packed
// into a single message per direction (vs a naive one message per field) --
// fewer/larger transfers. Both faces pack the full column/row extent so corner
// ghosts are filled by the x-then-y sweep; unpack is guarded on MPI_PROC_NULL
// like Euler so a physical (non-periodic) boundary leaves its ghosts for the
// outflow BC to fill.
inline void begin_exchange_field_x(MHDGrid2D& g, HaloBuffers& halo) {
    const int ng  = g.ng();
    const int ib  = g.i_begin();
    const int ie  = g.i_end();
    const int tnx = g.total_nx();
    const int tny = g.total_ny();
    const std::size_t per = static_cast<std::size_t>(tny) * ng;

    std::vector<double>* fp[NCOMP]; field_ptrs(g, fp);
    auto pack = [&](int i0, std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ src = fp[v]->data();
            double* __restrict__ dst = buf.data() + v * per;
            for (int r = 0; r < tny; ++r)
                for (int gi = 0; gi < ng; ++gi)
                    dst[static_cast<std::size_t>(r)*ng + gi] =
                        src[static_cast<std::size_t>(r)*tnx + i0 + gi];
        }
    };

    pack(ib,      halo.x_send_w);
    pack(ie - ng, halo.x_send_e);

    MPI_Startall(4, halo.x_req);
}

inline void finish_exchange_field_x(MHDGrid2D& g, const MpiDomainMHD2D& dom,
                                    HaloBuffers& halo) {
    MPI_Waitall(4, halo.x_req, MPI_STATUSES_IGNORE);

    const int ng  = g.ng();
    const int ie  = g.i_end();
    const int tnx = g.total_nx();
    const int tny = g.total_ny();
    const std::size_t per = static_cast<std::size_t>(tny) * ng;

    std::vector<double>* fp[NCOMP]; field_ptrs(g, fp);
    auto unpack = [&](int i0, const std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ src = buf.data() + v * per;
            double* __restrict__ dst = fp[v]->data();
            for (int r = 0; r < tny; ++r)
                for (int gi = 0; gi < ng; ++gi)
                    dst[static_cast<std::size_t>(r)*tnx + i0 + gi] =
                        src[static_cast<std::size_t>(r)*ng + gi];
        }
    };
    if (dom.east != MPI_PROC_NULL) unpack(ie, halo.x_recv_e);
    if (dom.west != MPI_PROC_NULL) unpack(0,  halo.x_recv_w);
}

inline void exchange_field_x(MHDGrid2D& g, const MpiDomainMHD2D& dom,
                             HaloBuffers& halo) {
    begin_exchange_field_x(g, halo);
    finish_exchange_field_x(g, dom, halo);
}

inline void begin_exchange_field_y(MHDGrid2D& g, HaloBuffers& halo) {
    const int ng  = g.ng();
    const int jb  = g.j_begin();
    const int je  = g.j_end();
    const int tnx = g.total_nx();
    const std::size_t per = static_cast<std::size_t>(ng) * tnx;

    std::vector<double>* fp[NCOMP]; field_ptrs(g, fp);
    auto pack = [&](int row0, std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ src =
                fp[v]->data() + static_cast<std::size_t>(row0) * tnx;
            std::copy_n(src, per, buf.begin() + static_cast<std::ptrdiff_t>(v * per));
        }
    };

    pack(jb,      halo.y_send_s);
    pack(je - ng, halo.y_send_n);

    MPI_Startall(4, halo.y_req);
}

inline void finish_exchange_field_y(MHDGrid2D& g, const MpiDomainMHD2D& dom,
                                    HaloBuffers& halo) {
    MPI_Waitall(4, halo.y_req, MPI_STATUSES_IGNORE);

    const int ng  = g.ng();
    const int je  = g.j_end();
    const int tnx = g.total_nx();
    const std::size_t per = static_cast<std::size_t>(ng) * tnx;

    std::vector<double>* fp[NCOMP]; field_ptrs(g, fp);
    auto unpack = [&](int row0, const std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v) {
            double* __restrict__ dst =
                fp[v]->data() + static_cast<std::size_t>(row0) * tnx;
            std::copy_n(buf.begin() + static_cast<std::ptrdiff_t>(v * per), per, dst);
        }
    };
    if (dom.north != MPI_PROC_NULL) unpack(je, halo.y_recv_n);
    if (dom.south != MPI_PROC_NULL) unpack(0,  halo.y_recv_s);
}

inline void exchange_field_y(MHDGrid2D& g, const MpiDomainMHD2D& dom,
                             HaloBuffers& halo) {
    begin_exchange_field_y(g, halo);
    finish_exchange_field_y(g, dom, halo);
}

inline void exchange_halo_2d(MHDGrid2D& g, const MpiDomainMHD2D& dom,
                             HaloBuffers& halo) {
    exchange_field_x(g, dom, halo);
    exchange_field_y(g, dom, halo);
}

inline void pack_interior(const std::vector<double>& src, const MHDGrid2D& g,
                          std::vector<double>& out) {
    const int nx = g.nx(), ny = g.ny();
    const int ib = g.i_begin(), jb = g.j_begin();
    const int tnx = g.total_nx();
    out.resize(static_cast<std::size_t>(nx) * ny);
    for (int j = 0; j < ny; ++j) {
        const std::size_t s0 = static_cast<std::size_t>(jb + j) * tnx + ib;
        std::copy_n(src.begin() + static_cast<std::ptrdiff_t>(s0), nx,
                    out.begin() + static_cast<std::ptrdiff_t>(j) * nx);
    }
}
// Mirror Euler's gather_and_write_2d: place a rank's interior block into the
// global grid's haloed component array (interior starts at i_begin/j_begin).
inline void place_block(std::vector<double>& dst, const MHDGrid2D& global,
                        const std::vector<double>& block,
                        int i_off, int j_off, int nx_b, int ny_b) {
    const int ib  = global.i_begin();
    const int jb  = global.j_begin();
    const int tnx = global.total_nx();
    for (int j = 0; j < ny_b; ++j) {
        const std::size_t s0 = static_cast<std::size_t>(j * nx_b);
        const std::size_t d0 = static_cast<std::size_t>(jb + j_off + j) * tnx + ib + i_off;
        std::copy_n(block.begin() + static_cast<std::ptrdiff_t>(s0), nx_b,
                    dst.begin() + static_cast<std::ptrdiff_t>(d0));
    }
}

static void gather_and_write_2d(const MHDGrid2D& g, const ConfigMHD& p,
                             const MpiDomainMHD2D& dom, int idx, double t) {
    const int lnx = g.nx(), lny = g.ny();
    const int cnt = lnx * lny;
    std::vector<double> s[NCOMP];
    // CSV component order [rho, mx, my, mz, E, bx, by, bz, psi] -- this is the
    // serial write_csv order, NOT the halo-exchange order in field_ptrs().
    pack_interior(g.rho_data(), g, s[0]);
    pack_interior(g.mx_data(),  g, s[1]);
    pack_interior(g.my_data(),  g, s[2]);
    pack_interior(g.mz_data(),  g, s[3]);
    pack_interior(g.E_data(),   g, s[4]);
    pack_interior(g.bx_data(),  g, s[5]);
    pack_interior(g.by_data(),  g, s[6]);
    pack_interior(g.bz_data(),  g, s[7]);
    pack_interior(g.psi_data(), g, s[8]);

    if (dom.rank == 0) {
        // Reconstruct a full global grid and reuse the serial writer, exactly
        // like Euler's gather_and_write_2d. The box-extent constructor gives
        // dx=(x_max-x_min)/nx, matching serial bit-for-bit.
        MHDGrid2D global(p.nx, p.ny, g.ng(),
                         p.x_min, p.x_max, p.y_min, p.y_max);
        // Grid component arrays in CSV (s[]) order, not field_ptrs() order.
        std::vector<double>* gp[NCOMP] = {
            &global.rho_data(), &global.mx_data(), &global.my_data(),
            &global.mz_data(),  &global.E_data(),  &global.bx_data(),
            &global.by_data(),  &global.bz_data(), &global.psi_data()};
        for (int v = 0; v < NCOMP; ++v)
            place_block(*gp[v], global, s[v],
                        dom.subdomain.i_offset, dom.subdomain.j_offset, lnx, lny);
        for (int r = 1; r < dom.size; ++r) {
            const int rc = dom.all_nx_local[r] * dom.all_ny_local[r];
            std::vector<double> blk(rc);
            for (int v = 0; v < NCOMP; ++v) {
                MPI_Recv(blk.data(), rc, MPI_DOUBLE, r, 30 + v, dom.cart_comm, MPI_STATUS_IGNORE);
                place_block(*gp[v], global, blk,
                            dom.all_i_offset[r], dom.all_j_offset[r],
                            dom.all_nx_local[r], dom.all_ny_local[r]);
            }
        }
        const auto gas = make_mhd_gas_constants(p.gamma);
        const std::string path = "out_" + std::to_string(idx) + ".csv";
        io_mhd::write_csv(global, gas, path);
        std::cout << "[rank 0] Wrote snapshot " << idx << " at t = " << t
                  << " to " << path << '\n';
    } else {
        for (int v = 0; v < NCOMP; ++v)
            MPI_Send(s[v].data(), cnt, MPI_DOUBLE, 0, 30 + v, dom.cart_comm);
    }
}

// Fill all ghost layers for the current step. Mirrors the serial ghost fill:
// for Brio-Wu (outflow in x, periodic in y) the x halo/outflow is applied first
// so the y halo then propagates the corner cells, keeping serial and MPI
// bit-for-bit identical; otherwise a plain periodic halo exchange.
inline void fill_ghosts(MHDGrid2D& g, const MpiDomainMHD2D& dom,
                        bool brio_wu, HaloBuffers& halo) {
    if (brio_wu) {
        exchange_field_x(g, dom, halo);
        boundary_mhd::apply_outflow_x_local(
            g, dom.west == MPI_PROC_NULL, dom.east == MPI_PROC_NULL);
        exchange_field_y(g, dom, halo);
    } else {
        exchange_halo_2d(g, dom, halo);
    }
}

template <MHDSolverType S>
static int run_mpi_impl(const ConfigMHD& p, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    MpiDomainMHD2D dom = make_mpi_domain_2d(p, rank, size, comm);

    const SubdomainMHD2D& sub = dom.subdomain;
    if (sub.nx_local == 0 || sub.ny_local == 0) {
        if (rank == 0) std::cerr << "MHD MPI: empty subdomain; reduce rank count.\n";
        MPI_Comm_free(&dom.cart_comm);
        return 2;
    }

    // sub carries the global dx/dy verbatim (see make_mpi_domain_2d) so every
    // rank's grid spacing matches serial bit-for-bit -> reproducible dt.
    MHDGrid2D g   (sub.nx_local, sub.ny_local, sub.ng,
                   sub.x_min, sub.y_min, sub.dx, sub.dy, MHDGrid2D::WithSpacing{});
    MHDGrid2D Unew(sub.nx_local, sub.ny_local, sub.ng,
                   sub.x_min, sub.y_min, sub.dx, sub.dy, MHDGrid2D::WithSpacing{});
    row_fused_mhd::WorkspacePool ws(sub.nx_local);
    HaloBuffers halo;
    halo.init(g, dom);
    const MHDGasConstants gas = make_mhd_gas_constants(p.gamma);

    cases_mhd::initialize_cpu(g, p, sub);

    const bool brio_wu = (p.case_type == MHDCaseType::BrioWu);

    // Seed the ghosts once before the first snapshot, mirroring Euler's MPI
    // run (apply boundary + halo after init) and serial MHD (apply_boundary_cpu
    // before snapshot 0). Interior cells are unchanged, so the CSV is identical;
    // this only keeps the pre-loop state consistent across back-ends.
    fill_ghosts(g, dom, brio_wu, halo);

    double t = 0.0;
    int step_n = 0, next_out = 1;
    const int num_outputs = p.num_outputs;

    if (p.enable_io && num_outputs > 0)
        gather_and_write_2d(g, p, dom, 0, t);

    MPI_Barrier(dom.cart_comm);
    Timer total_timer;

    // Identical to the serial loop (solver_cpu_mhd.cpp): advance returns the
    // updated interior's max signal speed with psi damping folded in, so the
    // per-step compute_max_signal_cpu + damp_psi sweeps are gone. The MPI
    // additions are the halo exchange in place of the serial ghost fill and
    // the MAX-Allreduce that turns the local signal speed into the global one.
    // Because smax_loc is already known at the end of the previous step, the
    // Allreduce is posted nonblocking right after advance and completes behind
    // the next step's halo exchange (max is exact, so the reduction order and
    // rank count cannot change the result).
    double smax_loc = timestep_mhd::compute_max_signal_cpu(g, gas);
    double smax = 0.0;
    MPI_Request smax_req;
    MPI_Iallreduce(&smax_loc, &smax, 1, MPI_DOUBLE, MPI_MAX, dom.cart_comm,
                   &smax_req);

    while (t < p.t_end && (p.max_steps < 0 || step_n < p.max_steps)) {
        begin_exchange_field_x(g, halo);
        finish_exchange_field_x(g, dom, halo);
        if (brio_wu)
            boundary_mhd::apply_outflow_x_local(
                g, dom.west == MPI_PROC_NULL, dom.east == MPI_PROC_NULL);
        begin_exchange_field_y(g, halo);

        MPI_Wait(&smax_req, MPI_STATUS_IGNORE);
        const double ch = smax;
        double dt = timestep_mhd::compute_dt_from_max_signal(g, p, smax);
        dt = timestep_mhd::clip_dt_for_output(dt, t, p, next_out);

        finish_exchange_field_y(g, dom, halo);
        smax_loc = row_fused_mhd::advance_rows<S>(
            g, Unew, dt, gas, ch, ws, g.j_begin(), g.j_end());
        g.swap(Unew);
        MPI_Iallreduce(&smax_loc, &smax, 1, MPI_DOUBLE, MPI_MAX, dom.cart_comm,
                       &smax_req);
        t += dt; ++step_n;

        if (p.print_progress && rank == 0 && step_n % 100 == 0)
            std::cout << "step = " << step_n << ", t = " << t << ", dt = " << dt << '\n';
        if (timestep_mhd::should_emit_output(t, next_out, p)) {
            // Complete the pending Iallreduce before the gather's own traffic.
            // Complete the nonblocking collective before the gather's traffic.
            // Snapshots are rare, so the explicit wait is negligible. It also
            // sets the request to MPI_REQUEST_NULL, making the next wait a no-op.
            MPI_Wait(&smax_req, MPI_STATUS_IGNORE);
            gather_and_write_2d(g, p, dom, next_out, t);
            ++next_out;
        }
    }

    MPI_Wait(&smax_req, MPI_STATUS_IGNORE);
    halo.free_requests();
    MPI_Barrier(dom.cart_comm);
    const double elapsed = total_timer.elapsed_seconds();
    if (rank == 0) {
        std::cout << "MPI simulation finished at t = " << t << '\n';
        std::cout << "Total runtime = " << elapsed << " s\n";
        std::cout << "LOOP_TIME_S=" << elapsed << '\n';
        std::cout << "NSTEPS=" << step_n << '\n';
        std::cout << "MPI_RANKS=" << size << '\n';
    }
    MPI_Comm_free(&dom.cart_comm);
    return 0;
}

}

int run_mpi(const ConfigMHD& p) {
#ifdef _OPENMP
    // OpenMP is opt-in: without an explicit OMP_NUM_THREADS the runtime would
    // default to one thread per core (PER RANK under MPI, oversubscribing any
    // multi-rank run), so default to a single thread instead.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) omp_set_num_threads(1);
#endif
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) MPI_Init(nullptr, nullptr);

    int status = 0;
    try {
        switch (p.solver) {
            case MHDSolverType::HLL:
                status = run_mpi_impl<MHDSolverType::HLL>(p, MPI_COMM_WORLD);
                break;
            case MHDSolverType::HLLD:
                status = run_mpi_impl<MHDSolverType::HLLD>(p, MPI_COMM_WORLD);
                break;
            default:
                status = run_mpi_impl<MHDSolverType::HLLD>(p, MPI_COMM_WORLD);
                break;
        }
    } catch (...) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) std::cerr << "MHD MPI solver failed.\n";
        status = 1;
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) MPI_Finalize();
    return status;
}

}
