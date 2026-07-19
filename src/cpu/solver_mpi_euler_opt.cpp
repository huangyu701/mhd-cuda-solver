#include "solver_euler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <mpi.h>

#include "boundary_euler.hpp"
#include "cases_euler.hpp"
#include "constants_euler.hpp"
#include "domain_euler.hpp"
#include "host_grid_euler.hpp"
#include "io_euler.hpp"
#include "mpi_domain_euler.hpp"
#include "riemann_euler.hpp"
#include "row_fused_euler_opt.hpp"
#include "timer.hpp"
#include "timestep_euler.hpp"

namespace solver {
namespace {

constexpr int NCOMP = 4;   // rho, rhou, rhov, E

inline void field_ptrs(HostGrid2D& g, std::vector<double>* (&fp)[NCOMP]) {
    fp[0] = &g.rho_data(); fp[1] = &g.rhou_data();
    fp[2] = &g.rhov_data(); fp[3] = &g.E_data();
}

// Batched halo exchange (mirrors solver_mpi_mhd.cpp): the conserved fields are
// packed into a single message per direction. Both faces pack the full
// column/row extent so corner ghosts are filled by the x-then-y sweep; unpack
// is guarded on MPI_PROC_NULL so a physical (non-periodic) boundary leaves its
// ghosts for the boundary BC. Neighbors, tags, buffers and message sizes are
// identical every step, so the eight requests are persistent
// (MPI_Send_init/MPI_Recv_init once, Startall+Waitall per exchange;
// MPI_PROC_NULL neighbors are legal no-ops).
struct HaloBuffers {
    std::vector<double> x_send_w, x_send_e, x_recv_w, x_recv_e;
    std::vector<double> y_send_s, y_send_n, y_recv_s, y_recv_n;
    MPI_Request x_req[4]{};
    MPI_Request y_req[4]{};

    void init(const HostGrid2D& g, const MpiDomain2D& dom) {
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

inline void begin_exchange_field_x(HostGrid2D& grid, HaloBuffers& halo) {
    const int ng  = grid.ng();
    const int ib  = grid.i_begin();
    const int ie  = grid.i_end();
    const int tnx = grid.total_nx();
    const int tny = grid.total_ny();
    const std::size_t per = static_cast<std::size_t>(tny) * ng;
    std::vector<double>* fp[NCOMP]; field_ptrs(grid, fp);
    auto pack = [&](int i0, std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ s = fp[v]->data();
            double* __restrict__ d = buf.data() + v * per;
            for (int r = 0; r < tny; ++r)
                for (int g = 0; g < ng; ++g)
                    d[static_cast<std::size_t>(r) * ng + g] =
                        s[static_cast<std::size_t>(r) * tnx + i0 + g];
        }
    };
    pack(ib,      halo.x_send_w);
    pack(ie - ng, halo.x_send_e);
    MPI_Startall(4, halo.x_req);
}

inline void finish_exchange_field_x(HostGrid2D& grid, const MpiDomain2D& dom,
                                    HaloBuffers& halo) {
    MPI_Waitall(4, halo.x_req, MPI_STATUSES_IGNORE);
    const int ng  = grid.ng();
    const int ie  = grid.i_end();
    const int tnx = grid.total_nx();
    const int tny = grid.total_ny();
    const std::size_t per = static_cast<std::size_t>(tny) * ng;
    std::vector<double>* fp[NCOMP]; field_ptrs(grid, fp);
    auto unpack = [&](int i0, const std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ s = buf.data() + v * per;
            double* __restrict__ d = fp[v]->data();
            for (int r = 0; r < tny; ++r)
                for (int g = 0; g < ng; ++g)
                    d[static_cast<std::size_t>(r) * tnx + i0 + g] =
                        s[static_cast<std::size_t>(r) * ng + g];
        }
    };
    if (dom.east != MPI_PROC_NULL) unpack(ie, halo.x_recv_e);
    if (dom.west != MPI_PROC_NULL) unpack(0,  halo.x_recv_w);
}

inline void begin_exchange_field_y(HostGrid2D& grid, HaloBuffers& halo) {
    const int ng  = grid.ng();
    const int jb  = grid.j_begin();
    const int je  = grid.j_end();
    const int tnx = grid.total_nx();
    const std::size_t per = static_cast<std::size_t>(ng) * tnx;
    std::vector<double>* fp[NCOMP]; field_ptrs(grid, fp);
    auto pack = [&](int row0, std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v)
            std::copy_n(fp[v]->data() + static_cast<std::size_t>(row0) * tnx, per,
                        buf.begin() + static_cast<std::ptrdiff_t>(v * per));
    };
    pack(jb,      halo.y_send_s);
    pack(je - ng, halo.y_send_n);
    MPI_Startall(4, halo.y_req);
}

inline void finish_exchange_field_y(HostGrid2D& grid, const MpiDomain2D& dom,
                                    HaloBuffers& halo) {
    MPI_Waitall(4, halo.y_req, MPI_STATUSES_IGNORE);
    const int ng  = grid.ng();
    const int je  = grid.j_end();
    const int tnx = grid.total_nx();
    const std::size_t per = static_cast<std::size_t>(ng) * tnx;
    std::vector<double>* fp[NCOMP]; field_ptrs(grid, fp);
    auto unpack = [&](int row0, const std::vector<double>& buf) {
        for (int v = 0; v < NCOMP; ++v)
            std::copy_n(buf.begin() + static_cast<std::ptrdiff_t>(v * per), per,
                        fp[v]->data() + static_cast<std::size_t>(row0) * tnx);
    };
    if (dom.north != MPI_PROC_NULL) unpack(je, halo.y_recv_n);
    if (dom.south != MPI_PROC_NULL) unpack(0,  halo.y_recv_s);
}

// Fill all ghost layers for the current step, mirroring MHD's fill_ghosts and
// the serial BCx-then-BCy sweep: the x ghosts (exchange + physical fill) are
// complete BEFORE the y halo is packed, so the y messages carry corner ghosts
// built from this step's x fill -- every ghost cell ends up bit-identical to
// the serial grid for ANY decomposition. (The ORIGINAL solver_mpi_euler.cpp
// packs y before BCx, leaving internal-neighbor corner ghosts one step stale;
// that stays value-identical while the flow at the x boundary is y-uniform --
// true for both shipped cases -- but the serial-parity ordering removes the
// assumption outright, like MHD's.)
inline void fill_ghosts(HostGrid2D& grid, const Subdomain2D& sub,
                        const MpiDomain2D& dom, HaloBuffers& halo) {
    begin_exchange_field_x(grid, halo);
    finish_exchange_field_x(grid, dom, halo);
    boundary::apply_physical_boundary_x_cpu(grid, sub);
    begin_exchange_field_y(grid, halo);
    finish_exchange_field_y(grid, dom, halo);
    boundary::apply_physical_boundary_y_cpu(grid, sub);
}

inline void pack_interior(const std::vector<double>& src, const HostGrid2D& grid,
                          std::vector<double>& out) {
    const int nx  = grid.nx();
    const int ny  = grid.ny();
    const int ib  = grid.i_begin();
    const int jb  = grid.j_begin();
    const int tnx = grid.total_nx();
    out.resize(static_cast<std::size_t>(nx * ny));
    for (int j = 0; j < ny; ++j) {
        const std::size_t s0 = static_cast<std::size_t>(jb + j) * tnx + ib;
        std::copy_n(src.begin() + static_cast<std::ptrdiff_t>(s0), nx,
                    out.begin() + static_cast<std::ptrdiff_t>(j * nx));
    }
}

inline void place_block(std::vector<double>& dst, const HostGrid2D& global,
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

void gather_and_write_2d(const HostGrid2D& local, const Config& cfg,
                         const GasConstants& gas, const MpiDomain2D& dom,
                         int idx, double t) {
    std::vector<double> s_rho, s_rhou, s_rhov, s_E;
    pack_interior(local.rho_data(),  local, s_rho);
    pack_interior(local.rhou_data(), local, s_rhou);
    pack_interior(local.rhov_data(), local, s_rhov);
    pack_interior(local.E_data(),    local, s_E);
    const int lnx = local.nx();
    const int lny = local.ny();
    const int cnt = lnx * lny;

    if (dom.rank == 0) {
        const Subdomain2D gsub = make_serial_subdomain(cfg);
        HostGrid2D global = HostGrid2D::from_spacing(gsub.nx_local, gsub.ny_local, gsub.ng,
                                                     gsub.x_min, gsub.y_min, gsub.dx, gsub.dy);
        place_block(global.rho_data(),  global, s_rho,
                    dom.subdomain.i_offset, dom.subdomain.j_offset, lnx, lny);
        place_block(global.rhou_data(), global, s_rhou,
                    dom.subdomain.i_offset, dom.subdomain.j_offset, lnx, lny);
        place_block(global.rhov_data(), global, s_rhov,
                    dom.subdomain.i_offset, dom.subdomain.j_offset, lnx, lny);
        place_block(global.E_data(),    global, s_E,
                    dom.subdomain.i_offset, dom.subdomain.j_offset, lnx, lny);

        for (int r = 1; r < dom.size; ++r) {
            const int rc = dom.all_nx_local[r] * dom.all_ny_local[r];
            std::vector<double> r_rho(rc), r_rhou(rc), r_rhov(rc), r_E(rc);
            MPI_Recv(r_rho.data(),  rc, MPI_DOUBLE, r, 30, dom.cart_comm, MPI_STATUS_IGNORE);
            MPI_Recv(r_rhou.data(), rc, MPI_DOUBLE, r, 31, dom.cart_comm, MPI_STATUS_IGNORE);
            MPI_Recv(r_rhov.data(), rc, MPI_DOUBLE, r, 32, dom.cart_comm, MPI_STATUS_IGNORE);
            MPI_Recv(r_E.data(),    rc, MPI_DOUBLE, r, 33, dom.cart_comm, MPI_STATUS_IGNORE);
            place_block(global.rho_data(),  global, r_rho,
                        dom.all_i_offset[r], dom.all_j_offset[r],
                        dom.all_nx_local[r], dom.all_ny_local[r]);
            place_block(global.rhou_data(), global, r_rhou,
                        dom.all_i_offset[r], dom.all_j_offset[r],
                        dom.all_nx_local[r], dom.all_ny_local[r]);
            place_block(global.rhov_data(), global, r_rhov,
                        dom.all_i_offset[r], dom.all_j_offset[r],
                        dom.all_nx_local[r], dom.all_ny_local[r]);
            place_block(global.E_data(),    global, r_E,
                        dom.all_i_offset[r], dom.all_j_offset[r],
                        dom.all_nx_local[r], dom.all_ny_local[r]);
        }
        // write_csv only emits interior cells, so the physical-boundary fill on
        // the gathered grid is a no-op for output -- omitted, matching MHD's
        // gather_and_write_2d.
        const std::string fname = "out_" + std::to_string(idx) + ".csv";
        io::write_csv(global, gas, fname);
        std::cout << "[rank 0] Wrote snapshot " << idx << " at t = " << t
                  << " to " << fname << '\n';
    } else {
        MPI_Send(s_rho.data(),  cnt, MPI_DOUBLE, 0, 30, dom.cart_comm);
        MPI_Send(s_rhou.data(), cnt, MPI_DOUBLE, 0, 31, dom.cart_comm);
        MPI_Send(s_rhov.data(), cnt, MPI_DOUBLE, 0, 32, dom.cart_comm);
        MPI_Send(s_E.data(),    cnt, MPI_DOUBLE, 0, 33, dom.cart_comm);
    }
}

template <SolverType sv>
int run_mpi_impl(const Config& cfg, const GasConstants& gas, MPI_Comm comm) {
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    MpiDomain2D dom = make_mpi_domain_2d(cfg, rank, size, comm);
    const Subdomain2D& sub = dom.subdomain;

    if (sub.nx_local == 0 || sub.ny_local == 0) {
        if (rank == 0) std::cerr << "2D MPI: empty subdomain; reduce rank count.\n";
        MPI_Comm_free(&dom.cart_comm);
        return 2;
    }

    // sub carries the serial-exact global dx/dy verbatim (see
    // make_mpi_domain_2d in mpi_domain_euler.hpp, mirroring MHD's
    // mpi_domain_mhd.hpp), so every rank's grid spacing matches serial
    // bit-for-bit -> reproducible dt. The original MPI solver uses the same
    // construction, so orig-vs-opt comparisons isolate the optimized
    // advance/halo schedule rather than spacing round-off.
    HostGrid2D grid = HostGrid2D::with_exact_spacing(sub.nx_local, sub.ny_local, sub.ng,
                                                     sub.x_min, sub.y_min, sub.dx, sub.dy);
    HostGrid2D Unew = HostGrid2D::with_exact_spacing(sub.nx_local, sub.ny_local, sub.ng,
                                                     sub.x_min, sub.y_min, sub.dx, sub.dy);
    cases::initialize_cpu(grid, cfg, gas, sub);
    HaloBuffers halo;
    halo.init(grid, dom);
    fill_ghosts(grid, sub, dom, halo);

    row_fused::WorkspacePool ws(sub.nx_local);
    double t = 0.0;
    int step = 0;
    const int nout = cfg.num_outputs;
    int next_out = 0;

    if (cfg.enable_io && nout > 0) {
        gather_and_write_2d(grid, cfg, gas, dom, next_out, t);
        ++next_out;
    }

    MPI_Barrier(dom.cart_comm);
    Timer total_timer;

    // Folded structure mirroring solver_mpi_mhd.cpp: advance returns the
    // updated interior's max signal speed, so the per-step
    // compute_max_signal_cpu sweep is gone; the MAX-Allreduce is posted
    // nonblocking right after advance and completes behind the next step's
    // halo exchange (max is exact, so reduction order and rank count cannot
    // change the result).
    double amax_loc = timestep::compute_max_signal_cpu(grid, gas);
    double amax = 0.0;
    MPI_Request amax_req;
    MPI_Iallreduce(&amax_loc, &amax, 1, MPI_DOUBLE, MPI_MAX, dom.cart_comm,
                   &amax_req);

    while (t < cfg.t_end) {
        begin_exchange_field_x(grid, halo);
        finish_exchange_field_x(grid, dom, halo);
        boundary::apply_physical_boundary_x_cpu(grid, sub);
        begin_exchange_field_y(grid, halo);

        MPI_Wait(&amax_req, MPI_STATUS_IGNORE);
        double dt = timestep::compute_dt_from_max_signal(grid, cfg, amax);
        dt = timestep::clip_dt_for_output(dt, t, cfg, next_out);

        finish_exchange_field_y(grid, dom, halo);
        boundary::apply_physical_boundary_y_cpu(grid, sub);
        amax_loc = row_fused::advance_rows<sv>(
            grid, Unew, dt, gas, ws, grid.j_begin(), grid.j_end());
        grid.swap(Unew);
        MPI_Iallreduce(&amax_loc, &amax, 1, MPI_DOUBLE, MPI_MAX, dom.cart_comm,
                       &amax_req);
        t += dt;
        ++step;

        if (cfg.print_progress && step % 100 == 0 && rank == 0)
            std::cout << "step = " << step << ", t = " << t << ", dt = " << dt << "\n";

        if (timestep::should_emit_output(t, next_out, cfg)) {
            // Complete the pending Iallreduce before the gather's own traffic
            // (implementation-sensitivity guard; snapshots are rare). Wait
            // sets the request to MPI_REQUEST_NULL, so the loop-top Wait is a
            // no-op afterwards.
            MPI_Wait(&amax_req, MPI_STATUS_IGNORE);
            gather_and_write_2d(grid, cfg, gas, dom, next_out, t);
            ++next_out;
        }
    }

    MPI_Wait(&amax_req, MPI_STATUS_IGNORE);
    halo.free_requests();
    MPI_Barrier(dom.cart_comm);
    const double loop_time = total_timer.elapsed_seconds();
    if (rank == 0) {
        std::cout << "MPI simulation finished at t = " << t << '\n';
        std::cout << "Total runtime = " << loop_time << " s\n";
        std::cout << "LOOP_TIME_S=" << loop_time << '\n';
        std::cout << "NSTEPS=" << step << '\n';
        std::cout << "MPI_RANKS=" << size << '\n';
    }
    MPI_Comm_free(&dom.cart_comm);
    return 0;
}

}

int run_mpi(const Config& cfg) {
#ifdef _OPENMP
    // OpenMP is opt-in: without an explicit OMP_NUM_THREADS the runtime would
    // default to one thread per core PER RANK, oversubscribing any multi-rank
    // run, so default to a single thread instead.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) omp_set_num_threads(1);
#endif
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) MPI_Init(nullptr, nullptr);

    int status = 0;
    try {
        const GasConstants gas = make_gas_constants(cfg);
        switch (cfg.solver) {
            case SolverType::HLL:
                status = run_mpi_impl<SolverType::HLL>(cfg, gas, MPI_COMM_WORLD);
                break;
            case SolverType::HLLC:
                status = run_mpi_impl<SolverType::HLLC>(cfg, gas, MPI_COMM_WORLD);
                break;
            case SolverType::Exact:
                status = run_mpi_impl<SolverType::Exact>(cfg, gas, MPI_COMM_WORLD);
                break;
            default:
                status = run_mpi_impl<SolverType::HLLC>(cfg, gas, MPI_COMM_WORLD);
                break;
        }
    } catch (...) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) std::cerr << "MPI solver failed.\n";
        status = 1;
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) MPI_Finalize();
    return status;
}

}
