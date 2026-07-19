#include "solver_euler.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include <mpi.h>

#include "boundary_euler.hpp"
#include "cases_euler.hpp"
#include "constants_euler.hpp"
#include "domain_euler.hpp"
#include "host_grid_euler.hpp"
#include "io_euler.hpp"
#include "mpi_domain_euler.hpp"
#include "riemann_euler.hpp"
#include "row_fused_euler.hpp"
#include "timer.hpp"
#include "timestep_euler.hpp"

namespace solver {
namespace {

constexpr int NCOMP = 4;   // rho, rhou, rhov, E

inline void field_ptrs(HostGrid2D& g, std::vector<double>* (&fp)[NCOMP]) {
    fp[0] = &g.rho_data(); fp[1] = &g.rhou_data();
    fp[2] = &g.rhov_data(); fp[3] = &g.E_data();
}

// Batched halo exchange (mirrors mhd_solver_mpi.cpp): the conserved fields are
// packed into a single message per direction (4 Sendrecv per halo vs 16 for a
// per-field exchange). Both faces pack the full column/row extent so corner
// ghosts are filled by the x-then-y sweep; unpack is guarded on MPI_PROC_NULL
// so a physical (non-periodic) boundary leaves its ghosts for the boundary BC.
inline void exchange_field_x(HostGrid2D& grid, const MpiDomain2D& dom) {
    const int ng  = grid.ng();
    const int ib  = grid.i_begin();
    const int ie  = grid.i_end();
    const int tnx = grid.total_nx();
    const int tny = grid.total_ny();
    const std::size_t per = static_cast<std::size_t>(tny) * ng;
    const std::size_t total = per * NCOMP;
    std::vector<double> sbuf(total), rbuf(total);
    std::vector<double>* fp[NCOMP]; field_ptrs(grid, fp);
    auto pack = [&](int i0) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ s = fp[v]->data();
            double* __restrict__ d = sbuf.data() + v * per;
            for (int r = 0; r < tny; ++r)
                for (int g = 0; g < ng; ++g)
                    d[static_cast<std::size_t>(r) * ng + g] =
                        s[static_cast<std::size_t>(r) * tnx + i0 + g];
        }
    };
    auto unpack = [&](int i0) {
        for (int v = 0; v < NCOMP; ++v) {
            const double* __restrict__ s = rbuf.data() + v * per;
            double* __restrict__ d = fp[v]->data();
            for (int r = 0; r < tny; ++r)
                for (int g = 0; g < ng; ++g)
                    d[static_cast<std::size_t>(r) * tnx + i0 + g] =
                        s[static_cast<std::size_t>(r) * ng + g];
        }
    };
    pack(ib);
    MPI_Sendrecv(sbuf.data(), total, MPI_DOUBLE, dom.west, 20,
                 rbuf.data(), total, MPI_DOUBLE, dom.east, 20,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    if (dom.east != MPI_PROC_NULL) unpack(ie);
    pack(ie - ng);
    MPI_Sendrecv(sbuf.data(), total, MPI_DOUBLE, dom.east, 21,
                 rbuf.data(), total, MPI_DOUBLE, dom.west, 21,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    if (dom.west != MPI_PROC_NULL) unpack(0);
}

inline void exchange_field_y(HostGrid2D& grid, const MpiDomain2D& dom) {
    const int ng  = grid.ng();
    const int jb  = grid.j_begin();
    const int je  = grid.j_end();
    const int tnx = grid.total_nx();
    const std::size_t per = static_cast<std::size_t>(ng) * tnx;
    const std::size_t total = per * NCOMP;
    std::vector<double> sbuf(total), rbuf(total);
    std::vector<double>* fp[NCOMP]; field_ptrs(grid, fp);
    auto pack = [&](int row0) {
        for (int v = 0; v < NCOMP; ++v)
            std::copy_n(fp[v]->data() + static_cast<std::size_t>(row0) * tnx, per,
                        sbuf.begin() + v * per);
    };
    auto unpack = [&](int row0) {
        for (int v = 0; v < NCOMP; ++v)
            std::copy_n(rbuf.begin() + v * per, per,
                        fp[v]->data() + static_cast<std::size_t>(row0) * tnx);
    };
    pack(jb);
    MPI_Sendrecv(sbuf.data(), total, MPI_DOUBLE, dom.south, 10,
                 rbuf.data(), total, MPI_DOUBLE, dom.north, 10,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    if (dom.north != MPI_PROC_NULL) unpack(je);
    pack(je - ng);
    MPI_Sendrecv(sbuf.data(), total, MPI_DOUBLE, dom.north, 11,
                 rbuf.data(), total, MPI_DOUBLE, dom.south, 11,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    if (dom.south != MPI_PROC_NULL) unpack(0);
}

inline void exchange_halo_2d(HostGrid2D& grid, const MpiDomain2D& dom) {
    exchange_field_x(grid, dom);
    exchange_field_y(grid, dom);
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
    // bit-for-bit at ANY decomposition -> reproducible dt. Zero runtime cost:
    // construction-time only.
    HostGrid2D grid = HostGrid2D::with_exact_spacing(sub.nx_local, sub.ny_local, sub.ng,
                                                     sub.x_min, sub.y_min, sub.dx, sub.dy);
    HostGrid2D Unew = HostGrid2D::with_exact_spacing(sub.nx_local, sub.ny_local, sub.ng,
                                                     sub.x_min, sub.y_min, sub.dx, sub.dy);
    cases::initialize_cpu(grid, cfg, gas, sub);
    boundary::apply_physical_boundary_cpu(grid, sub);
    exchange_halo_2d(grid, dom);

    row_fused::Workspace ws(sub.nx_local);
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

    while (t < cfg.t_end) {
        exchange_halo_2d(grid, dom);
        boundary::apply_physical_boundary_cpu(grid, sub);
        const double amax_local = timestep::compute_max_signal_cpu(grid, gas);
        double amax = 0.0;
        MPI_Allreduce(&amax_local, &amax, 1, MPI_DOUBLE, MPI_MAX, dom.cart_comm);
        double dt = timestep::compute_dt_from_max_signal(grid, cfg, amax);
        dt = timestep::clip_dt_for_output(dt, t, cfg, next_out);

        row_fused::advance<sv>(grid, Unew, dt, gas, ws);
        grid.swap(Unew);
        t += dt;
        ++step;

        if (cfg.print_progress && step % 100 == 0 && rank == 0)
            std::cout << "step = " << step << ", t = " << t << ", dt = " << dt << "\n";

        if (timestep::should_emit_output(t, next_out, cfg)) {
            gather_and_write_2d(grid, cfg, gas, dom, next_out, t);
            ++next_out;
        }
    }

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
