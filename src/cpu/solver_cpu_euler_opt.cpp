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

#include "boundary_euler.hpp"
#include "cases_euler.hpp"
#include "constants_euler.hpp"
#include "domain_euler.hpp"
#include "euler.hpp"
#include "host_grid_euler.hpp"
#include "io_euler.hpp"
#include "riemann_euler.hpp"
#include "row_fused_euler_opt.hpp"
#include "timer.hpp"
#include "timestep_euler.hpp"
#include "types_euler.hpp"

namespace solver {
namespace {

template <SolverType solver>
void run_row_fused_impl(HostGrid2D& grid, const Config& cfg, const GasConstants& gas) {
    const Subdomain2D subdomain = make_serial_subdomain(cfg);

    HostGrid2D Unew = HostGrid2D::from_spacing(subdomain.nx_local, subdomain.ny_local, subdomain.ng,
                                               subdomain.x_min, subdomain.y_min,
                                               subdomain.dx, subdomain.dy);

    row_fused::WorkspacePool ws(cfg.nx);

    double t = 0.0;
    int step_count = 0;
    const int num_outputs = cfg.num_outputs;
    int next_output_idx = 0;

    auto write_snapshot = [&](int idx, double time_value) {
        if (!cfg.enable_io) return;
        std::string filename = "out_" + std::to_string(idx) + ".csv";
        io::write_csv(grid, gas, filename);
        std::cout << "Wrote snapshot " << idx
                  << " at t = " << time_value
                  << " to " << filename << '\n';
    };

    if (cfg.enable_io && num_outputs > 0) {
        boundary::apply_physical_boundary_cpu(grid, subdomain);
        write_snapshot(next_output_idx, t);
        ++next_output_idx;
    }

    Timer total_timer;
    // Advance returns the updated interior's max signal speed, so the per-step
    // compute_max_signal_cpu sweep is gone; only the first amax needs a
    // dedicated pass. Same structure as the MHD loop in solver_cpu_mhd.cpp.
    // Bit-identical: ghost fills never touch the interior, so pre-swap Unew
    // and the old post-swap grid give the same per-cell values, and max is
    // order-exact.
    double amax = timestep::compute_max_signal_cpu(grid, gas);

    while (t < cfg.t_end) {
        boundary::apply_physical_boundary_cpu(grid, subdomain);
        double dt = timestep::compute_dt_from_max_signal(grid, cfg, amax);
        dt = timestep::clip_dt_for_output(dt, t, cfg, next_output_idx);

        amax = row_fused::advance<solver>(grid, Unew, dt, gas, ws);

        grid.swap(Unew);
        t += dt;
        ++step_count;

        if (cfg.print_progress && step_count % 100 == 0) {
            std::cout << "step = " << step_count
                      << ", t = " << t
                      << ", dt = " << dt << '\n';
        }

        if (timestep::should_emit_output(t, next_output_idx, cfg)) {
            write_snapshot(next_output_idx, t);
            ++next_output_idx;
        }
    }

    const double loop_time = total_timer.elapsed_seconds();
    std::cout << "Simulation finished at t = " << t << '\n';
    std::cout << "Total runtime = " << loop_time << " s\n";
    std::cout << "LOOP_TIME_S=" << loop_time << '\n';
    std::cout << "NSTEPS=" << step_count << '\n';
}

void run(HostGrid2D& grid, const Config& cfg, const GasConstants& gas) {
    switch (cfg.solver) {
        case SolverType::HLL:
            run_row_fused_impl<SolverType::HLL>(grid, cfg, gas);
            break;
        case SolverType::HLLC:
            run_row_fused_impl<SolverType::HLLC>(grid, cfg, gas);
            break;
        case SolverType::Exact:
            run_row_fused_impl<SolverType::Exact>(grid, cfg, gas);
            break;
        default:
            run_row_fused_impl<SolverType::HLLC>(grid, cfg, gas);
            break;
    }
}

}

int run_cpu(const Config& cfg) {
#ifdef _OPENMP
    // OpenMP is opt-in: without an explicit OMP_NUM_THREADS the runtime would
    // default to one thread per core, so default to a single thread instead.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) omp_set_num_threads(1);
#endif
    const GasConstants gas = make_gas_constants(cfg);

    const Subdomain2D subdomain = make_serial_subdomain(cfg);

    HostGrid2D grid = HostGrid2D::from_spacing(subdomain.nx_local, subdomain.ny_local, subdomain.ng,
                                               subdomain.x_min, subdomain.y_min,
                                               subdomain.dx, subdomain.dy);

    cases::initialize_cpu(grid, cfg, gas, subdomain);
    boundary::apply_physical_boundary_cpu(grid, subdomain);

    run(grid, cfg, gas);
    return 0;
}

}
