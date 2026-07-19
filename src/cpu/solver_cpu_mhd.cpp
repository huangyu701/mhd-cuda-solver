#include "solver_mhd.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "boundary_mhd.hpp"
#include "cases_mhd.hpp"
#include "domain_mhd.hpp"
#include "host_grid_mhd.hpp"
#include "io_mhd.hpp"
#include "row_fused_mhd.hpp"
#include "timer.hpp"
#include "timestep_mhd.hpp"

namespace solver_mhd {
namespace {

static void apply_boundary_cpu(MHDGrid2D& grid, const ConfigMHD& cfg) {
    if (cfg.case_type == MHDCaseType::BrioWu) {
        boundary_mhd::apply_outflow_x_local(grid, true, true);
        boundary_mhd::apply_periodic_y_local(grid);
    } else {
        boundary_mhd::apply_periodic_local(grid);
    }
}

template <MHDSolverType solver>
void run_row_fused_impl(MHDGrid2D& grid, const ConfigMHD& cfg) {
    const SubdomainMHD2D sub = make_serial_subdomain(cfg);
    MHDGrid2D Unew(sub.nx_local, sub.ny_local, sub.ng,
                   sub.x_min, sub.y_min, sub.dx, sub.dy, MHDGrid2D::WithSpacing{});
    row_fused_mhd::WorkspacePool ws(cfg.nx);
    const MHDGasConstants gas = make_mhd_gas_constants(cfg.gamma);

    double t = 0.0;
    int step_count = 0;
    const int num_outputs = cfg.num_outputs;
    int next_output_idx = 0;

    auto write_snapshot = [&](int idx, double time_value) {
        if (!cfg.enable_io) return;
        const std::string filename = "out_" + std::to_string(idx) + ".csv";
        io_mhd::write_csv(grid, gas, filename);
        std::cout << "Wrote snapshot " << idx << " at t = " << time_value
                  << " to " << filename << '\n';
    };

    if (cfg.enable_io && num_outputs > 0) {
        apply_boundary_cpu(grid, cfg);
        write_snapshot(next_output_idx, t);
        ++next_output_idx;
    }

    Timer total_timer;
    // Advance returns the updated interior's max signal speed (psi damping is
    // folded into its row update), so the per-step compute_max_signal_cpu +
    // damp_psi sweeps are gone; only the first smax needs a dedicated pass.
    // Same structure as the GPU opt loop in solver_gpu_mhd.cu. Bit-identical:
    // psi never enters the signal speed, so pre-damp Unew and the old
    // post-swap grid give the same per-cell values, and max is order-exact.
    double smax = timestep_mhd::compute_max_signal_cpu(grid, gas);

    while (t < cfg.t_end && (cfg.max_steps < 0 || step_count < cfg.max_steps)) {
        apply_boundary_cpu(grid, cfg);
        const double ch = smax;
        double dt = timestep_mhd::compute_dt_from_max_signal(grid, cfg, smax);
        dt = timestep_mhd::clip_dt_for_output(dt, t, cfg, next_output_idx);

        smax = row_fused_mhd::advance<solver>(grid, Unew, dt, gas, ch, ws);

        grid.swap(Unew);
        t += dt;
        ++step_count;

        if (cfg.print_progress && step_count % 100 == 0) {
            std::cout << "step = " << step_count << ", t = " << t << ", dt = " << dt << '\n';
        }

        if (timestep_mhd::should_emit_output(t, next_output_idx, cfg)) {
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

void run(MHDGrid2D& grid, const ConfigMHD& cfg) {
    switch (cfg.solver) {
        case MHDSolverType::HLL:
            run_row_fused_impl<MHDSolverType::HLL>(grid, cfg);
            break;
        case MHDSolverType::HLLD:
            run_row_fused_impl<MHDSolverType::HLLD>(grid, cfg);
            break;
        default:
            run_row_fused_impl<MHDSolverType::HLLD>(grid, cfg);
            break;
    }
}

}

int run_cpu(const ConfigMHD& cfg) {
#ifdef _OPENMP
    // OpenMP is opt-in: without an explicit OMP_NUM_THREADS the runtime would
    // default to one thread per core (PER RANK under MPI, oversubscribing any
    // multi-rank run), so default to a single thread instead.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) omp_set_num_threads(1);
#endif
    const SubdomainMHD2D sub = make_serial_subdomain(cfg);
    MHDGrid2D grid(sub.nx_local, sub.ny_local, sub.ng,
                   sub.x_min, sub.y_min, sub.dx, sub.dy, MHDGrid2D::WithSpacing{});

    cases_mhd::initialize_cpu(grid, cfg, sub);
    apply_boundary_cpu(grid, cfg);

    run(grid, cfg);
    return 0;
}

}
