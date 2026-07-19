#include "solver_euler.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "advance_gpu_euler.hpp"
#include "boundary_euler.hpp"
#include "cases_euler.hpp"
#include "cli_euler.hpp"
#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "cuda_check.hpp"
#include "device_grid_euler.hpp"
#include "flux_gpu_euler.hpp"
#include "host_grid_euler.hpp"
#include "io_euler.hpp"
#include "reconstruct_gpu_euler.hpp"
#include "timer.hpp"
#include "timestep_euler.hpp"

namespace solver {

int run_gpu(const Config& cfg) {
    const GasConstants gas = make_gas_constants(cfg);

    HostGrid2D host_grid(cfg.nx, cfg.ny, cfg.ng, cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max);

    DeviceGrid2DStorage dU;
    DeviceGrid2DStorage dUnew;
    dU.allocate_like(host_grid);
    dUnew.allocate_like(host_grid);

    reconstruct_gpu::HalfPredictStorage half_pred;
    flux_gpu::DeviceFluxGridStorage Fx;
    flux_gpu::DeviceFluxGridStorage Fy;

    const bool use_separate = (cfg.gpu_advance == GPUAdvanceMode::Separate);
    if (use_separate) {
        half_pred.allocate_like(dU.view());
        Fx.allocate(cfg.nx + 1, cfg.ny);
        Fy.allocate(cfg.nx, cfg.ny + 1);
    }

    cases::initialize_gpu(dU.view(), cfg, gas);
    boundary::apply_boundary_gpu(dU.view());
    check_cuda(cudaDeviceSynchronize(), "initialization sync");

    double t = 0.0;
    int step_count = 0;
    const int num_outputs = cfg.num_outputs;
    int next_output_idx = 0;

    double time_copy = 0.0;
    double time_io = 0.0;

    auto write_snapshot = [&](int idx, double time_value) {
        if (!cfg.enable_io) {
            return;
        }

        check_cuda(cudaDeviceSynchronize(), "pre-output synchronize");

        {
            Timer copy_timer;
            dU.copy_to_host(host_grid);
            time_copy += copy_timer.elapsed_seconds();
        }

        {
            Timer io_timer;
            const std::string filename = "out_" + std::to_string(idx) + ".csv";
            io::write_csv(host_grid, gas, filename);
            time_io += io_timer.elapsed_seconds();
            std::cout << "Wrote snapshot " << idx << " at t = " << time_value
                      << " to " << filename << '\n';
        }
    };

    if (cfg.enable_io && num_outputs > 0) {
        write_snapshot(next_output_idx, t);
        ++next_output_idx;
    }

    time_copy = 0.0;
    time_io = 0.0;

    Timer total_timer;

    double dt_fused = use_separate
        ? 0.0
        : timestep::compute_dt_gpu(dU.view(), cfg, gas);

    const auto kernel_variant = cfg.gpu_lifetime_opt
        ? advance_gpu::KernelVariant::LifetimeOpt
        : advance_gpu::KernelVariant::NoLifetimeOpt;
    const auto prim_strategy = cfg.gpu_prim_cache
        ? advance_gpu::PrimitiveStrategy::Cache
        : advance_gpu::PrimitiveStrategy::Recompute;

    while (t < cfg.t_end && (cfg.max_steps < 0 || step_count < cfg.max_steps)) {
        double dt = use_separate
            ? timestep::compute_dt_gpu(dU.view(), cfg, gas)
            : dt_fused;
        dt = timestep::clip_dt_for_output(dt, t, cfg, next_output_idx);

        if (use_separate) {
            // Ghosts are already valid here: the pre-loop seed fills them before
            // the first step, and every later step fills dUnew's ghosts after the
            // update below (which becomes dU after the swap). Re-applying the
            // boundary before reconstruct would be a bit-identical no-op (periodic
            // and outflow fills are idempotent), so it is omitted to save one
            // boundary launch per step.
            reconstruct_gpu::build_half_pred_gpu(dU.view(), dt, gas, half_pred);
            flux_gpu::compute_fluxes_x_gpu(half_pred.view(), Fx.view(), gas, cfg.solver);
            flux_gpu::compute_fluxes_y_gpu(half_pred.view(), Fy.view(), gas, cfg.solver);
            flux_gpu::update_gpu(dU.view(), dUnew.view(), Fx.view(), Fy.view(), dt);
            boundary::apply_boundary_gpu(dUnew.view());
        } else {
            dt_fused = advance_gpu::advance_gpu_step(dU.view(), dUnew.view(), dt, cfg, gas,
                                                    kernel_variant, prim_strategy);
        }

        dU.swap(dUnew);

        t += dt;
        ++step_count;

        if (cfg.print_progress && step_count % 100 == 0) {
            check_cuda(cudaDeviceSynchronize(), "progress synchronize");
            std::cout << "step = " << step_count << ", t = " << t << ", dt = " << dt << '\n';
        }

        if (timestep::should_emit_output(t, next_output_idx, cfg)) {
            write_snapshot(next_output_idx, t);
            ++next_output_idx;
        }
    }

    check_cuda(cudaDeviceSynchronize(), "final synchronize");
    const double total_runtime = total_timer.elapsed_seconds();
    const double pure_compute_runtime = total_runtime - time_copy - time_io;

    std::cout << "Advance path = " << cli::gpu_advance_name(cfg.gpu_advance) << '\n';
    std::cout << "GPU simulation finished at t = " << t << '\n';
    std::cout << "Total runtime = " << total_runtime << " s\n";
    std::cout << "D2H copy = " << time_copy << " s\n";
    std::cout << "write_csv = " << time_io << " s\n";
    std::cout << "compute+kernel runtime (excl. D2H copy and file write) = "
              << pure_compute_runtime << " s\n";
    std::cout << "LOOP_TIME_S=" << pure_compute_runtime << '\n';
    std::cout << "NSTEPS=" << step_count << '\n';

    return 0;
}

}
