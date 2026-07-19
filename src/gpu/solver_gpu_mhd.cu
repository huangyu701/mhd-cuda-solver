#include "solver_mhd.hpp"

#include "advance_gpu_mhd.hpp"
#include "boundary_mhd.hpp"
#include "flux_gpu_mhd.hpp"
#include "reconstruct_gpu_mhd.hpp"
#include "cases_mhd.hpp"
#include "cli_mhd.hpp"
#include "cuda_check.hpp"
#include "device_grid_mhd.hpp"
#include "host_grid_mhd.hpp"
#include "io_mhd.hpp"
#include "timestep_mhd.hpp"
#include "types_mhd.hpp"
#include "timer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

namespace solver_mhd {
namespace {

__global__ void damp_psi_kernel(DeviceMHDGrid2D g, double damp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + g.i_begin();
    const int j = blockIdx.y * blockDim.y + threadIdx.y + g.j_begin();
    if (i >= g.i_end() || j >= g.j_end()) return;
    const std::size_t k = g.flat_index(i, j);
    g.psi_[k] *= damp;
}
void launch_damp_psi(DeviceMHDGrid2D g, double dt, double ch) {
    // Dedner et al. (2002) c_r-form parabolic damping (Millmore Cambridge MHD
    // lecture / PPT p.64): psi <- psi * exp(-dt * c_h / c_r), c_r = c_p^2/c_h = 0.18.
    // Keep in sync with the CPU fold in row_fused_mhd::advance and the opt
    // path's folded damp (advance_gpu_step_opt). separate/fused keep this as
    // its own kernel: they are the Part I structural mirrors (B1/B2), and the
    // GLM damp is added to them as a separate stage -- the minimal deviation
    // from the Euler template. All measured-faster folds live in opt only.
    constexpr double cr = 0.18;
    const double damp = std::exp(-ch * dt / cr);
    constexpr int bx = 32, by = 8;
    const dim3 block(bx, by);
    const dim3 grid((g.nx() + bx - 1)/bx, (g.ny() + by - 1)/by);
    damp_psi_kernel<<<grid, block>>>(g, damp);
    check_cuda(cudaGetLastError(), "damp_psi_kernel launch");
}

}

int run_gpu(const ConfigMHD& cfg) {
    MHDGrid2D host(cfg.nx, cfg.ny, cfg.ng, cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max);

    const MHDGasConstants gas = make_mhd_gas_constants(cfg.gamma);

    DeviceMHDGrid2DStorage dG, dUnew;
    dG.allocate_like(host);
    dUnew.allocate_like(host);

    double* d_smax = nullptr;
    check_cuda(cudaMalloc(&d_smax, sizeof(double)), "cudaMalloc(d_smax)");

    advance_gpu_mhd::HalfPredictStorage half;             // separate path
    advance_gpu_mhd::HalfPredictCompactStorage half_opt;  // opt path (27 doubles/cell)
    advance_gpu_mhd::FluxStorage flux;
    const bool sep_mode = (cfg.gpu_advance == MHDGPUAdvanceMode::Separate);
    const bool opt_mode = (cfg.gpu_advance == MHDGPUAdvanceMode::Opt);
    if (sep_mode) half.allocate_like(dG.view());
    if (opt_mode) half_opt.allocate_like(dG.view(), cfg.gpu_prim_cache);
    if (sep_mode) flux.allocate_like(dG.view());   // opt keeps fluxes in smem

    cases_mhd::initialize_gpu(dG.view(), cfg);

    // Boundary condition selector: Brio-Wu is outflow in x + periodic in y;
    // the other cases are fully periodic.
    auto apply_bc = [&](DeviceMHDGrid2D grid) {
        if (cfg.case_type == MHDCaseType::BrioWu)
            boundary_mhd::apply_brio_wu_bc_gpu(grid);
        else
            boundary_mhd::apply_periodic_gpu(grid);
    };

    // Opt path folds the boundary condition into its reconstruct halo gather, so
    // it skips the per-step ghost-fill kernels: periodic in y for every case, and
    // periodic in x except Brio-Wu (outflow in x). Ghosts are only refreshed via
    // apply_bc when a snapshot is written (for correct CSV output).
    const bool is_opt = (cfg.gpu_advance == MHDGPUAdvanceMode::Opt);
    const bool periodic_x = (cfg.case_type != MHDCaseType::BrioWu);
    const bool periodic_y = true;

    double time_copy = 0.0;
    double time_io = 0.0;

    auto snapshot = [&](int idx, double t) {
        if (!cfg.enable_io) {
            return;
        }

        check_cuda(cudaDeviceSynchronize(), "pre-snapshot sync");
        {
            Timer copy_timer;
            dG.copy_to_host(host);
            time_copy += copy_timer.elapsed_seconds();
        }
        {
            Timer io_timer;
            const std::string filename = "out_" + std::to_string(idx) + ".csv";
            io_mhd::write_csv(host, gas, filename);
            // Stop the io timer before the console print, like Euler's
            // write_snapshot, so the write_csv bucket covers only the file write.
            time_io += io_timer.elapsed_seconds();
            std::cout << "Wrote snapshot " << idx << " at t = " << t
                      << " to " << filename << '\n';
        }
    };

    const int num_outputs = cfg.num_outputs;

    // Same init ordering as Euler's run_gpu: fill ghosts, write snapshot 0, reset
    // the copy/IO timers, start the loop timer, then compute the first signal
    // speed inside the timed region.
    apply_bc(dG.view());
    if (cfg.enable_io && num_outputs > 0) snapshot(0, 0.0);
    time_copy = 0.0;
    time_io = 0.0;

    double t = 0.0;
    int step_n = 0, next_out = 1;

    // One sync after the boundary fill, before the loop timer -- the analog of
    // Euler's single "initialization sync" (solver_gpu_euler.cu): it keeps the
    // one-time IC + boundary kernels out of the timed region. No separate sync
    // between initialize_gpu and apply_bc is needed (both run on the default
    // stream, which serialises them), matching Euler.
    check_cuda(cudaDeviceSynchronize(), "pre-loop sync");
    Timer total_timer;
    double smax = (cfg.gpu_advance == MHDGPUAdvanceMode::Separate)
        ? 0.0
        : timestep_mhd::compute_smax_gpu(dG.view(), gas);

    while (t < cfg.t_end && (cfg.max_steps < 0 || step_n < cfg.max_steps)) {
        if (cfg.gpu_advance == MHDGPUAdvanceMode::Separate) {
            smax = timestep_mhd::compute_smax_gpu(dG.view(), gas);
        }
        const double ch = smax;
        double dt = timestep_mhd::compute_dt_from_max_signal(host, cfg, smax);
        dt = timestep_mhd::clip_dt_for_output(dt, t, cfg, next_out);

        switch (cfg.gpu_advance) {
            case MHDGPUAdvanceMode::Fused:
                smax = advance_gpu_mhd::advance_gpu_step(
                    dG.view(), dUnew.view(), dt, gas, ch,
                    cfg.solver, d_smax);
                break;
            case MHDGPUAdvanceMode::Separate:
                // Inlined to mirror Euler's separate path in solver_gpu_euler.cu:
                // reconstruct -> x flux -> y flux -> update, then the shared
                // post-step swap/damp/apply_bc below. smax came from the
                // compute_smax_gpu launched at the top of the loop.
                reconstruct_gpu_mhd::build_half_pred_gpu(
                    dG.view(), dt, gas, ch, half);
                flux_gpu_mhd::compute_fluxes_x_gpu(
                    half.view(), flux.fx_view(), gas, ch, cfg.solver);
                flux_gpu_mhd::compute_fluxes_y_gpu(
                    half.view(), flux.fy_view(), gas, ch, cfg.solver);
                flux_gpu_mhd::update_gpu(
                    dG.view(), dUnew.view(), flux.fx_view(), flux.fy_view(), dt);
                break;
            case MHDGPUAdvanceMode::Opt:
                smax = advance_gpu_mhd::advance_gpu_step_opt(
                    dG.view(), dUnew.view(), dt, gas, ch,
                    cfg.solver, periodic_x, periodic_y,
                    cfg.gpu_lifetime_opt, cfg.gpu_prim_cache,
                    half_opt, d_smax);
                break;
        }
        // Non-opt paths damp psi and fill ghosts on dUnew before the swap.
        // Opt folds psi damping into its fused flux+update kernel and its
        // reconstruct gathers a BC-correct halo directly from the interior.
        if (!is_opt) {
            launch_damp_psi(dUnew.view(), dt, ch);
            apply_bc(dUnew.view());
        }
        dG.swap(dUnew);

        t += dt; ++step_n;
        if (cfg.print_progress && step_n % 100 == 0) {
            check_cuda(cudaDeviceSynchronize(), "progress synchronize");
            std::cout << "step = " << step_n << ", t = " << t << ", dt = " << dt << '\n';
        }
        if (timestep_mhd::should_emit_output(t, next_out, cfg)) {
            if (is_opt) apply_bc(dG.view());  // refresh ghosts for CSV output only
            snapshot(next_out, t);
            ++next_out;
        }
    }
    check_cuda(cudaDeviceSynchronize(), "final sync");
    const double total_runtime = total_timer.elapsed_seconds();
    const double pure_compute_runtime = total_runtime - time_copy - time_io;
    cudaFree(d_smax);
    std::cout << "Advance path = " << cli_mhd::gpu_advance_name(cfg.gpu_advance) << '\n';
    std::cout << "GPU simulation finished at t = " << t << '\n';
    std::cout << "Total runtime = " << total_runtime << " s\n";
    std::cout << "D2H copy = " << time_copy << " s\n";
    std::cout << "write_csv = " << time_io << " s\n";
    std::cout << "compute+kernel runtime (excl. D2H copy and file write) = "
              << pure_compute_runtime << " s\n";
    std::cout << "LOOP_TIME_S=" << pure_compute_runtime << '\n';
    std::cout << "NSTEPS=" << step_n << '\n';
    return 0;
}

}
