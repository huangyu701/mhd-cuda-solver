#pragma once

#include <cstddef>

#include "device_grid_mhd.hpp"
#include "reconstruct_gpu_mhd.hpp"
#include "flux_gpu_mhd.hpp"

namespace advance_gpu_mhd {

// The separate-path storages now live with the separate-path modules
// (flux_gpu_mhd / reconstruct_gpu_mhd). Re-export them so the fused API and
// existing callers keep using the advance_gpu_mhd:: names. The solver selector
// is the shared MHDSolverType (types_mhd.hpp), used directly like Euler.
using flux_gpu_mhd::FluxStorage;
using reconstruct_gpu_mhd::HalfPredictStorage;
using reconstruct_gpu_mhd::HalfPredictCompactStorage;

// Fused path: single kernel reconstruct->flux->update with in-kernel CFL
// reduction. Mirrors Euler's advance_gpu::advance_gpu_step, except it returns
// the max signal speed (smax) rather than dt: MHD needs smax as the GLM wave
// speed ch for the next step, so it is surfaced instead of folded into dt.
double advance_gpu_step(DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                    double dt, const MHDGasConstants& gas, double ch,
                    MHDSolverType solver,
                    double* d_smax_scratch);

// Separate path: no wrapper -- the reconstruct -> flux_x -> flux_y -> update
// kernels are orchestrated inline in solver_gpu_mhd.cu, mirroring Euler.

// Opt path: MHD-optimized separate path. Two launches per step: compact
// reconstruct (BC folded into the halo gather, smax scratch zeroed in-kernel),
// then fused flux+update (face fluxes through shared-memory tiles, GLM psi
// damping and the next-step signal-speed reduction folded in). Needs no
// FluxStorage: face fluxes never round-trip global memory.
double advance_gpu_step_opt(DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                            double dt, const MHDGasConstants& gas, double ch,
                            MHDSolverType solver,
                            bool periodic_x, bool periodic_y,
                            bool lifetime_opt, bool prim_cache,
                            HalfPredictCompactStorage& half,
                            double* d_smax_scratch);

}
