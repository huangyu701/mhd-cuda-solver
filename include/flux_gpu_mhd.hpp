#pragma once

#include <cstddef>

#include "constants_mhd.hpp"
#include "device_grid_mhd.hpp"
#include "reconstruct_gpu_mhd.hpp"
#include "types_mhd.hpp"  // MHDSolverType

// MHD separate-path Riemann fluxes + conservative update.
// Mirrors Euler's flux_gpu_euler.hpp: declares the face-flux launchers, the
// update launcher (implemented in update_gpu_mhd.cu), and the flux storage.
namespace flux_gpu_mhd {

// Face-flux view: bundles the 9 SoA component pointers + face dims, mirroring
// Euler's DeviceFluxGridView (which bundles its 4 components). This is what gets
// handed to the flux/update kernels, in place of 9 loose pointers + dims.
struct FaceFluxView {
    int nx = 0;
    int ny = 0;
    double* rho = nullptr;
    double* mx  = nullptr;
    double* my  = nullptr;
    double* mz  = nullptr;
    double* by  = nullptr;
    double* bz  = nullptr;
    double* E   = nullptr;
    double* bx  = nullptr;
    double* psi = nullptr;

    HD std::size_t index(int i, int j) const noexcept {
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx)
             + static_cast<std::size_t>(i);
    }
    HD bool valid() const noexcept {
        return nx > 0 && ny > 0 && rho && mx && my && mz && by && bz && E && bx && psi;
    }
};

class FluxStorage {
public:
    FluxStorage() = default;
    ~FluxStorage();
    FluxStorage(const FluxStorage&) = delete;
    FluxStorage& operator=(const FluxStorage&) = delete;

    void allocate_like(const DeviceMHDGrid2D& g);
    void release() noexcept;

    // SoA component order: rho, mx, my, mz, by, bz, E, bx, psi.
    FaceFluxView fx_view() const {
        return FaceFluxView{fx_nx, fx_ny, Fx[0], Fx[1], Fx[2], Fx[3],
                            Fx[4], Fx[5], Fx[6], Fx[7], Fx[8]};
    }
    FaceFluxView fy_view() const {
        return FaceFluxView{fy_nx, fy_ny, Fy[0], Fy[1], Fy[2], Fy[3],
                            Fy[4], Fy[5], Fy[6], Fy[7], Fy[8]};
    }

    int fx_nx = 0, fx_ny = 0;
    int fy_nx = 0, fy_ny = 0;
    double* Fx[9] = {};
    double* Fy[9] = {};

private:
    void* alloc_block_ = nullptr;
    std::size_t alloc_bytes_ = 0;

};

// The half-predicted state is an input here (a view, const), matching Euler's
// compute_fluxes_*_gpu(const HalfPredictView&, ...). The face fluxes are passed
// as views, mirroring Euler's DeviceFluxGridView arguments.
void compute_fluxes_x_gpu(const reconstruct_gpu_mhd::HalfPredictView& half,
                                           FaceFluxView Fx,
                                           const MHDGasConstants& gas, double ch, MHDSolverType solver);

void compute_fluxes_y_gpu(const reconstruct_gpu_mhd::HalfPredictView& half,
                          FaceFluxView Fy,
                                           const MHDGasConstants& gas, double ch, MHDSolverType solver);

// Opt-only fused flux+update: face fluxes go through shared-memory tiles
// instead of global FluxStorage, and the update (+ GLM psi damping + the
// next-step signal-speed reduction into d_smax_scratch) happens in the same
// launch. Face values and update arithmetic match the separate path
// byte-for-byte (mhd_verify).
void flux_update_fused_gpu(const reconstruct_gpu_mhd::HalfPredictCompactView& half,
                           DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                           double dt, const MHDGasConstants& gas, double ch,
                           MHDSolverType solver,
                           bool lifetime_opt, bool prim_cache,
                           double psi_damp, double* d_smax_scratch);

// Conservative update. update_gpu mirrors Euler's update_gpu exactly --
// (grid, Unew, Fx, Fy, dt) -- a plain flux-difference update used by the
// separate path, which gets smax from a dedicated compute_smax_gpu.
// Implemented in update_gpu_mhd.cu (pairs with Euler's update_gpu_euler.cu).
void update_gpu(DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                FaceFluxView Fx, FaceFluxView Fy, double dt);

}
