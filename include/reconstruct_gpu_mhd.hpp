#pragma once

#include <cstddef>

#include "constants_mhd.hpp"
#include "device_grid_mhd.hpp"

// MHD separate-path reconstruction (MUSCL-Hancock half predictor).
// Mirrors Euler's reconstruct_gpu_euler.hpp: builds the four half-predicted
// face states (UxL/UxR/UyD/UyU) consumed by the flux stage.
namespace reconstruct_gpu_mhd {

// Non-owning handle to the four half-predicted face states, mirroring Euler's
// reconstruct_gpu::HalfPredictView: this is what the flux stage consumes, so the
// flux launchers take a view instead of the owning HalfPredictStorage. Each member
// is itself a DeviceMHDGrid2D view (which already embeds the grid geometry), so
// unlike Euler's flat view it needs no separate base-grid argument downstream.
struct HalfPredictView {
    DeviceMHDGrid2D UxL{}, UxR{}, UyD{}, UyU{};
};

class HalfPredictStorage {
public:
    HalfPredictStorage() = default;
    ~HalfPredictStorage();
    HalfPredictStorage(const HalfPredictStorage&) = delete;
    HalfPredictStorage& operator=(const HalfPredictStorage&) = delete;

    void allocate_like(const DeviceMHDGrid2D& g);
    void release() noexcept;

    // Bundle the four owned face-state views into a passable handle (mirrors
    // Euler's HalfPredictStorage::view()).
    HalfPredictView view() const { return HalfPredictView{UxL, UxR, UyD, UyU}; }

    DeviceMHDGrid2D UxL{}, UxR{}, UyD{}, UyU{};

private:
    void* alloc_block_ = nullptr;
    std::size_t alloc_bytes_ = 0;
};

// Compact half-state representation used ONLY by the opt path. The four half
// states are base+/-slope: UxL=base-sx, UxR=base+sx, UyD=base-sy, UyU=base+sy
// (base = Uc + transverse predictor). Storing {base, sx_half, sy_half} = 27
// doubles/cell instead of the four full states (36) cuts the memory-bound
// reconstruct's write traffic; the opt flux kernel rebuilds the four states on
// load. NOTE: rebuilding base+/-slope is only round-off identical to storing the
// four states directly (FP add is non-associative), so to keep the three modes
// byte-identical ALL of them build states base-first (see reconstruct_compact_at
// and reconstruct_at) -- `make mhd_verify` PASSES byte-identical under FMAD=false.
// Under default fast-math opt differs from separate/fused only by ~1e-13 FMA-
// contraction round-off (the same regime as fused-vs-separate).
// A1 primitive-cache variant, aligned with Euler `--gpu-prim-cache` concept:
// per cell, the velocity components of the four REBUILT half states
// (xL=base-sx, xR=base+sx, yD=base-sy, yU=base+sy), computed in the opt
// reconstruct kernel with consToPrim's exact operations so the fused flux
// kernel can skip the division-based part of its conserved->primitive
// conversions. Pressure is deliberately NOT cached: the GLM interface solve
// replaces Bn (and psi) before pressure recovery, so p must be recomputed at
// every face regardless -- the GLM coupling structurally caps what a prim
// cache can reuse. Indexing shares the grid flat_index. Classified per outline 9.3 as a combined
// placement-and-arithmetic transformation (recon gains 4 partial conversions
// per cell; the flux stage loses the division part of ~4.4 per cell).
struct PrimCacheView {
    double *xLu{}, *xLv{}, *xLw{}, *xRu{}, *xRv{}, *xRw{},
           *yDu{}, *yDv{}, *yDw{}, *yUu{}, *yUv{}, *yUw{};
};

struct HalfPredictCompactView {
    DeviceMHDGrid2D base{}, sx_half{}, sy_half{};
    PrimCacheView pc{};
};

class HalfPredictCompactStorage {
public:
    HalfPredictCompactStorage() = default;
    ~HalfPredictCompactStorage();
    HalfPredictCompactStorage(const HalfPredictCompactStorage&) = delete;
    HalfPredictCompactStorage& operator=(const HalfPredictCompactStorage&) = delete;

    void allocate_like(const DeviceMHDGrid2D& g, bool prim_cache = false);
    void release() noexcept;
    HalfPredictCompactView view() const { return HalfPredictCompactView{base, sx_half, sy_half, pc}; }

    DeviceMHDGrid2D base{}, sx_half{}, sy_half{};
    PrimCacheView pc{};

private:
    void* alloc_block_ = nullptr;
    std::size_t alloc_bytes_ = 0;
};

// Arg order mirrors Euler's reconstruct_gpu::build_half_pred_gpu: the half-state
// output buffer comes last.
void build_half_pred_gpu(DeviceMHDGrid2D g, double dt, const MHDGasConstants& gas, double ch,
                            HalfPredictStorage& half);

// Opt-path private reconstruct launcher: identical numerics to build_half_pred_gpu
// but a separate kernel entry point, and the boundary condition is folded into the
// halo gather (periodic_x / periodic_y). This lets the opt path skip the per-step
// ghost-fill kernels entirely -- the halo is read from the wrapped/clamped interior.
// d_smax_reset: signal-speed scratch zeroed in-kernel for the downstream folded
// reduction, replacing the opt path's per-step cudaMemsetAsync launch.
void build_half_pred_opt_gpu(DeviceMHDGrid2D g, double dt, const MHDGasConstants& gas, double ch,
                             bool periodic_x, bool periodic_y,
                             HalfPredictCompactStorage& half, bool prim_cache, double* d_smax_reset);

}
