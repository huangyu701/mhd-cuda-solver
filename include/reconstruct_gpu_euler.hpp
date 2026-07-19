#pragma once

#include <cassert>
#include <cstddef>
#include <cuda_runtime.h>

#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "device_grid_euler.hpp"
#include "euler.hpp"
#include "limiters_euler.hpp"
#include "types_euler.hpp"

#if defined(__CUDACC__)
#define GPU_INLINE HD __forceinline__
#else
#define GPU_INLINE HD inline
#endif

namespace reconstruct_gpu {

struct HalfPredictView {
    int nx_tot = 0;
    int ny_tot = 0;

    // Interior extent + ghost offsets, stashed at allocation so the flux stage
    // can map face<->cell indices without being handed the base grid again
    // (mirrors MHD, whose half-state views embed their geometry).
    int nx_int = 0;
    int ny_int = 0;
    int i_begin = 0;
    int j_begin = 0;

    Primitive* WxL = nullptr;
    Primitive* WxR = nullptr;
    Primitive* WyD = nullptr;
    Primitive* WyU = nullptr;

    Conserved* UxL = nullptr;
    Conserved* UxR = nullptr;
    Conserved* UyD = nullptr;
    Conserved* UyU = nullptr;

    GPU_INLINE int index(int i, int j) const noexcept {
#ifndef __CUDA_ARCH__
        assert(i >= 0 && i < nx_tot);
        assert(j >= 0 && j < ny_tot);
#endif
        return j * nx_tot + i;
    }

    GPU_INLINE bool valid() const noexcept {
        return nx_tot > 0 && ny_tot > 0 && WxL && WxR && WyD && WyU && UxL && UxR && UyD && UyU;
    }
};

class HalfPredictStorage {
public:
    HalfPredictStorage() = default;
    ~HalfPredictStorage();

    HalfPredictStorage(const HalfPredictStorage&) = delete;
    HalfPredictStorage& operator=(const HalfPredictStorage&) = delete;

    HalfPredictStorage(HalfPredictStorage&& other) noexcept;
    HalfPredictStorage& operator=(HalfPredictStorage&& other) noexcept;

    explicit HalfPredictStorage(const DeviceGrid2D& grid);

    void allocate(int nx_tot, int ny_tot);
    void allocate_like(const DeviceGrid2D& grid);
    void release() noexcept;
    void swap(HalfPredictStorage& other) noexcept;

    HalfPredictView view() const { return view_; }
    int nx_tot() const { return view_.nx_tot; }
    int ny_tot() const { return view_.ny_tot; }
    std::size_t num_cells_total() const;

private:
    HalfPredictView view_{};
};

namespace detail {

GPU_INLINE double max2(double a, double b) noexcept { return (a > b) ? a : b; }

GPU_INLINE void enforcePhysicalState(Primitive& W) noexcept {
    constexpr double rho_floor = 1.0e-12;
    constexpr double p_floor = 1.0e-12;
    W.rho = max2(W.rho, rho_floor);
    W.p = max2(W.p, p_floor);
}

GPU_INLINE Primitive safeConsToPrim(const Conserved& U, const GasConstants& gas) noexcept {
    Primitive W = euler::consToPrim(U, gas);
    enforcePhysicalState(W);
    return W;
}

GPU_INLINE void halfPredictCell(const Conserved& UxLn,
                                            const Conserved& Uij,
                                            const Conserved& UxRn,
                                            const Conserved& UyDn,
                                            const Conserved& UyUn,
                                            double dt,
                                            double dx,
                                            double dy,
                                            const GasConstants& gas,
                                            Conserved& UxL_half,
                                            Primitive& WxL_half,
                                            Conserved& UxR_half,
                                            Primitive& WxR_half,
                                            Conserved& UyD_half,
                                            Primitive& WyD_half,
                                            Conserved& UyU_half,
                                            Primitive& WyU_half) noexcept {
    const Conserved dx_slope = limiter::slope_vanleer(UxLn, Uij, UxRn);
    const Conserved dy_slope = limiter::slope_vanleer(UyDn, Uij, UyUn);

    const Conserved UxL = Uij - 0.5 * dx_slope;
    const Conserved UxR = Uij + 0.5 * dx_slope;
    const Conserved UyD = Uij - 0.5 * dy_slope;
    const Conserved UyU = Uij + 0.5 * dy_slope;

    const Primitive WxL = safeConsToPrim(UxL, gas);
    const Primitive WxR = safeConsToPrim(UxR, gas);
    const Primitive WyD = safeConsToPrim(UyD, gas);
    const Primitive WyU = safeConsToPrim(UyU, gas);

    const Conserved FL = euler::flux_x(UxL, WxL);
    const Conserved FR = euler::flux_x(UxR, WxR);
    const Conserved GD = euler::flux_y(UyD, WyD);
    const Conserved GU = euler::flux_y(UyU, WyU);

    const double rx = 0.5 * dt / dx;
    const double ry = 0.5 * dt / dy;
    const Conserved dU = rx * (FL - FR) + ry * (GD - GU);

    // Base-first association ((Uij + dU) +/- 0.5*slope), matching the MHD GPU
    // family and reconstruct_shared in advance_gpu_euler.cu -- keep the two in
    // sync: with the shared euler::maxSignalSpeed dt expression, separate and
    // fused are byte-identical under FMAD=false, guarded by
    // scripts/verify_euler_gpu_bitexact.sh (the Euler analog of mhd_verify).
    const Conserved base = Uij + dU;
    const Conserved sxh = 0.5 * dx_slope;
    const Conserved syh = 0.5 * dy_slope;
    UxL_half = base - sxh;
    UxR_half = base + sxh;
    UyD_half = base - syh;
    UyU_half = base + syh;

    WxL_half = safeConsToPrim(UxL_half, gas);
    WxR_half = safeConsToPrim(UxR_half, gas);
    WyD_half = safeConsToPrim(UyD_half, gas);
    WyU_half = safeConsToPrim(UyU_half, gas);
}

}

void build_half_pred_gpu(DeviceGrid2D grid,
                     double dt,
                     const GasConstants& gas,
                     HalfPredictStorage& half_pred);

GPU_INLINE void interfaceStatesX(const HalfPredictView& half_pred,
                                 int iL,
                                 int j,
                                 Primitive& WL_face,
                                 Conserved& UL_face,
                                 Primitive& WR_face,
                                 Conserved& UR_face) noexcept {
    const int kL = half_pred.index(iL, j);
    const int kR = half_pred.index(iL + 1, j);
    WL_face = half_pred.WxR[kL];
    UL_face = half_pred.UxR[kL];
    WR_face = half_pred.WxL[kR];
    UR_face = half_pred.UxL[kR];
    detail::enforcePhysicalState(WL_face);
    detail::enforcePhysicalState(WR_face);
}

GPU_INLINE void interfaceStatesY(const HalfPredictView& half_pred,
                                 int i,
                                 int jB,
                                 Primitive& WB_face,
                                 Conserved& UB_face,
                                 Primitive& WT_face,
                                 Conserved& UT_face) noexcept {
    const int kB = half_pred.index(i, jB);
    const int kT = half_pred.index(i, jB + 1);
    WB_face = half_pred.WyU[kB];
    UB_face = half_pred.UyU[kB];
    WT_face = half_pred.WyD[kT];
    UT_face = half_pred.UyD[kT];
    detail::enforcePhysicalState(WB_face);
    detail::enforcePhysicalState(WT_face);
}

}

#undef GPU_INLINE
