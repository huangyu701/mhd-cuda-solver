#pragma once

#include <cmath>

#include "types_mhd.hpp"

// MHD slope limiters -- MHD counterpart of limiters_euler.hpp. The
// reconstruction (GPU fused advance_gpu_mhd, GPU separate reconstruct_gpu_mhd)
// only ever calls van Leer via slope_vanleer_cell; the CPU SIMD path
// (row_fused_mhd) keeps its own [[gnu::always_inline]] scalar copy, mirroring
// row_fused_euler.hpp. The minbee/superbee/van Albada/force-zero limiters below
// are a reference menu carried for parity with Euler (limiters_euler.hpp) -- they
// are NOT wired into any reconstruction path, so trying one is a one-line swap at
// the slope_vanleer_cell call sites.
namespace limiter_mhd {

HD inline double slope_vanleer_bf(double L, double C, double R) noexcept {
    const double dL = C - L;
    const double dR = R - C;
    const double aL = fabs(dL);
    const double aR = fabs(dR);
    const double s  = fmin(aL, aR);
    const double signed_s = (dL > 0.0) ? s : -s;
    constexpr double eps = 1.0e-12;
    const bool zero_out = (aR < eps) || (dL * dR <= 0.0);
    return zero_out ? 0.0 : signed_s;
}

HD inline MHDCons slope_vanleer_cell(const MHDCons& L, const MHDCons& C,
                                     const MHDCons& R) noexcept {
    return MHDCons(
        slope_vanleer_bf(L.rho, C.rho, R.rho),
        slope_vanleer_bf(L.mx,  C.mx,  R.mx),
        slope_vanleer_bf(L.my,  C.my,  R.my),
        slope_vanleer_bf(L.mz,  C.mz,  R.mz),
        slope_vanleer_bf(L.E,   C.E,   R.E),
        slope_vanleer_bf(L.bx,  C.bx,  R.bx),
        slope_vanleer_bf(L.by,  C.by,  R.by),
        slope_vanleer_bf(L.bz,  C.bz,  R.bz),
        slope_vanleer_bf(L.psi, C.psi, R.psi)
    );
}

// --- Reference limiter menu (parity with Euler; not wired into reconstruction) ---
// r-ratio form, ported verbatim from limiters_euler.hpp (limiter::minbee/etc.).

HD inline double minbee(double r) noexcept {
    if (r <= 0.0) return 0.0;
    if (r > 1.0)  return fmin(1.0, 2.0 / (1.0 + r));
    return r;
}

HD inline double forcezero(double r) noexcept {
    (void)r;
    return 0.0;
}

HD inline double superbee(double r) noexcept {
    if (r <= 0.0) return 0.0;
    if (r <= 0.5) return 2.0 * r;
    if (r <= 1.0) return 1.0;
    return fmin(fmin(r, 2.0 / (1.0 + r)), 2.0);
}

HD inline double vanalbada(double r) noexcept {
    if (r <= 0.0) return 0.0;
    return fmin(r * (1.0 + r) / (1.0 + r * r), 2.0 / (1.0 + r));
}

HD inline double ratio(double dL, double dR) noexcept {
    constexpr double eps = 1.0e-12;
    if (fabs(dR) < eps) return 0.0;
    return dL / dR;
}

HD inline double slope_minbee_bf(double L, double C, double R) noexcept {
    const double dL = C - L, dR = R - C;
    return minbee(ratio(dL, dR)) * dR;
}
HD inline double slope_superbee_bf(double L, double C, double R) noexcept {
    const double dL = C - L, dR = R - C;
    return superbee(ratio(dL, dR)) * dR;
}
HD inline double slope_vanalbada_bf(double L, double C, double R) noexcept {
    const double dL = C - L, dR = R - C;
    return vanalbada(ratio(dL, dR)) * dR;
}
HD inline double slope_forcezero_bf(double L, double C, double R) noexcept {
    const double dL = C - L, dR = R - C;
    return forcezero(ratio(dL, dR)) * dR;
}

HD inline MHDCons slope_minbee_cell(const MHDCons& L, const MHDCons& C,
                                    const MHDCons& R) noexcept {
    return MHDCons(
        slope_minbee_bf(L.rho, C.rho, R.rho), slope_minbee_bf(L.mx, C.mx, R.mx),
        slope_minbee_bf(L.my,  C.my,  R.my),  slope_minbee_bf(L.mz, C.mz, R.mz),
        slope_minbee_bf(L.E,   C.E,   R.E),   slope_minbee_bf(L.bx, C.bx, R.bx),
        slope_minbee_bf(L.by,  C.by,  R.by),  slope_minbee_bf(L.bz, C.bz, R.bz),
        slope_minbee_bf(L.psi, C.psi, R.psi)
    );
}
HD inline MHDCons slope_superbee_cell(const MHDCons& L, const MHDCons& C,
                                      const MHDCons& R) noexcept {
    return MHDCons(
        slope_superbee_bf(L.rho, C.rho, R.rho), slope_superbee_bf(L.mx, C.mx, R.mx),
        slope_superbee_bf(L.my,  C.my,  R.my),  slope_superbee_bf(L.mz, C.mz, R.mz),
        slope_superbee_bf(L.E,   C.E,   R.E),   slope_superbee_bf(L.bx, C.bx, R.bx),
        slope_superbee_bf(L.by,  C.by,  R.by),  slope_superbee_bf(L.bz, C.bz, R.bz),
        slope_superbee_bf(L.psi, C.psi, R.psi)
    );
}
HD inline MHDCons slope_vanalbada_cell(const MHDCons& L, const MHDCons& C,
                                       const MHDCons& R) noexcept {
    return MHDCons(
        slope_vanalbada_bf(L.rho, C.rho, R.rho), slope_vanalbada_bf(L.mx, C.mx, R.mx),
        slope_vanalbada_bf(L.my,  C.my,  R.my),  slope_vanalbada_bf(L.mz, C.mz, R.mz),
        slope_vanalbada_bf(L.E,   C.E,   R.E),   slope_vanalbada_bf(L.bx, C.bx, R.bx),
        slope_vanalbada_bf(L.by,  C.by,  R.by),  slope_vanalbada_bf(L.bz, C.bz, R.bz),
        slope_vanalbada_bf(L.psi, C.psi, R.psi)
    );
}

}
