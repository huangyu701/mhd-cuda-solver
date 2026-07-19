#include "flux_gpu_mhd.hpp"

#include "cuda_check.hpp"
#include "mhd.hpp"
#include "riemann_mhd.hpp"
#include "types_mhd.hpp"

#include <cuda_runtime.h>

namespace flux_gpu_mhd {

namespace {


__device__ __forceinline__ MHDPrim prim_from_cache(const MHDCons& U,
                                                   double u, double v, double w,
                                                   const MHDGasConstants& gas);

// M3 lifetime-reduced HLLD variant, aligned with Euler lifetime-opt concept.
// E9 lifetime probe; GPU-only, selected by `--advance opt --gpu-lifetime on`;
// M3 remains lifetime off by default. The selected-side inner-state
// evaluation is part of the shared mhd::hlld_flux_x itself (2026-07-17), so
// this variant differs from the shared solver by evaluation PLACEMENT only --
// same formulas, same per-expression operation order, same work:
//  - the outer fluxes FL/FR are no longer materialised up front and held
//    across the whole fan; each is consumed into FsL/FsR immediately after its
//    side's star state;
//  - the supersonic early returns compute their flux inside the branch;
//  - the unreachable-unless-NaN fallback tail recomputes the outer fluxes via
//    the convenience overload (consToPrim(UL) reproduces WL bit-for-bit).
// Default builds compile this as a separate M3 kernel symbol; host dispatch selects it.
template <bool PrimCache>
__device__ __forceinline__ MHDCons hlld_flux_x_lifetime_opt(const MHDCons& UL_in, const MHDCons& UR_in,
                                                  const MHDGasConstants& gas, double ch,
                                                  double uL = 0.0, double vL = 0.0, double wL = 0.0,
                                                  double uR = 0.0, double vR = 0.0, double wR = 0.0) {
    MHDCons UL = UL_in, UR = UR_in;
    double bx_s, psi_s;
    mhd::glmInterface(UL, UR, ch, bx_s, psi_s);
    const double Bx = bx_s;

    MHDPrim WL, WR;
    if constexpr (PrimCache) {
        WL = prim_from_cache(UL, uL, vL, wL, gas);
        WR = prim_from_cache(UR, uR, vR, wR, gas);
    } else {
        WL = mhd::consToPrim(UL, gas);
        WR = mhd::consToPrim(UR, gas);
    }

    double SL, SR;
    mhd::waveSpeeds(WL, WR, gas, ch, SL, SR);

    MHDCons F;
    if (SL >= 0.0) {
        F = mhd::flux_x(UL, WL, ch);
        F.bx = psi_s; F.psi = ch*ch*bx_s; return F;
    }
    if (SR <= 0.0) {
        F = mhd::flux_x(UR, WR, ch);
        F.bx = psi_s; F.psi = ch*ch*bx_s; return F;
    }

    const double pTL = WL.p + 0.5*(Bx*Bx + WL.by*WL.by + WL.bz*WL.bz);
    const double pTR = WR.p + 0.5*(Bx*Bx + WR.by*WR.by + WR.bz*WR.bz);

    const double denomM = (SR - WR.u)*WR.rho - (SL - WL.u)*WL.rho;
    const double SM = ((SR - WR.u)*WR.rho*WR.u - (SL - WL.u)*WL.rho*WL.u
                       - pTR + pTL) / denomM;
    const double pTs = ((SR - WR.u)*WR.rho*pTL - (SL - WL.u)*WL.rho*pTR
                        + WL.rho*WR.rho*(SR - WR.u)*(SL - WL.u)*(WR.u - WL.u))
                       / denomM;

    auto starState = [&](const MHDPrim& W, double E, double S, MHDCons& Us, double& rhos) {
        const double rhoS = W.rho * (S - W.u) / (S - SM);
        rhos = rhoS;
        const double denom = W.rho * (S - W.u) * (S - SM) - Bx*Bx;
        double vs, ws, bys, bzs;
        if (hd::abs(denom) < 1e-30 * (W.rho * (S - W.u) * (S - W.u) + 1.0)) {
            vs  = W.v; ws  = W.w;
            bys = W.by; bzs = W.bz;
        } else {
            const double inv = 1.0 / denom;
            vs  = W.v - Bx*W.by*(SM - W.u) * inv;
            ws  = W.w - Bx*W.bz*(SM - W.u) * inv;
            bys = W.by * (W.rho*(S - W.u)*(S - W.u) - Bx*Bx) * inv;
            bzs = W.bz * (W.rho*(S - W.u)*(S - W.u) - Bx*Bx) * inv;
        }
        const double vdotB  = W.u*Bx + W.v*W.by + W.w*W.bz;
        const double vsdotB = SM*Bx + vs*bys + ws*bzs;
        const double Es = ((S - W.u)*E - (W.p + 0.5*(Bx*Bx + W.by*W.by + W.bz*W.bz))*W.u
                           + pTs*SM + Bx*(vdotB - vsdotB)) / (S - SM);
        Us.rho = rhoS;
        Us.mx  = rhoS * SM;
        Us.my  = rhoS * vs;
        Us.mz  = rhoS * ws;
        Us.by  = bys;
        Us.bz  = bzs;
        Us.E   = Es;
        Us.bx  = Bx;
        Us.psi = psi_s;
    };

    // Each side's outer flux is consumed here and never held across the fan.
    MHDCons UsL;
    double rhosL;
    starState(WL, UL.E, SL, UsL, rhosL);
    const MHDCons FsL = mhd::flux_x(UL, WL, ch) + SL * (UsL - UL);

    MHDCons UsR;
    double rhosR;
    starState(WR, UR.E, SR, UsR, rhosR);
    const MHDCons FsR = mhd::flux_x(UR, WR, ch) + SR * (UsR - UR);

    const double sqrtL = hd::sqrt(rhosL);
    const double sqrtR = hd::sqrt(rhosR);
    const double SsL = SM - hd::abs(Bx) / sqrtL;
    const double SsR = SM + hd::abs(Bx) / sqrtR;

    const bool degenerate = (hd::abs(Bx) < 1e-12 * (1.0 + hd::abs(SR - SL)));

    if (!degenerate) {
        // Only one side of the double-star fan can contribute to this face.
        // Delay the common inner-state algebra until the wave-speed tests say
        // it is needed, then materialise just the selected side. This preserves
        // every selected expression but avoids holding UssL/UssR and FssL/FssR
        // simultaneously in the register-capped M3-1 kernel.
        if (SL <= 0.0 && 0.0 <= SsL) {
            F = FsL;
        } else if (SsR <= 0.0 && 0.0 <= SR) {
            F = FsR;
        } else {
            const double sgn = (Bx > 0.0) ? 1.0 : -1.0;
            const double denomV = sqrtL + sqrtR;
            const double vss  = (sqrtL*UsL.my/rhosL + sqrtR*UsR.my/rhosR
                                 + (UsR.by - UsL.by)*sgn) / denomV;
            const double wss  = (sqrtL*UsL.mz/rhosL + sqrtR*UsR.mz/rhosR
                                 + (UsR.bz - UsL.bz)*sgn) / denomV;
            const double byss = (sqrtL*UsR.by + sqrtR*UsL.by
                                 + sqrtL*sqrtR*(UsR.my/rhosR - UsL.my/rhosL)*sgn) / denomV;
            const double bzss = (sqrtL*UsR.bz + sqrtR*UsL.bz
                                 + sqrtL*sqrtR*(UsR.mz/rhosR - UsL.mz/rhosL)*sgn) / denomV;
            const double vssdotB = SM*Bx + vss*byss + wss*bzss;

            auto innerState = [&](const MHDCons& Us, double rhos, double sign_side) {
                const double vsdotB = SM*Bx + (Us.my/rhos)*Us.by + (Us.mz/rhos)*Us.bz;
                MHDCons Uss;
                Uss.rho = rhos;
                Uss.mx  = rhos * SM;
                Uss.my  = rhos * vss;
                Uss.mz  = rhos * wss;
                Uss.by  = byss;
                Uss.bz  = bzss;
                Uss.E   = Us.E + sign_side * hd::sqrt(rhos) * (vsdotB - vssdotB) * sgn;
                Uss.bx  = Bx;
                Uss.psi = psi_s;
                return Uss;
            };
            if (SsL <= 0.0 && 0.0 <= SM) {
                const MHDCons UssL = innerState(UsL, rhosL, -1.0);
                F = FsL + SsL * (UssL - UsL);
            } else if (SM <= 0.0 && 0.0 <= SsR) {
                const MHDCons UssR = innerState(UsR, rhosR, +1.0);
                F = FsR + SsR * (UssR - UsR);
            } else {
                F = 0.5 * (mhd::flux_x(UL, gas, ch) + mhd::flux_x(UR, gas, ch));
            }
        }
    } else {
        if      (SL <= 0.0 && 0.0 <= SM) F = FsL;
        else if (SM <= 0.0 && 0.0 <= SR) F = FsR;
        else F = 0.5 * (mhd::flux_x(UL, gas, ch) + mhd::flux_x(UR, gas, ch));
    }
    F.bx  = psi_s;
    F.psi = ch * ch * bx_s;
    return F;
}

template <MHDSolverType S, bool LifetimeOpt = false>
__device__ __forceinline__ MHDCons riemann_x_dispatch(const MHDCons& L, const MHDCons& R,
                                                      const MHDGasConstants& gas, double ch) {
    if constexpr (S == MHDSolverType::HLLD) {
        if constexpr (LifetimeOpt) return hlld_flux_x_lifetime_opt<false>(L, R, gas, ch);
        else return mhd::hlld_flux_x(L, R, gas, ch);
    }
    else                             return mhd::hll_flux_x (L, R, gas, ch);
}

// E9 primitive-cache probe, aligned with Euler primitive-cache concept; selected by `--advance opt --gpu-prim-cache on`.
// prim_from_cache replays consToPrim with the division
// part (inv_rho -> u,v,w) replaced by the cached velocities the opt
// reconstruct kernel wrote for this half state. It must be called AFTER
// glmInterface, exactly where consToPrim sits in the default solver, so mag
// and p pick up the mutated interface Bn -- the cache can never carry p
// because the GLM solve rewrites Bn per face (see reconstruct_gpu_mhd.hpp).
__device__ __forceinline__ MHDPrim prim_from_cache(const MHDCons& U,
                                                   double u, double v, double w,
                                                   const MHDGasConstants& gas) {
    const double kin = 0.5 * U.rho * (u*u + v*v + w*w);
    const double mag = 0.5 * (U.bx*U.bx + U.by*U.by + U.bz*U.bz);
    const double p   = gas.gm1 * (U.E - kin - mag);
    return MHDPrim(U.rho, u, v, w, p, U.bx, U.by, U.bz, U.psi);
}

// Cached-prim HLLD: byte-for-byte the structure of mhd::hlld_flux_x with the
// two consToPrim calls replaced by prim_from_cache. Kept default-shaped (NOT
// based on the lifetime-opt variant) so a prim-cache A/B isolates the cache alone.
__device__ __forceinline__ MHDCons hlld_flux_x_prim_cache(const MHDCons& UL_in, const MHDCons& UR_in,
                                                  double uL, double vL, double wL,
                                                  double uR, double vR, double wR,
                                                  const MHDGasConstants& gas, double ch) {
    MHDCons UL = UL_in, UR = UR_in;
    double bx_s, psi_s;
    mhd::glmInterface(UL, UR, ch, bx_s, psi_s);
    const double Bx = bx_s;

    const MHDPrim WL = prim_from_cache(UL, uL, vL, wL, gas);
    const MHDPrim WR = prim_from_cache(UR, uR, vR, wR, gas);

    double SL, SR;
    mhd::waveSpeeds(WL, WR, gas, ch, SL, SR);

    const MHDCons FL = mhd::flux_x(UL, WL, ch);
    const MHDCons FR = mhd::flux_x(UR, WR, ch);

    MHDCons F;
    if (SL >= 0.0) { F = FL; F.bx = psi_s; F.psi = ch*ch*bx_s; return F; }
    if (SR <= 0.0) { F = FR; F.bx = psi_s; F.psi = ch*ch*bx_s; return F; }

    const double pTL = WL.p + 0.5*(Bx*Bx + WL.by*WL.by + WL.bz*WL.bz);
    const double pTR = WR.p + 0.5*(Bx*Bx + WR.by*WR.by + WR.bz*WR.bz);

    const double denomM = (SR - WR.u)*WR.rho - (SL - WL.u)*WL.rho;
    const double SM = ((SR - WR.u)*WR.rho*WR.u - (SL - WL.u)*WL.rho*WL.u
                       - pTR + pTL) / denomM;
    const double pTs = ((SR - WR.u)*WR.rho*pTL - (SL - WL.u)*WL.rho*pTR
                        + WL.rho*WR.rho*(SR - WR.u)*(SL - WL.u)*(WR.u - WL.u))
                       / denomM;

    auto starState = [&](const MHDPrim& W, double E, double S, MHDCons& Us, double& rhos) {
        const double rhoS = W.rho * (S - W.u) / (S - SM);
        rhos = rhoS;
        const double denom = W.rho * (S - W.u) * (S - SM) - Bx*Bx;
        double vs, ws, bys, bzs;
        if (hd::abs(denom) < 1e-30 * (W.rho * (S - W.u) * (S - W.u) + 1.0)) {
            vs  = W.v; ws  = W.w;
            bys = W.by; bzs = W.bz;
        } else {
            const double inv = 1.0 / denom;
            vs  = W.v - Bx*W.by*(SM - W.u) * inv;
            ws  = W.w - Bx*W.bz*(SM - W.u) * inv;
            bys = W.by * (W.rho*(S - W.u)*(S - W.u) - Bx*Bx) * inv;
            bzs = W.bz * (W.rho*(S - W.u)*(S - W.u) - Bx*Bx) * inv;
        }
        const double vdotB  = W.u*Bx + W.v*W.by + W.w*W.bz;
        const double vsdotB = SM*Bx + vs*bys + ws*bzs;
        const double Es = ((S - W.u)*E - (W.p + 0.5*(Bx*Bx + W.by*W.by + W.bz*W.bz))*W.u
                           + pTs*SM + Bx*(vdotB - vsdotB)) / (S - SM);
        Us.rho = rhoS;
        Us.mx  = rhoS * SM;
        Us.my  = rhoS * vs;
        Us.mz  = rhoS * ws;
        Us.by  = bys;
        Us.bz  = bzs;
        Us.E   = Es;
        Us.bx  = Bx;
        Us.psi = psi_s;
    };

    MHDCons UsL, UsR;
    double rhosL, rhosR;
    starState(WL, UL.E, SL, UsL, rhosL);
    starState(WR, UR.E, SR, UsR, rhosR);

    const double sqrtL = hd::sqrt(rhosL);
    const double sqrtR = hd::sqrt(rhosR);
    const double SsL = SM - hd::abs(Bx) / sqrtL;
    const double SsR = SM + hd::abs(Bx) / sqrtR;

    const bool degenerate = (hd::abs(Bx) < 1e-12 * (1.0 + hd::abs(SR - SL)));

    const MHDCons FsL = FL + SL * (UsL - UL);
    const MHDCons FsR = FR + SR * (UsR - UR);

    if (!degenerate) {
        // Same selected-side inner-state evaluation as mhd::hlld_flux_x, so
        // the cache variant differs from the shared solver only by the
        // primitive source.
        if      (SL  <= 0.0 && 0.0 <= SsL) F = FsL;
        else if (SsR <= 0.0 && 0.0 <= SR ) F = FsR;
        else {
            const double sgn = (Bx > 0.0) ? 1.0 : -1.0;
            const double denomV = sqrtL + sqrtR;
            const double vss  = (sqrtL*UsL.my/rhosL + sqrtR*UsR.my/rhosR
                                 + (UsR.by - UsL.by)*sgn) / denomV;
            const double wss  = (sqrtL*UsL.mz/rhosL + sqrtR*UsR.mz/rhosR
                                 + (UsR.bz - UsL.bz)*sgn) / denomV;
            const double byss = (sqrtL*UsR.by + sqrtR*UsL.by
                                 + sqrtL*sqrtR*(UsR.my/rhosR - UsL.my/rhosL)*sgn) / denomV;
            const double bzss = (sqrtL*UsR.bz + sqrtR*UsL.bz
                                 + sqrtL*sqrtR*(UsR.mz/rhosR - UsL.mz/rhosL)*sgn) / denomV;
            const double vssdotB = SM*Bx + vss*byss + wss*bzss;

            auto innerState = [&](const MHDCons& Us, double rhos, double sign_side) {
                const double vsdotB = SM*Bx + (Us.my/rhos)*Us.by + (Us.mz/rhos)*Us.bz;
                MHDCons Uss;
                Uss.rho = rhos;
                Uss.mx  = rhos * SM;
                Uss.my  = rhos * vss;
                Uss.mz  = rhos * wss;
                Uss.by  = byss;
                Uss.bz  = bzss;
                Uss.E   = Us.E + sign_side * hd::sqrt(rhos) * (vsdotB - vssdotB) * sgn;
                Uss.bx  = Bx;
                Uss.psi = psi_s;
                return Uss;
            };
            if      (SsL <= 0.0 && 0.0 <= SM ) {
                const MHDCons UssL = innerState(UsL, rhosL, -1.0);
                F = FsL + SsL * (UssL - UsL);
            } else if (SM  <= 0.0 && 0.0 <= SsR) {
                const MHDCons UssR = innerState(UsR, rhosR, +1.0);
                F = FsR + SsR * (UssR - UsR);
            } else {
                F = 0.5 * (FL + FR);
            }
        }
    } else {
        if      (SL <= 0.0 && 0.0 <= SM) F = FsL;
        else if (SM <= 0.0 && 0.0 <= SR) F = FsR;
        else F = 0.5 * (FL + FR);
    }
    F.bx  = psi_s;
    F.psi = ch * ch * bx_s;
    return F;
}

// Cached-prim dispatch for the fused kernel's single Riemann call. Only HLLD
// consumes the cache (the probe's declared scope); HLL takes the plain path
// and the cached values are ignored.
template <MHDSolverType S, bool LifetimeOpt = false>
__device__ __forceinline__ MHDCons riemann_x_dispatch_pc(const MHDCons& L, const MHDCons& R,
                                                         double uL, double vL, double wL,
                                                         double uR, double vR, double wR,
                                                         const MHDGasConstants& gas, double ch) {
    if constexpr (S == MHDSolverType::HLLD) {
        if constexpr (LifetimeOpt) return hlld_flux_x_lifetime_opt<true>(L, R, gas, ch, uL, vL, wL, uR, vR, wR);
        else return hlld_flux_x_prim_cache(L, R, uL, vL, wL, uR, vR, wR, gas, ch);
    }
    else
        return mhd::hll_flux_x(L, R, gas, ch);
}

template <MHDSolverType S>
__device__ __forceinline__ MHDCons riemann_y_swap(const MHDCons& UD, const MHDCons& UU,
                                                  const MHDGasConstants& gas, double ch) {
    const MHDCons UD_sw = mhd::swapXY(UD);
    const MHDCons UU_sw = mhd::swapXY(UU);
    const MHDCons F_sw  = riemann_x_dispatch<S>(UD_sw, UU_sw, gas, ch);
    return mhd::swapXY(F_sw);
}

template <MHDSolverType S>
__global__ void flux_x_kernel(DeviceMHDGrid2D UxL, DeviceMHDGrid2D UxR,
                              MHDGasConstants gas, double ch, FaceFluxView Fx) {
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    const int fj = blockIdx.y * blockDim.y + threadIdx.y;
    if (fi >= Fx.nx || fj >= Fx.ny) return;
    const int ib = UxL.i_begin();
    const int jb = UxL.j_begin();
    const int gi_L = ib + fi - 1;
    const int gi_R = ib + fi;
    const int gj   = jb + fj;
    const MHDCons L = UxR.load(gi_L, gj);
    const MHDCons R = UxL.load(gi_R, gj);
    const MHDCons F = riemann_x_dispatch<S>(L, R, gas, ch);
    const std::size_t k = Fx.index(fi, fj);
    Fx.rho[k]=F.rho; Fx.mx[k]=F.mx; Fx.my[k]=F.my; Fx.mz[k]=F.mz;
    Fx.by [k]=F.by;  Fx.bz[k]=F.bz; Fx.E [k]=F.E;
    Fx.bx [k]=F.bx;  Fx.psi[k]=F.psi;
}

template <MHDSolverType S>
__global__ void flux_y_kernel(DeviceMHDGrid2D UyD, DeviceMHDGrid2D UyU,
                              MHDGasConstants gas, double ch, FaceFluxView Fy) {
    const int fi = blockIdx.x * blockDim.x + threadIdx.x;
    const int fj = blockIdx.y * blockDim.y + threadIdx.y;
    if (fi >= Fy.nx || fj >= Fy.ny) return;
    const int ib = UyD.i_begin();
    const int jb = UyD.j_begin();
    const int gj_S = jb + fj - 1;
    const int gj_N = jb + fj;
    const int gi   = ib + fi;
    const MHDCons L = UyU.load(gi, gj_S);
    const MHDCons R = UyD.load(gi, gj_N);
    const MHDCons F = riemann_y_swap<S>(L, R, gas, ch);
    const std::size_t k = Fy.index(fi, fj);
    Fy.rho[k]=F.rho; Fy.mx[k]=F.mx; Fy.my[k]=F.my; Fy.mz[k]=F.mz;
    Fy.by [k]=F.by;  Fy.bz[k]=F.bz; Fy.E [k]=F.E;
    Fy.bx [k]=F.bx;  Fy.psi[k]=F.psi;
}

// ---- Opt-only fused flux+update kernel -------------------------------------
// Computes both face fluxes into shared-memory tiles and applies the
// conservative update (+ GLM psi damping + next-step signal-speed reduction)
// in the same launch. Removes the global-memory round-trip of the face fluxes
// (18 stores + 36 loads per cell in the flux->update pair) at the cost of
// re-solving the block-edge faces once per neighboring block (~9% extra
// Riemann solves for a 16x8 block). Face values and the update expression are
// identical to flux_xy_fused_kernel / update_kernel<true>, so the result stays
// byte-identical (mhd_verify).

// The fused flux-update tile is frozen at 16x8 (the joint tile x bound sweep,
// job 31320591, was restricted to 128-thread blocks).
constexpr int kFuBx = 16;
constexpr int kFuBy = 8;
constexpr int kFuThreads = kFuBx * kFuBy;
constexpr int kFuWarp = 32;

// Frozen production launch bound: four blocks/SM.

__device__ inline double fu_atomic_max_double(double* addr, double value) {
    auto* p = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *p, assumed;
    while (true) {
        assumed = old;
        const double ov = __longlong_as_double(static_cast<long long>(assumed));
        if (ov >= value) break;
        old = atomicCAS(p, assumed,
                        static_cast<unsigned long long>(__double_as_longlong(value)));
        if (old == assumed) break;
    }
    return __longlong_as_double(static_cast<long long>(old));
}

__device__ __forceinline__ double fu_warp_reduce_max(double v) {
    for (int off = kFuWarp / 2; off > 0; off >>= 1)
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

// Face tiles: x faces need one extra column (west+east per row of cells),
// y faces one extra row.
struct FuFaceXTile {
    double rho[kFuBy][kFuBx+1], mx[kFuBy][kFuBx+1], my[kFuBy][kFuBx+1],
           mz [kFuBy][kFuBx+1], E [kFuBy][kFuBx+1], bx[kFuBy][kFuBx+1],
           by [kFuBy][kFuBx+1], bz[kFuBy][kFuBx+1], psi[kFuBy][kFuBx+1];
};
struct FuFaceYTile {
    double rho[kFuBy+1][kFuBx], mx[kFuBy+1][kFuBx], my[kFuBy+1][kFuBx],
           mz [kFuBy+1][kFuBx], E [kFuBy+1][kFuBx], bx[kFuBy+1][kFuBx],
           by [kFuBy+1][kFuBx], bz[kFuBy+1][kFuBx], psi[kFuBy+1][kFuBx];
};

template <typename Tile>
__device__ __forceinline__ void fu_store(Tile& f, int r, int c, const MHDCons& U) {
    f.rho[r][c]=U.rho; f.mx[r][c]=U.mx; f.my[r][c]=U.my; f.mz[r][c]=U.mz;
    f.by [r][c]=U.by;  f.bz[r][c]=U.bz; f.E [r][c]=U.E;
    f.bx [r][c]=U.bx;  f.psi[r][c]=U.psi;
}
template <typename Tile>
__device__ __forceinline__ MHDCons fu_load(const Tile& f, int r, int c) {
    return MHDCons(f.rho[r][c], f.mx[r][c], f.my[r][c], f.mz[r][c],
                   f.E [r][c], f.bx[r][c], f.by [r][c],
                   f.bz [r][c], f.psi[r][c]);
}

template <MHDSolverType S, bool LifetimeOpt, bool PrimCache>
__global__ __launch_bounds__(kFuThreads, 4)
void flux_update_fused_kernel(DeviceMHDGrid2D grid, DeviceMHDGrid2D Unew,
                              DeviceMHDGrid2D base, DeviceMHDGrid2D sx_half,
                              DeviceMHDGrid2D sy_half,
                              reconstruct_gpu_mhd::PrimCacheView pc,
                              double dt, MHDGasConstants gas, double ch,
                              double psi_damp, double* smax_out) {
    __shared__ FuFaceXTile s_fx;
    __shared__ FuFaceYTile s_fy;
    __shared__ double s_warp_max[kFuThreads / kFuWarp];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * kFuBx + tx;
    const int lane = tid & (kFuWarp - 1);
    const int warp = tid / kFuWarp;

    const int ib = grid.i_begin(), ie = grid.i_end();
    const int jb = grid.j_begin(), je = grid.j_end();
    const int gi = blockIdx.x * kFuBx + ib + tx;
    const int gj = blockIdx.y * kFuBy + jb + ty;
    const bool in_range = (gi < ie) && (gj < je);

    // Phase 1: face fluxes into shared memory. The block needs (kFuBx+1)*kFuBy
    // x-faces plus kFuBx*(kFuBy+1) y-faces (280 for 16x8); assigning the extra
    // east/north faces to the edge threads serializes a whole additional HLLD
    // solve behind 2/32-utilized warps, so instead ALL faces are linearized and
    // dealt round-robin across the block (2-3 per thread, uniform). x- and
    // y-faces share the single riemann_x_dispatch call -- a y-face only swaps
    // its inputs/output (mhd::swapXY register shuffles) -- so the divergence
    // between the two face kinds never covers the expensive Riemann solve.
    // L/R construction (base +/- half-slope) matches flux_xy_fused_kernel.
    {
        constexpr int nfx = (kFuBx + 1) * kFuBy;             // x-face slots
        constexpr int nfaces = nfx + kFuBx * (kFuBy + 1);    // + y-face slots
        const int bi0 = blockIdx.x * kFuBx + ib;             // block cell origin
        const int bj0 = blockIdx.y * kFuBy + jb;
        for (int f = tid; f < nfaces; f += kFuThreads) {
            const bool is_x = (f < nfx);
            int r, c, ci, cj;   // tile slot + global cell of the face's R side
            if (is_x) {
                r = f / (kFuBx + 1); c = f % (kFuBx + 1);
                ci = bi0 + c; cj = bj0 + r;
                if (ci > ie || cj >= je) continue;   // face unused by any cell
            } else {
                const int f2 = f - nfx;
                r = f2 / kFuBx; c = f2 % kFuBx;
                ci = bi0 + c; cj = bj0 + r;
                if (ci >= ie || cj > je) continue;
            }
            MHDCons L, R;
            if constexpr (PrimCache) {
            double uL, vL, wL, uR, vR, wR;
            if (is_x) {
                L = base.load(ci - 1, cj) + sx_half.load(ci - 1, cj);
                R = base.load(ci,     cj) - sx_half.load(ci,     cj);
                const std::size_t kL = grid.flat_index(ci - 1, cj);
                const std::size_t kR = grid.flat_index(ci,     cj);
                uL = pc.xRu[kL]; vL = pc.xRv[kL]; wL = pc.xRw[kL];
                uR = pc.xLu[kR]; vR = pc.xLv[kR]; wR = pc.xLw[kR];
            } else {
                L = mhd::swapXY(base.load(ci, cj - 1) + sy_half.load(ci, cj - 1));
                R = mhd::swapXY(base.load(ci, cj)     - sy_half.load(ci, cj));
                // swapXY exchanges mx<->my, so the face-normal velocity of the
                // swapped state is the cached v and vice versa.
                const std::size_t kL = grid.flat_index(ci, cj - 1);
                const std::size_t kR = grid.flat_index(ci, cj);
                uL = pc.yUv[kL]; vL = pc.yUu[kL]; wL = pc.yUw[kL];
                uR = pc.yDv[kR]; vR = pc.yDu[kR]; wR = pc.yDw[kR];
            }
            const MHDCons F = riemann_x_dispatch_pc<S, LifetimeOpt>(L, R, uL, vL, wL, uR, vR, wR, gas, ch);
                if (is_x) fu_store(s_fx, r, c, F);
                else      fu_store(s_fy, r, c, mhd::swapXY(F));
            } else {
                if (is_x) {
                L = base.load(ci - 1, cj) + sx_half.load(ci - 1, cj);
                R = base.load(ci,     cj) - sx_half.load(ci,     cj);
            } else {
                L = mhd::swapXY(base.load(ci, cj - 1) + sy_half.load(ci, cj - 1));
                R = mhd::swapXY(base.load(ci, cj)     - sy_half.load(ci, cj));
            }
                const MHDCons F = riemann_x_dispatch<S, LifetimeOpt>(L, R, gas, ch);
            if (is_x) fu_store(s_fx, r, c, F);
            else      fu_store(s_fy, r, c, mhd::swapXY(F));
            }
        }
    }
    __syncthreads();

    // Phase 2: conservative update + psi damp + signal-speed reduction, same
    // arithmetic as update_kernel<true>.
    double local_max = 0.0;
    if (in_range) {
        const MHDCons FxL = fu_load(s_fx, ty, tx);
        const MHDCons FxR = fu_load(s_fx, ty, tx + 1);
        const MHDCons GyS = fu_load(s_fy, ty, tx);
        const MHDCons GyN = fu_load(s_fy, ty + 1, tx);
        const double rx = dt / grid.dx();
        const double ry = dt / grid.dy();
        const MHDCons Uc = grid.load(gi, gj);
        MHDCons Uupd = Uc - rx * (FxR - FxL) - ry * (GyN - GyS);
        Uupd.psi *= psi_damp;
        Unew.store(gi, gj, Uupd);
        local_max = mhd::maxSignalSpeed(Uupd, gas);
    }
    local_max = fu_warp_reduce_max(local_max);
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (kFuThreads / kFuWarp)) ? s_warp_max[lane] : 0.0;
        v = fu_warp_reduce_max(v);
        if (lane == 0) fu_atomic_max_double(smax_out, v);
    }
}

}

FluxStorage::~FluxStorage() { release(); }

void FluxStorage::allocate_like(const DeviceMHDGrid2D& g) {
    release();
    fx_nx = g.nx() + 1; fx_ny = g.ny();
    fy_nx = g.nx();     fy_ny = g.ny() + 1;
    const std::size_t fx_n = static_cast<std::size_t>(fx_nx) * fx_ny;
    const std::size_t fy_n = static_cast<std::size_t>(fy_nx) * fy_ny;
    alloc_bytes_ = 9 * (fx_n + fy_n) * sizeof(double);
    check_cuda(cudaMalloc(&alloc_block_, alloc_bytes_), "alloc FluxStorage");
    auto* base = static_cast<double*>(alloc_block_);
    for (int v = 0; v < 9; ++v) {
        Fx[v] = base + static_cast<std::size_t>(v) * fx_n;
        Fy[v] = base + 9 * fx_n + static_cast<std::size_t>(v) * fy_n;
    }
}

void FluxStorage::release() noexcept {
    if (alloc_block_) { cudaFree(alloc_block_); alloc_block_ = nullptr; }
    alloc_bytes_ = 0;
    for (int v = 0; v < 9; ++v) {
        Fx[v] = nullptr;
        Fy[v] = nullptr;
    }
    fx_nx = fx_ny = fy_nx = fy_ny = 0;
}

void compute_fluxes_x_gpu(const reconstruct_gpu_mhd::HalfPredictView& half,
                          FaceFluxView Fx,
                          const MHDGasConstants& gas, double ch, MHDSolverType solver) {
    const dim3 block(16, 16);
    const dim3 grid_fx((Fx.nx + 16 - 1)/16, (Fx.ny + 16 - 1)/16);
    if (solver == MHDSolverType::HLLD) {
        flux_x_kernel<MHDSolverType::HLLD><<<grid_fx, block>>>(half.UxL, half.UxR, gas, ch, Fx);
    } else {
        flux_x_kernel<MHDSolverType::HLL ><<<grid_fx, block>>>(half.UxL, half.UxR, gas, ch, Fx);
    }
    check_cuda(cudaGetLastError(), "launch flux_x_kernel");
}

void compute_fluxes_y_gpu(const reconstruct_gpu_mhd::HalfPredictView& half,
                          FaceFluxView Fy,
                          const MHDGasConstants& gas, double ch, MHDSolverType solver) {
    const dim3 block(16, 16);
    const dim3 grid_fy((Fy.nx + 16 - 1)/16, (Fy.ny + 16 - 1)/16);
    if (solver == MHDSolverType::HLLD) {
        flux_y_kernel<MHDSolverType::HLLD><<<grid_fy, block>>>(half.UyD, half.UyU, gas, ch, Fy);
    } else {
        flux_y_kernel<MHDSolverType::HLL ><<<grid_fy, block>>>(half.UyD, half.UyU, gas, ch, Fy);
    }
    check_cuda(cudaGetLastError(), "launch flux_y_kernel");
}

void flux_update_fused_gpu(const reconstruct_gpu_mhd::HalfPredictCompactView& half,
                           DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                           double dt, const MHDGasConstants& gas, double ch,
                           MHDSolverType solver,
                           bool lifetime_opt, bool prim_cache,
                           double psi_damp, double* d_smax_scratch) {
    const dim3 block(kFuBx, kFuBy);
    const dim3 grid_up((g.nx() + kFuBx - 1) / kFuBx,
                       (g.ny() + kFuBy - 1) / kFuBy);
    if (solver == MHDSolverType::HLLD) {
        if (lifetime_opt && prim_cache) {
            flux_update_fused_kernel<MHDSolverType::HLLD, true, true><<<grid_up, block>>>(
                g, Unew, half.base, half.sx_half, half.sy_half, half.pc,
                dt, gas, ch, psi_damp, d_smax_scratch);
        } else if (lifetime_opt) {
            flux_update_fused_kernel<MHDSolverType::HLLD, true, false><<<grid_up, block>>>(
                g, Unew, half.base, half.sx_half, half.sy_half, half.pc,
                dt, gas, ch, psi_damp, d_smax_scratch);
        } else if (prim_cache) {
            flux_update_fused_kernel<MHDSolverType::HLLD, false, true><<<grid_up, block>>>(
                g, Unew, half.base, half.sx_half, half.sy_half, half.pc,
                dt, gas, ch, psi_damp, d_smax_scratch);
        } else {
            flux_update_fused_kernel<MHDSolverType::HLLD, false, false><<<grid_up, block>>>(
                g, Unew, half.base, half.sx_half, half.sy_half, half.pc,
                dt, gas, ch, psi_damp, d_smax_scratch);
        }
    } else {
        flux_update_fused_kernel<MHDSolverType::HLL, false, false><<<grid_up, block>>>(
            g, Unew, half.base, half.sx_half, half.sy_half, half.pc,
            dt, gas, ch, psi_damp, d_smax_scratch);
    }
    check_cuda(cudaGetLastError(), "launch flux_update_fused_kernel (opt)");
}

}
