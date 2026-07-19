#pragma once

#include <cmath>
#include "types_mhd.hpp"
#include "constants_mhd.hpp"
#include "hd_math.hpp"

namespace mhd {

HD inline MHDPrim consToPrim(const MHDCons& U, const MHDGasConstants& gas) noexcept {
    const double inv_rho = 1.0 / U.rho;
    const double u = U.mx * inv_rho;
    const double v = U.my * inv_rho;
    const double w = U.mz * inv_rho;
    const double kin = 0.5 * U.rho * (u*u + v*v + w*w);
    const double mag = 0.5 * (U.bx*U.bx + U.by*U.by + U.bz*U.bz);
    const double p   = gas.gm1 * (U.E - kin - mag);
    return MHDPrim(U.rho, u, v, w, p, U.bx, U.by, U.bz, U.psi);
}

HD inline MHDCons primToCons(const MHDPrim& W, const MHDGasConstants& gas) noexcept {
    const double kin = 0.5 * W.rho * (W.u*W.u + W.v*W.v + W.w*W.w);
    const double mag = 0.5 * (W.bx*W.bx + W.by*W.by + W.bz*W.bz);
    const double E = W.p * gas.inv_gm1 + kin + mag;
    return MHDCons(W.rho, W.rho*W.u, W.rho*W.v, W.rho*W.w,
                   E, W.bx, W.by, W.bz, W.psi);
}

HD inline double fastSpeed(const MHDPrim& W, const MHDGasConstants& gas) noexcept {
    const double b2 = W.bx*W.bx + W.by*W.by + W.bz*W.bz;
    const double gp = gas.gamma * W.p;
    const double s  = gp + b2;
    const double disc = s*s - 4.0*gp*W.bx*W.bx;
    const double d = (disc > 0.0) ? hd::sqrt(disc) : 0.0;
    const double cf2 = 0.5 * (s + d) / W.rho;
    return hd::sqrt(cf2 > 0.0 ? cf2 : 0.0);
}

// CFL / GLM max signal speed: the larger of the x- and y-direction
// (flow speed + fast-magnetosonic speed). This is the single canonical
// definition; the GPU smax reduction (timestep_gpu_mhd), the opt-path update
// fold (update_gpu_mhd), and the fused-kernel fold (advance_gpu_mhd) all call
// it, so those three paths cannot drift -- that is what keeps the GPU advance
// modes byte-identical. (The CPU row-fused timestep keeps a hand-written
// SoA copy of this same formula to read component arrays directly.)
HD inline double maxSignalSpeed(const MHDCons& U, const MHDGasConstants& gas) noexcept {
    const MHDPrim W = consToPrim(U, gas);
    const double b2 = W.bx*W.bx + W.by*W.by + W.bz*W.bz;
    const double gp = gas.gamma * W.p;
    const double s  = gp + b2;
    const double s2 = s * s;
    const double inv_rho = 1.0 / W.rho;
    const double dx_ = s2 - 4.0*gp*W.bx*W.bx;
    const double dy_ = s2 - 4.0*gp*W.by*W.by;
    const double dxs = (dx_ > 0.0) ? hd::sqrt(dx_) : 0.0;
    const double dys = (dy_ > 0.0) ? hd::sqrt(dy_) : 0.0;
    const double cfx2 = 0.5 * (s + dxs) * inv_rho;
    const double cfy2 = 0.5 * (s + dys) * inv_rho;
    const double cfx = hd::sqrt(cfx2 > 0.0 ? cfx2 : 0.0);
    const double cfy = hd::sqrt(cfy2 > 0.0 ? cfy2 : 0.0);
    return hd::max(hd::abs(W.u) + cfx, hd::abs(W.v) + cfy);
}

// Physical flux in x. Mirrors euler::flux_x: the primary form takes both the
// conserved state U (for the exact total energy U.E) and its primitives W (for
// velocities / pressure / B), so no energy round-trip through pressure is ever
// done; the convenience form derives W from U via consToPrim. The MHD-only GLM
// wave speed ch sets the psi<->bx coupling fluxes; gamma enters only through the
// convenience overload's cons->prim conversion.
HD inline MHDCons flux_x(const MHDCons& U, const MHDPrim& W, double ch) noexcept {
    const double pT  = W.p + 0.5 * (W.bx*W.bx + W.by*W.by + W.bz*W.bz);
    const double vdotB = W.u*W.bx + W.v*W.by + W.w*W.bz;
    return MHDCons(
        W.rho*W.u,
        W.rho*W.u*W.u + pT - W.bx*W.bx,
        W.rho*W.v*W.u - W.bx*W.by,
        W.rho*W.w*W.u - W.bx*W.bz,
        (U.E + pT)*W.u - W.bx*vdotB,
        W.psi,
        W.by*W.u - W.bx*W.v,
        W.bz*W.u - W.bx*W.w,
        ch*ch * W.bx
    );
}

HD inline MHDCons flux_y(const MHDCons& U, const MHDPrim& W, double ch) noexcept {
    const double pT  = W.p + 0.5 * (W.bx*W.bx + W.by*W.by + W.bz*W.bz);
    const double vdotB = W.u*W.bx + W.v*W.by + W.w*W.bz;
    return MHDCons(
        W.rho*W.v,
        W.rho*W.u*W.v - W.bx*W.by,
        W.rho*W.v*W.v + pT - W.by*W.by,
        W.rho*W.w*W.v - W.by*W.bz,
        (U.E + pT)*W.v - W.by*vdotB,
        W.bx*W.v - W.by*W.u,
        W.psi,
        W.bz*W.v - W.by*W.w,
        ch*ch * W.by
    );
}

HD inline MHDCons flux_x(const MHDCons& U, const MHDGasConstants& gas, double ch) noexcept {
    return flux_x(U, consToPrim(U, gas), ch);
}

HD inline MHDCons flux_y(const MHDCons& U, const MHDGasConstants& gas, double ch) noexcept {
    return flux_y(U, consToPrim(U, gas), ch);
}

HD inline MHDCons swapXY(const MHDCons& U) noexcept {
    return MHDCons(U.rho, U.my, U.mx, U.mz, U.E, U.by, U.bx, U.bz, U.psi);
}

HD inline void glmInterface(MHDCons& UL, MHDCons& UR, double ch,
                            double& bx_star, double& psi_star) noexcept {
    const double bxL = UL.bx, bxR = UR.bx;
    const double psL = UL.psi, psR = UR.psi;
    bx_star  = 0.5 * (bxL + bxR) - (psR - psL) / (2.0 * ch);
    psi_star = 0.5 * (psL + psR) - 0.5 * ch * (bxR - bxL);
    UL.bx = bx_star;  UL.psi = psi_star;
    UR.bx = bx_star;  UR.psi = psi_star;
}

}
