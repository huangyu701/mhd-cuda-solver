#pragma once

#include "mhd.hpp"

namespace mhd {

HD inline void waveSpeeds(const MHDPrim& WL, const MHDPrim& WR,
                          const MHDGasConstants& gas, [[maybe_unused]] double ch,
                          double& SL, double& SR) noexcept {
    const double cfL = fastSpeed(WL, gas);
    const double cfR = fastSpeed(WR, gas);
    // Miyoshi & Kusano (2005) Eq.(67): SL=min(uL,uR)-max(cfL,cfR), SR=max(...)+max(...).
    // ch (GLM wave) is NOT folded in here: the psi<->Bx subsystem is solved
    // separately by glmInterface (Dedner 2002 / Mignone 2010 sec.3.1 decoupling),
    // so the 7-wave MHD bounds use only the fast-magnetosonic speed.
    const double cmax = hd::max(cfL, cfR);
    SL = hd::min(WL.u, WR.u) - cmax;
    SR = hd::max(WL.u, WR.u) + cmax;
}

HD inline MHDCons hll_flux_x(const MHDCons& UL_in, const MHDCons& UR_in,
                             const MHDGasConstants& gas, double ch) noexcept {
    MHDCons UL = UL_in, UR = UR_in;
    double bx_s, psi_s;
    glmInterface(UL, UR, ch, bx_s, psi_s);

    const MHDPrim WL = consToPrim(UL, gas);
    const MHDPrim WR = consToPrim(UR, gas);
    double SL, SR;
    waveSpeeds(WL, WR, gas, ch, SL, SR);
    const MHDCons FL = flux_x(UL, WL, ch);
    const MHDCons FR = flux_x(UR, WR, ch);
    MHDCons F;
    if (SL >= 0.0) F = FL;
    else if (SR <= 0.0) F = FR;
    else {
        const double inv = 1.0 / (SR - SL);
        F = inv * (SR*FL - SL*FR + (SR*SL) * (UR - UL));
    }
    F.bx  = psi_s;
    F.psi = ch * ch * bx_s;
    return F;
}

HD inline MHDCons hlld_flux_x(const MHDCons& UL_in, const MHDCons& UR_in,
                              const MHDGasConstants& gas, double ch) noexcept {
    MHDCons UL = UL_in, UR = UR_in;
    double bx_s, psi_s;
    glmInterface(UL, UR, ch, bx_s, psi_s);
    const double Bx = bx_s;

    const MHDPrim WL = consToPrim(UL, gas);
    const MHDPrim WR = consToPrim(UR, gas);

    double SL, SR;
    waveSpeeds(WL, WR, gas, ch, SL, SR);

    const MHDCons FL = flux_x(UL, WL, ch);
    const MHDCons FR = flux_x(UR, WR, ch);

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
        // Only one interval of the double-star fan can contain this face, so
        // the outer star intervals are tested first and the common inner-state
        // algebra is evaluated only for the side those tests select; the
        // unselected side's double-star state is never computed. Every
        // selected expression and its per-expression operation order is
        // unchanged; relative to evaluating both sides up front, the branch
        // priority can differ only at an exact-zero boundary where two
        // adjacent inclusive interval tests hold simultaneously (checked
        // byte-for-byte by the contraction-disabled verification gate).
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

}
