#pragma once

#include "types_euler.hpp"
#include "constants_euler.hpp"
#include "euler.hpp"
#include "hd_math.hpp"

namespace riemann {

namespace detail {

HD inline Conserved zeroConserved() noexcept {
    return Conserved(0.0, 0.0, 0.0, 0.0);
}

}

namespace detail {

template <int Dir>
HD inline Conserved hllFluxImpl(const Primitive& WL, const Conserved& UL,
                                 const Primitive& WR, const Conserved& UR,
                                 const GasConstants& gas) noexcept {
    const double aL  = euler::soundSpeed(WL, gas);
    const double aR  = euler::soundSpeed(WR, gas);
    const double vnL = (Dir == 0) ? WL.u : WL.v;
    const double vnR = (Dir == 0) ? WR.u : WR.v;

    const double rhoBar   = 0.5 * (WL.rho + WR.rho);
    const double aBar     = 0.5 * (aL + aR);
    const double gp1_o_2g = gas.gp1_over_2g;
    const double p_pvrs   = hd::max(
        0.0,
        0.5 * (WL.p + WR.p) - 0.5 * (vnR - vnL) * rhoBar * aBar
    );

    const double qL = (p_pvrs <= WL.p)
        ? 1.0
        : hd::sqrt(1.0 + gp1_o_2g * (p_pvrs / WL.p - 1.0));
    const double SL = vnL - aL * qL;

    if (SL >= 0.0) {
        return (Dir == 0) ? euler::flux_x(UL, WL) : euler::flux_y(UL, WL);
    }

    const double qR = (p_pvrs <= WR.p)
        ? 1.0
        : hd::sqrt(1.0 + gp1_o_2g * (p_pvrs / WR.p - 1.0));
    const double SR = vnR + aR * qR;

    if (SR <= 0.0) {
        return (Dir == 0) ? euler::flux_x(UR, WR) : euler::flux_y(UR, WR);
    }

    const Conserved FL = (Dir == 0) ? euler::flux_x(UL, WL) : euler::flux_y(UL, WL);
    const Conserved FR = (Dir == 0) ? euler::flux_x(UR, WR) : euler::flux_y(UR, WR);
    const double inv_dS = 1.0 / (SR - SL);
    return (SR * FL - SL * FR + (SL * SR) * (UR - UL)) * inv_dS;
}

template <int Dir>
HD inline Conserved hllcFluxImpl(const Primitive& WL, const Conserved& UL,
                                  const Primitive& WR, const Conserved& UR,
                                  const GasConstants& gas) noexcept {
    const double aL  = euler::soundSpeed(WL, gas);
    const double aR  = euler::soundSpeed(WR, gas);
    const double vnL = (Dir == 0) ? WL.u : WL.v;
    const double vnR = (Dir == 0) ? WR.u : WR.v;
    const double vtL = (Dir == 0) ? WL.v : WL.u;
    const double vtR = (Dir == 0) ? WR.v : WR.u;

    const double rhoBar   = 0.5 * (WL.rho + WR.rho);
    const double aBar     = 0.5 * (aL + aR);
    const double gp1_o_2g = gas.gp1_over_2g;

    const double p_pvrs = hd::max(
        0.0,
        0.5 * (WL.p + WR.p) - 0.5 * (vnR - vnL) * rhoBar * aBar
    );

    const double qL = (p_pvrs <= WL.p)
        ? 1.0
        : hd::sqrt(1.0 + gp1_o_2g * (p_pvrs / WL.p - 1.0));
    const double SL = vnL - aL * qL;

    if (SL >= 0.0) {
        return (Dir == 0) ? euler::flux_x(UL, WL) : euler::flux_y(UL, WL);
    }

    const double qR = (p_pvrs <= WR.p)
        ? 1.0
        : hd::sqrt(1.0 + gp1_o_2g * (p_pvrs / WR.p - 1.0));
    const double SR = vnR + aR * qR;

    if (SR <= 0.0) {
        return (Dir == 0) ? euler::flux_x(UR, WR) : euler::flux_y(UR, WR);
    }

    const double dL    = WL.rho * (SL - vnL);
    const double dR    = WR.rho * (SR - vnR);
    const double SStar = (WR.p - WL.p + vnL * dL - vnR * dR) / (dL - dR);

    if (SStar >= 0.0) {
        const double fac_L = 1.0 / (SL - SStar);
        const double rhoSL = dL * fac_L;
        const double EsL   = fac_L * ((SL - vnL) * UL.E
                                     + (SStar - vnL) * (WL.p + dL * SStar));
        const Conserved FL = (Dir == 0) ? euler::flux_x(UL, WL) : euler::flux_y(UL, WL);

        const double rhoNL = rhoSL * SStar;
        const double rhoTL = rhoSL * vtL;
        return Conserved(
            FL.rho  + SL * (rhoSL                      - UL.rho),
            FL.rhou + SL * ((Dir == 0 ? rhoNL : rhoTL) - UL.rhou),
            FL.rhov + SL * ((Dir == 0 ? rhoTL : rhoNL) - UL.rhov),
            FL.E    + SL * (EsL                        - UL.E)
        );
    } else {
        const double fac_R = 1.0 / (SR - SStar);
        const double rhoSR = dR * fac_R;
        const double EsR   = fac_R * ((SR - vnR) * UR.E
                                     + (SStar - vnR) * (WR.p + dR * SStar));
        const Conserved FR = (Dir == 0) ? euler::flux_x(UR, WR) : euler::flux_y(UR, WR);

        const double rhoNR = rhoSR * SStar;
        const double rhoTR = rhoSR * vtR;
        return Conserved(
            FR.rho  + SR * (rhoSR                       - UR.rho),
            FR.rhou + SR * ((Dir == 0 ? rhoNR : rhoTR) - UR.rhou),
            FR.rhov + SR * ((Dir == 0 ? rhoTR : rhoNR) - UR.rhov),
            FR.E    + SR * (EsR                         - UR.E)
        );
    }
}

}

HD inline Conserved hllFluxX(const Primitive& WL, const Conserved& UL,
                              const Primitive& WR, const Conserved& UR,
                              const GasConstants& gas) noexcept {
    return detail::hllFluxImpl<0>(WL, UL, WR, UR, gas);
}

HD inline Conserved hllFluxY(const Primitive& WL, const Conserved& UL,
                              const Primitive& WR, const Conserved& UR,
                              const GasConstants& gas) noexcept {
    return detail::hllFluxImpl<1>(WL, UL, WR, UR, gas);
}

HD inline Conserved hllcFluxX(const Primitive& WL, const Conserved& UL,
                               const Primitive& WR, const Conserved& UR,
                               const GasConstants& gas) noexcept {
    return detail::hllcFluxImpl<0>(WL, UL, WR, UR, gas);
}

HD inline Conserved hllcFluxY(const Primitive& WL, const Conserved& UL,
                               const Primitive& WR, const Conserved& UR,
                               const GasConstants& gas) noexcept {
    return detail::hllcFluxImpl<1>(WL, UL, WR, UR, gas);
}

namespace exact_detail {

struct State1D {
    double rho = 0.0;
    double u   = 0.0;
    double vt  = 0.0;
    double p   = 0.0;

    HD State1D() noexcept {}
    HD State1D(double rho_, double u_, double vt_, double p_) noexcept
        : rho(rho_), u(u_), vt(vt_), p(p_) {}
};

struct StarPU {
    double pStar = 0.0;
    double uStar = 0.0;
    bool vacuum = false;

    HD StarPU() noexcept {}
    HD StarPU(double p_, double u_, bool vacuum_ = false) noexcept
        : pStar(p_), uStar(u_), vacuum(vacuum_) {}
};

HD inline bool isVacuumState(const State1D& W) noexcept {
    return (W.rho <= 0.0) || (W.p <= 0.0);
}

HD inline double soundSpeed(double rho, double p, const GasConstants& gas) noexcept {
    return hd::sqrt(gas.gamma * p / rho);
}

HD inline void gammaConstants(const GasConstants& gas,
                              double& g1, double& g2, double& g3, double& g4,
                              double& g5, double& g6, double& g7) noexcept {
    g1 = gas.gm1_over_2g;
    g2 = gas.gp1_over_2g;
    g3 = 2.0 * gas.gamma / gas.gm1;
    g4 = 2.0 / gas.gm1;
    g5 = 2.0 / gas.gp1;
    g6 = gas.gm1 / gas.gp1;
    g7 = 0.5 * gas.gm1;
}

HD inline void prefun(double p,
                      double rhoK, double pK, double cK,
                      const GasConstants& gas,
                      double& f, double& fd) noexcept {
    double g1, g2, g3, g4, g5, g6, g7;
    gammaConstants(gas, g1, g2, g3, g4, g5, g6, g7);

    if (p <= pK) {
        const double prat = p / pK;
        f  = g4 * cK * (hd::pow(prat, g1) - 1.0);
        fd = (1.0 / (rhoK * cK)) * hd::pow(prat, -g2);
    } else {
        const double aK  = g5 / rhoK;
        const double bK  = g6 * pK;
        const double qrt = hd::sqrt(aK / (bK + p));
        f  = (p - pK) * qrt;
        fd = (1.0 - 0.5 * (p - pK) / (bK + p)) * qrt;
    }
}

HD inline double guessPStar(const State1D& WL,
                            const State1D& WR,
                            const GasConstants& gas) noexcept {
    double g1, g2, g3, g4, g5, g6, g7;
    gammaConstants(gas, g1, g2, g3, g4, g5, g6, g7);

    const double cL = soundSpeed(WL.rho, WL.p, gas);
    const double cR = soundSpeed(WR.rho, WR.p, gas);

    const double p_floor = 1.0e-6;
    const double quser = 2.0;

    const double cup = 0.25 * (WL.rho + WR.rho) * (cL + cR);
    double ppv = 0.5 * (WL.p + WR.p) + 0.5 * (WL.u - WR.u) * cup;
    ppv = hd::max(p_floor, ppv);

    const double pmin = hd::min(WL.p, WR.p);
    const double pmax = hd::max(WL.p, WR.p);
    const double qmax = pmax / pmin;

    if ((qmax <= quser) && (pmin <= ppv) && (ppv <= pmax)) {
        return ppv;
    }

    if (ppv < pmin) {
        const double pq  = hd::pow(WL.p / WR.p, g1);
        const double u_m = (pq * WL.u / cL + WR.u / cR + g4 * (pq - 1.0))
                         / (pq / cL + 1.0 / cR);
        const double ptl = 1.0 + g7 * (WL.u - u_m) / cL;
        const double ptr = 1.0 + g7 * (u_m - WR.u) / cR;
        const double pTR = 0.5 * (WL.p * hd::pow(ptl, g3) +
                                  WR.p * hd::pow(ptr, g3));
        return hd::max(p_floor, pTR);
    }

    const double gel = hd::sqrt((g5 / WL.rho) / (g6 * WL.p + ppv));
    const double ger = hd::sqrt((g5 / WR.rho) / (g6 * WR.p + ppv));
    const double pTS = (gel * WL.p + ger * WR.p - (WR.u - WL.u)) / (gel + ger);
    return hd::max(p_floor, pTS);
}

HD inline bool vacuumGenerated(const State1D& WL,
                               const State1D& WR,
                               double cL, double cR,
                               const GasConstants& gas) noexcept {

    const double g4 = 2.0 / gas.gm1;
    return g4 * (cL + cR) <= (WR.u - WL.u);
}

HD inline StarPU solveStarPU(const State1D& WL,
                             const State1D& WR,
                             const GasConstants& gas) noexcept {
    if (isVacuumState(WL) || isVacuumState(WR)) {
        return StarPU(0.0, 0.0, true);
    }

    const double cL = soundSpeed(WL.rho, WL.p, gas);
    const double cR = soundSpeed(WR.rho, WR.p, gas);

    if (vacuumGenerated(WL, WR, cL, cR, gas)) {
        return StarPU(0.0, 0.0, true);
    }

    double pOld = guessPStar(WL, WR, gas);
    const double uDiff = WR.u - WL.u;

    const double p_floor  = 1.0e-6;
    const double newtonTol = 1.0e-6;
    const int maxIter = 20;

    double fL = 0.0, fLd = 0.0;
    double fR = 0.0, fRd = 0.0;
    double p = pOld;

    for (int i = 0; i < maxIter; ++i) {
        prefun(pOld, WL.rho, WL.p, cL, gas, fL, fLd);
        prefun(pOld, WR.rho, WR.p, cR, gas, fR, fRd);

        const double denom = fLd + fRd;
        if (denom <= 0.0) {
            break;
        }

        p = pOld - (fL + fR + uDiff) / denom;
        p = hd::max(p_floor, p);

        const double change = 2.0 * hd::abs((p - pOld) / (p + pOld));
        pOld = p;

        if (change <= newtonTol) {
            break;
        }
    }

    prefun(p, WL.rho, WL.p, cL, gas, fL, fLd);
    prefun(p, WR.rho, WR.p, cR, gas, fR, fRd);

    const double uStar = 0.5 * (WL.u + WR.u) + 0.5 * (fR - fL);

    return StarPU(p, uStar, false);
}

HD inline State1D sampleNonVacuum(const State1D& WL,
                                  const State1D& WR,
                                  double pStar, double uStar,
                                  double s,
                                  const GasConstants& gas) noexcept {
    double g1, g2, g3, g4, g5, g6, g7;
    gammaConstants(gas, g1, g2, g3, g4, g5, g6, g7);

    const double cL = soundSpeed(WL.rho, WL.p, gas);
    const double cR = soundSpeed(WR.rho, WR.p, gas);

    if (s <= uStar) {
        if (pStar <= WL.p) {
            const double shL = WL.u - cL;

            if (s <= shL) {
                return WL;
            }

            const double pRatL  = pStar / WL.p;
            const double cStarL = cL * hd::pow(pRatL, g1);
            const double stL    = uStar - cStarL;

            if (s > stL) {

                return State1D(
                    WL.rho * hd::pow(cStarL / cL, g4),
                    uStar, WL.vt, pStar
                );
            }

            const double u      = g5 * (cL + g7 * WL.u + s);
            const double c      = g5 * (cL + g7 * (WL.u - s));
            const double cRatL  = c / cL;
            const double rhoFac = hd::pow(cRatL, g4);
            return State1D(WL.rho * rhoFac, u, WL.vt,
                           WL.p   * rhoFac * (cRatL * cRatL));
        }

        const double pRatio = pStar / WL.p;
        const double sL = WL.u - cL * hd::sqrt(g2 * pRatio + g1);

        if (s <= sL) {
            return WL;
        }

        const double rho = WL.rho * (pRatio + g6) / (pRatio * g6 + 1.0);
        return State1D(rho, uStar, WL.vt, pStar);
    }

    if (pStar > WR.p) {
        const double pRatio = pStar / WR.p;
        const double sR = WR.u + cR * hd::sqrt(g2 * pRatio + g1);

        if (s >= sR) {
            return WR;
        }

        const double rho = WR.rho * (pRatio + g6) / (pRatio * g6 + 1.0);
        return State1D(rho, uStar, WR.vt, pStar);
    }

    const double shR = WR.u + cR;

    if (s >= shR) {
        return WR;
    }

    const double pRatR  = pStar / WR.p;
    const double cStarR = cR * hd::pow(pRatR, g1);
    const double stR    = uStar + cStarR;

    if (s <= stR) {

        return State1D(
            WR.rho * hd::pow(cStarR / cR, g4),
            uStar, WR.vt, pStar
        );
    }

    const double u      = g5 * (-cR + g7 * WR.u + s);
    const double c      = g5 * ( cR - g7 * (WR.u - s));
    const double cRatR  = c / cR;
    const double rhoFac = hd::pow(cRatR, g4);
    return State1D(WR.rho * rhoFac, u, WR.vt,
                   WR.p   * rhoFac * (cRatR * cRatR));
}

HD inline State1D sampleLeftStateToRightVacuum(const State1D& WL,
                                               double s,
                                               const GasConstants& gas) noexcept {
    double g1, g2, g3, g4, g5, g6, g7;
    gammaConstants(gas, g1, g2, g3, g4, g5, g6, g7);

    const double cL = soundSpeed(WL.rho, WL.p, gas);
    const double shL = WL.u - cL;
    const double sVac = WL.u + g4 * cL;

    if (s <= shL) {
        return WL;
    }

    if (s >= sVac) {
        return State1D(0.0, 0.0, 0.0, 0.0);
    }

    const double u      = g5 * (cL + g7 * WL.u + s);
    const double c      = g5 * (cL + g7 * (WL.u - s));
    const double ratio  = hd::max(0.0, c / cL);
    const double rhoFac = hd::pow(ratio, g4);
    return State1D(WL.rho * rhoFac, u, WL.vt,
                   WL.p   * rhoFac * (ratio * ratio));
}

HD inline State1D sampleLeftVacuumToRightState(const State1D& WR,
                                               double s,
                                               const GasConstants& gas) noexcept {
    double g1, g2, g3, g4, g5, g6, g7;
    gammaConstants(gas, g1, g2, g3, g4, g5, g6, g7);

    const double cR = soundSpeed(WR.rho, WR.p, gas);
    const double sVac = WR.u - g4 * cR;
    const double shR = WR.u + cR;

    if (s <= sVac) {
        return State1D(0.0, 0.0, 0.0, 0.0);
    }

    if (s >= shR) {
        return WR;
    }

    const double u      = g5 * (-cR + g7 * WR.u + s);
    const double c      = g5 * ( cR - g7 * (WR.u - s));
    const double ratio  = hd::max(0.0, c / cR);
    const double rhoFac = hd::pow(ratio, g4);
    return State1D(WR.rho * rhoFac, u, WR.vt,
                   WR.p   * rhoFac * (ratio * ratio));
}

HD inline State1D sampleGeneratedVacuum(const State1D& WL,
                                        const State1D& WR,
                                        double s,
                                        const GasConstants& gas) noexcept {
    double g1, g2, g3, g4, g5, g6, g7;
    gammaConstants(gas, g1, g2, g3, g4, g5, g6, g7);

    const double cL = soundSpeed(WL.rho, WL.p, gas);
    const double cR = soundSpeed(WR.rho, WR.p, gas);

    const double shL   = WL.u - cL;
    const double sVacL = WL.u + g4 * cL;
    const double sVacR = WR.u - g4 * cR;
    const double shR   = WR.u + cR;

    if (s <= shL) {
        return WL;
    }

    if (s < sVacL) {
        const double u      = g5 * (cL + g7 * WL.u + s);
        const double c      = g5 * (cL + g7 * (WL.u - s));
        const double ratio  = hd::max(0.0, c / cL);
        const double rhoFac = hd::pow(ratio, g4);
        return State1D(WL.rho * rhoFac, u, WL.vt,
                       WL.p   * rhoFac * (ratio * ratio));
    }

    if (s <= sVacR) {
        return State1D(0.0, 0.0, 0.0, 0.0);
    }

    if (s < shR) {
        const double u      = g5 * (-cR + g7 * WR.u + s);
        const double c      = g5 * ( cR - g7 * (WR.u - s));
        const double ratio  = hd::max(0.0, c / cR);
        const double rhoFac = hd::pow(ratio, g4);
        return State1D(WR.rho * rhoFac, u, WR.vt,
                       WR.p   * rhoFac * (ratio * ratio));
    }

    return WR;
}

HD inline State1D sample(const State1D& WL,
                         const State1D& WR,
                         const StarPU& star,
                         double s,
                         const GasConstants& gas) noexcept {
    const bool leftVac  = isVacuumState(WL);
    const bool rightVac = isVacuumState(WR);

    if (leftVac && rightVac) {
        return State1D(0.0, 0.0, 0.0, 0.0);
    }

    if (leftVac) {
        return sampleLeftVacuumToRightState(WR, s, gas);
    }

    if (rightVac) {
        return sampleLeftStateToRightVacuum(WL, s, gas);
    }

    if (star.vacuum || star.pStar <= 0.0) {
        return sampleGeneratedVacuum(WL, WR, s, gas);
    }

    return sampleNonVacuum(WL, WR, star.pStar, star.uStar, s, gas);
}

}

HD inline Conserved exactFluxX(const Primitive& WL, const Conserved& UL,
                               const Primitive& WR, const Conserved& UR,
                               const GasConstants& gas) noexcept {
    (void)UL;
    (void)UR;

    const exact_detail::State1D left (WL.rho, WL.u, WL.v, WL.p);
    const exact_detail::State1D right(WR.rho, WR.u, WR.v, WR.p);

    const exact_detail::StarPU star =
        exact_detail::solveStarPU(left, right, gas);

    const exact_detail::State1D face =
        exact_detail::sample(left, right, star, 0.0, gas);

    if (face.rho <= 0.0 || face.p <= 0.0) {
        return detail::zeroConserved();
    }

    const double rhou = face.rho * face.u;
    const double E    = face.p * gas.inv_gm1
                      + 0.5 * face.rho * (face.u * face.u + face.vt * face.vt);
    return Conserved(rhou,
                     rhou * face.u + face.p,
                     face.rho * face.vt * face.u,
                     (E + face.p) * face.u);
}

HD inline Conserved exactFluxY(const Primitive& WL, const Conserved& UL,
                               const Primitive& WR, const Conserved& UR,
                               const GasConstants& gas) noexcept {
    (void)UL;
    (void)UR;

    const exact_detail::State1D left (WL.rho, WL.v, WL.u, WL.p);
    const exact_detail::State1D right(WR.rho, WR.v, WR.u, WR.p);

    const exact_detail::StarPU star =
        exact_detail::solveStarPU(left, right, gas);

    const exact_detail::State1D face =
        exact_detail::sample(left, right, star, 0.0, gas);

    if (face.rho <= 0.0 || face.p <= 0.0) {
        return detail::zeroConserved();
    }

    const double rhov = face.rho * face.u;
    const double E    = face.p * gas.inv_gm1
                      + 0.5 * face.rho * (face.u * face.u + face.vt * face.vt);
    return Conserved(rhov,
                     face.rho * face.vt * face.u,
                     rhov * face.u + face.p,
                     (E + face.p) * face.u);
}

}
