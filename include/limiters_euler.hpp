#pragma once

#include "types_euler.hpp"
#include "hd_math.hpp"

namespace limiter {

HD inline double minbee(double r) noexcept {
    if (r <= 0.0) {
        return 0.0;
    } else if (r > 1.0) {
        return hd::min(1.0, 2.0 / (1.0 + r));
    } else {
        return r;
    }
}

HD inline double forcezero(double r) noexcept {
    (void)r;
    return 0.0;
}

HD inline double superbee(double r) noexcept {
    if (r <= 0.0) {
        return 0.0;
    } else if (r <= 0.5) {
        return 2.0 * r;
    } else if (r <= 1.0) {
        return 1.0;
    } else {
        return hd::min(hd::min(r, 2.0 / (1.0 + r)), 2.0);
    }
}

HD inline double vanleer(double r) noexcept {
    if (r <= 0.0) {
        return 0.0;
    } else {
        return hd::min(2.0 * r / (1.0 + r), 2.0 / (1.0 + r));
    }
}

HD inline double vanalbada(double r) noexcept {
    if (r <= 0.0) {
        return 0.0;
    } else {
        return hd::min(r * (1.0 + r) / (1.0 + r * r), 2.0 / (1.0 + r));
    }
}

HD inline double ratio(double dL, double dR) noexcept {
    const double eps = 1.0e-12;

    if (hd::abs(dR) < eps) {
        return 0.0;
    }
    return dL / dR;
}

HD inline double slope_minbee(double uL, double uC, double uR) noexcept {
    const double dL = uC - uL;
    const double dR = uR - uC;
    return minbee(ratio(dL, dR)) * dR;
}

HD inline double slope_forcezero(double uL, double uC, double uR) noexcept {
    const double dL = uC - uL;
    const double dR = uR - uC;
    return forcezero(ratio(dL, dR)) * dR;
}

HD inline double slope_superbee(double uL, double uC, double uR) noexcept {
    const double dL = uC - uL;
    const double dR = uR - uC;
    return superbee(ratio(dL, dR)) * dR;
}

HD inline double slope_vanleer(double uL, double uC, double uR) noexcept {
    const double dL = uC - uL;
    const double dR = uR - uC;
    const double eps = 1.0e-12;

    if (hd::abs(dR) < eps) {
        return 0.0;
    }

    if (dL * dR <= 0.0) {
        return 0.0;
    }

    const double aL = hd::abs(dL);
    const double aR = hd::abs(dR);
    const double s  = (aL < aR) ? aL : aR;

    return (dL > 0.0) ? s : -s;
}

HD inline double slope_vanalbada(double uL, double uC, double uR) noexcept {
    const double dL = uC - uL;
    const double dR = uR - uC;
    return vanalbada(ratio(dL, dR)) * dR;
}

HD inline Conserved slope_vanleer(const Conserved& UL,
                                  const Conserved& UC,
                                  const Conserved& UR) noexcept {
    return Conserved(
        slope_vanleer(UL.rho,  UC.rho,  UR.rho),
        slope_vanleer(UL.rhou, UC.rhou, UR.rhou),
        slope_vanleer(UL.rhov, UC.rhov, UR.rhov),
        slope_vanleer(UL.E,    UC.E,    UR.E)
    );
}

HD inline Conserved slope_superbee(const Conserved& UL,
                                   const Conserved& UC,
                                   const Conserved& UR) noexcept {
    return Conserved(
        slope_superbee(UL.rho,  UC.rho,  UR.rho),
        slope_superbee(UL.rhou, UC.rhou, UR.rhou),
        slope_superbee(UL.rhov, UC.rhov, UR.rhov),
        slope_superbee(UL.E,    UC.E,    UR.E)
    );
}

HD inline Conserved slope_vanalbada(const Conserved& UL,
                                    const Conserved& UC,
                                    const Conserved& UR) noexcept {
    return Conserved(
        slope_vanalbada(UL.rho,  UC.rho,  UR.rho),
        slope_vanalbada(UL.rhou, UC.rhou, UR.rhou),
        slope_vanalbada(UL.rhov, UC.rhov, UR.rhov),
        slope_vanalbada(UL.E,    UC.E,    UR.E)
    );
}

HD inline Conserved slope_minbee(const Conserved& UL,
                                 const Conserved& UC,
                                 const Conserved& UR) noexcept {
    return Conserved(
        slope_minbee(UL.rho,  UC.rho,  UR.rho),
        slope_minbee(UL.rhou, UC.rhou, UR.rhou),
        slope_minbee(UL.rhov, UC.rhov, UR.rhov),
        slope_minbee(UL.E,    UC.E,    UR.E)
    );
}

}
