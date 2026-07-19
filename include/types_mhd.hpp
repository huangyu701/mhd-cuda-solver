#pragma once

#include "types.hpp"

// Number of MHD conserved variables (rho, mx, my, mz, E, bx, by, bz, psi).
constexpr int NVARS = 9;

// Riemann-solver selector. Single definition shared by config, CLI, the CPU
// row-fused path, and the GPU kernels -- mirrors Euler's SolverType living in
// types_euler.hpp (no per-module duplicate, no enum-to-enum mapping).
enum class MHDSolverType { HLL, HLLD };

struct MHDCons {
    double rho = 0.0;
    double mx  = 0.0;
    double my  = 0.0;
    double mz  = 0.0;
    double E   = 0.0;
    double bx  = 0.0;
    double by  = 0.0;
    double bz  = 0.0;
    double psi = 0.0;

    HD MHDCons() noexcept {}
    HD MHDCons(double r, double mxx, double myy, double mzz,
               double EE, double bxx, double byy,
               double bzz, double ps) noexcept
        : rho(r), mx(mxx), my(myy), mz(mzz),
          E(EE), bx(bxx), by(byy), bz(bzz), psi(ps) {}
};

struct MHDPrim {
    double rho = 0.0;
    double u   = 0.0;
    double v   = 0.0;
    double w   = 0.0;
    double p   = 0.0;
    double bx  = 0.0;
    double by  = 0.0;
    double bz  = 0.0;
    double psi = 0.0;

    HD MHDPrim() noexcept {}
    HD MHDPrim(double r, double uu, double vv, double ww,
               double pp, double bxx, double byy,
               double bzz, double ps) noexcept
        : rho(r), u(uu), v(vv), w(ww),
          p(pp), bx(bxx), by(byy), bz(bzz), psi(ps) {}
};

HD inline MHDCons operator+(const MHDCons& a, const MHDCons& b) noexcept {
    return MHDCons(a.rho+b.rho, a.mx+b.mx, a.my+b.my, a.mz+b.mz,
                   a.E+b.E, a.bx+b.bx, a.by+b.by, a.bz+b.bz, a.psi+b.psi);
}
HD inline MHDCons operator-(const MHDCons& a, const MHDCons& b) noexcept {
    return MHDCons(a.rho-b.rho, a.mx-b.mx, a.my-b.my, a.mz-b.mz,
                   a.E-b.E, a.bx-b.bx, a.by-b.by, a.bz-b.bz, a.psi-b.psi);
}
HD inline MHDCons operator*(double s, const MHDCons& a) noexcept {
    return MHDCons(s*a.rho, s*a.mx, s*a.my, s*a.mz,
                   s*a.E, s*a.bx, s*a.by, s*a.bz, s*a.psi);
}
HD inline MHDCons operator*(const MHDCons& a, double s) noexcept { return s*a; }
