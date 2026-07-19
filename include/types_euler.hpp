#pragma once

#include "types.hpp"

enum class SolverType {
    HLL,
    HLLC,
    Exact
};

enum class CaseType {
    ShockBubble,
    Riemann2D
};

struct Conserved {
    double rho  = 0.0;
    double rhou = 0.0;
    double rhov = 0.0;
    double E    = 0.0;

    HD Conserved() noexcept {}

    HD Conserved(double rho_, double rhou_, double rhov_, double E_) noexcept
        : rho(rho_), rhou(rhou_), rhov(rhov_), E(E_) {}
};

struct Primitive {
    double rho = 0.0;
    double u   = 0.0;
    double v   = 0.0;
    double p   = 0.0;

    HD Primitive() noexcept {}

    HD Primitive(double rho_, double u_, double v_, double p_) noexcept
        : rho(rho_), u(u_), v(v_), p(p_) {}
};

HD inline Conserved operator+(const Conserved& a, const Conserved& b) noexcept {
    return Conserved(a.rho + b.rho,
                     a.rhou + b.rhou,
                     a.rhov + b.rhov,
                     a.E + b.E);
}

HD inline Conserved operator-(const Conserved& a, const Conserved& b) noexcept {
    return Conserved(a.rho - b.rho,
                     a.rhou - b.rhou,
                     a.rhov - b.rhov,
                     a.E - b.E);
}

HD inline Conserved operator*(double s, const Conserved& a) noexcept {
    return Conserved(s * a.rho,
                     s * a.rhou,
                     s * a.rhov,
                     s * a.E);
}

HD inline Conserved operator*(const Conserved& a, double s) noexcept {
    return s * a;
}
