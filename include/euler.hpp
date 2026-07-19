#pragma once

#include "types_euler.hpp"
#include "constants_euler.hpp"
#include "hd_math.hpp"

namespace euler {

HD inline Primitive consToPrim(const Conserved& U, const GasConstants& gas) noexcept {
    const double inv_rho = 1.0 / U.rho;
    const double u = U.rhou * inv_rho;
    const double v = U.rhov * inv_rho;
    const double kinetic = 0.5 * U.rho * (u * u + v * v);
    const double p = gas.gm1 * (U.E - kinetic);

    return Primitive(U.rho, u, v, p);
}

// Per-cell max signal speed |v| + c, ONE shared definition for both GPU
// advance modes (the Euler analog of mhd::maxSignalSpeed). The two GPU modes
// previously used mathematically-equal but FP-different expressions
// (compute_amax_kernel vs the fused kernels' local helper), which made
// fused-vs-separate dt differ by 1 ulp from the first step and drift ~1e-9
// over a run. Expression order follows the CPU sweeps verbatim
// (timestep_cpu_euler.cpp / row_fused_euler_opt.hpp), so all backends now
// share one formula; guarded by scripts/verify_euler_gpu_bitexact.sh.
HD inline double maxSignalSpeed(const Conserved& U, const GasConstants& gas) noexcept {
    const double inv_rho = 1.0 / U.rho;
    const double u = U.rhou * inv_rho;
    const double v = U.rhov * inv_rho;
    const double kinetic = 0.5 * U.rho * (u * u + v * v);
    const double p = gas.gm1 * (U.E - kinetic);
    return hd::sqrt(u * u + v * v) + hd::sqrt(gas.gamma * p / U.rho);
}

HD inline Conserved primToCons(const Primitive& W, const GasConstants& gas) noexcept {
    const double rhou = W.rho * W.u;
    const double rhov = W.rho * W.v;
    const double E = W.p * gas.inv_gm1
                   + 0.5 * W.rho * (W.u * W.u + W.v * W.v);

    return Conserved(W.rho, rhou, rhov, E);
}

HD inline double soundSpeed(const Primitive& W, const GasConstants& gas) noexcept {
    return hd::sqrt(gas.gamma * W.p / W.rho);
}

HD inline Conserved flux_x(const Conserved& U, const Primitive& W) noexcept {
    return Conserved(
        U.rhou,
        U.rhou * W.u + W.p,
        U.rhov * W.u,
        (U.E + W.p) * W.u
    );
}

HD inline Conserved flux_y(const Conserved& U, const Primitive& W) noexcept {
    return Conserved(
        U.rhov,
        U.rhou * W.v,
        U.rhov * W.v + W.p,
        (U.E + W.p) * W.v
    );
}

HD inline Conserved flux_x(const Conserved& U, const GasConstants& gas) noexcept {
    const double inv_rho = 1.0 / U.rho;
    const double u = U.rhou * inv_rho;
    const double v = U.rhov * inv_rho;
    const double kinetic = 0.5 * U.rho * (u * u + v * v);
    const double p = gas.gm1 * (U.E - kinetic);

    return Conserved(
        U.rhou,
        U.rhou * u + p,
        U.rhov * u,
        (U.E + p) * u
    );
}

HD inline Conserved flux_y(const Conserved& U, const GasConstants& gas) noexcept {
    const double inv_rho = 1.0 / U.rho;
    const double u = U.rhou * inv_rho;
    const double v = U.rhov * inv_rho;
    const double kinetic = 0.5 * U.rho * (u * u + v * v);
    const double p = gas.gm1 * (U.E - kinetic);

    return Conserved(
        U.rhov,
        U.rhou * v,
        U.rhov * v + p,
        (U.E + p) * v
    );
}

}
