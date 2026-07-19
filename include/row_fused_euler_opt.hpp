#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "host_grid_euler.hpp"
#include "constants_euler.hpp"
#include "riemann_euler.hpp"
#include "types_euler.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace row_fused {

template <SolverType solver>
inline Conserved riemann_flux_x(const Primitive& WL, const Conserved& UL,
                                const Primitive& WR, const Conserved& UR,
                                const GasConstants& gas) noexcept {
    if constexpr (solver == SolverType::HLL)  return riemann::hllFluxX(WL, UL, WR, UR, gas);
    if constexpr (solver == SolverType::HLLC) return riemann::hllcFluxX(WL, UL, WR, UR, gas);
    return riemann::exactFluxX(WL, UL, WR, UR, gas);
}

template <SolverType solver>
inline Conserved riemann_flux_y(const Primitive& WL, const Conserved& UL,
                                const Primitive& WR, const Conserved& UR,
                                const GasConstants& gas) noexcept {
    if constexpr (solver == SolverType::HLL)  return riemann::hllFluxY(WL, UL, WR, UR, gas);
    if constexpr (solver == SolverType::HLLC) return riemann::hllcFluxY(WL, UL, WR, UR, gas);
    return riemann::exactFluxY(WL, UL, WR, UR, gas);
}

[[gnu::always_inline]] inline double slope_vanleer_bf(double uL, double uC, double uR) noexcept {
    const double dL = uC - uL;
    const double dR = uR - uC;
    const double aL = dL < 0.0 ? -dL : dL;
    const double aR = dR < 0.0 ? -dR : dR;
    const double s  = aL < aR ? aL : aR;
    const double signed_s = dL > 0.0 ? s : -s;
    constexpr double eps = 1.0e-12;
    const bool zero_out = (aR < eps) || (dL * dR <= 0.0);
    return zero_out ? 0.0 : signed_s;
}

struct RowSoA {
    std::vector<double> UxL_rho, UxL_rhou, UxL_rhov, UxL_E;
    std::vector<double> UxR_rho, UxR_rhou, UxR_rhov, UxR_E;
    std::vector<double> UyD_rho, UyD_rhou, UyD_rhov, UyD_E;
    std::vector<double> UyU_rho, UyU_rhou, UyU_rhov, UyU_E;
    std::vector<double> WxL_rho, WxL_u, WxL_v, WxL_p;
    std::vector<double> WxR_rho, WxR_u, WxR_v, WxR_p;
    std::vector<double> WyD_rho, WyD_u, WyD_v, WyD_p;
    std::vector<double> WyU_rho, WyU_u, WyU_v, WyU_p;

    void resize(int n) {
        const std::size_t sz = static_cast<std::size_t>(n);
        UxL_rho.assign(sz,0.0); UxL_rhou.assign(sz,0.0); UxL_rhov.assign(sz,0.0); UxL_E.assign(sz,0.0);
        UxR_rho.assign(sz,0.0); UxR_rhou.assign(sz,0.0); UxR_rhov.assign(sz,0.0); UxR_E.assign(sz,0.0);
        UyD_rho.assign(sz,0.0); UyD_rhou.assign(sz,0.0); UyD_rhov.assign(sz,0.0); UyD_E.assign(sz,0.0);
        UyU_rho.assign(sz,0.0); UyU_rhou.assign(sz,0.0); UyU_rhov.assign(sz,0.0); UyU_E.assign(sz,0.0);
        WxL_rho.assign(sz,0.0); WxL_u.assign(sz,0.0); WxL_v.assign(sz,0.0); WxL_p.assign(sz,0.0);
        WxR_rho.assign(sz,0.0); WxR_u.assign(sz,0.0); WxR_v.assign(sz,0.0); WxR_p.assign(sz,0.0);
        WyD_rho.assign(sz,0.0); WyD_u.assign(sz,0.0); WyD_v.assign(sz,0.0); WyD_p.assign(sz,0.0);
        WyU_rho.assign(sz,0.0); WyU_u.assign(sz,0.0); WyU_v.assign(sz,0.0); WyU_p.assign(sz,0.0);
    }
};

inline void swap_rows(RowSoA& a, RowSoA& b) noexcept {
    a.UxL_rho.swap(b.UxL_rho); a.UxL_rhou.swap(b.UxL_rhou); a.UxL_rhov.swap(b.UxL_rhov); a.UxL_E.swap(b.UxL_E);
    a.UxR_rho.swap(b.UxR_rho); a.UxR_rhou.swap(b.UxR_rhou); a.UxR_rhov.swap(b.UxR_rhov); a.UxR_E.swap(b.UxR_E);
    a.UyD_rho.swap(b.UyD_rho); a.UyD_rhou.swap(b.UyD_rhou); a.UyD_rhov.swap(b.UyD_rhov); a.UyD_E.swap(b.UyD_E);
    a.UyU_rho.swap(b.UyU_rho); a.UyU_rhou.swap(b.UyU_rhou); a.UyU_rhov.swap(b.UyU_rhov); a.UyU_E.swap(b.UyU_E);
    a.WxL_rho.swap(b.WxL_rho); a.WxL_u.swap(b.WxL_u); a.WxL_v.swap(b.WxL_v); a.WxL_p.swap(b.WxL_p);
    a.WxR_rho.swap(b.WxR_rho); a.WxR_u.swap(b.WxR_u); a.WxR_v.swap(b.WxR_v); a.WxR_p.swap(b.WxR_p);
    a.WyD_rho.swap(b.WyD_rho); a.WyD_u.swap(b.WyD_u); a.WyD_v.swap(b.WyD_v); a.WyD_p.swap(b.WyD_p);
    a.WyU_rho.swap(b.WyU_rho); a.WyU_u.swap(b.WyU_u); a.WyU_v.swap(b.WyU_v); a.WyU_p.swap(b.WyU_p);
}

struct RowScratch {
    std::vector<double> dU_rho, dU_rhou, dU_rhov, dU_E;
    void resize(int n) {
        const std::size_t sz = static_cast<std::size_t>(n);
        dU_rho.assign(sz,0.0); dU_rhou.assign(sz,0.0); dU_rhov.assign(sz,0.0); dU_E.assign(sz,0.0);
    }
};

inline void pass1_slopes_and_halves(const HostGrid2D& grid, int j, RowSoA& row) {
    const int ib = grid.i_begin();
    const int ie = grid.i_end();
    const int nx_tot = grid.total_nx();

    const double* __restrict__ rho_base  = grid.rho_data().data();
    const double* __restrict__ rhou_base = grid.rhou_data().data();
    const double* __restrict__ rhov_base = grid.rhov_data().data();
    const double* __restrict__ E_base    = grid.E_data().data();

    const std::size_t off_c = static_cast<std::size_t>(j)     * static_cast<std::size_t>(nx_tot);
    const std::size_t off_d = static_cast<std::size_t>(j - 1) * static_cast<std::size_t>(nx_tot);
    const std::size_t off_u = static_cast<std::size_t>(j + 1) * static_cast<std::size_t>(nx_tot);

    const double* __restrict__ rho_c  = rho_base  + off_c;
    const double* __restrict__ rhou_c = rhou_base + off_c;
    const double* __restrict__ rhov_c = rhov_base + off_c;
    const double* __restrict__ E_c    = E_base    + off_c;
    const double* __restrict__ rho_d  = rho_base  + off_d;
    const double* __restrict__ rhou_d = rhou_base + off_d;
    const double* __restrict__ rhov_d = rhov_base + off_d;
    const double* __restrict__ E_d    = E_base    + off_d;
    const double* __restrict__ rho_u  = rho_base  + off_u;
    const double* __restrict__ rhou_u = rhou_base + off_u;
    const double* __restrict__ rhov_u = rhov_base + off_u;
    const double* __restrict__ E_u    = E_base    + off_u;

    double* __restrict__ pUxL_rho  = row.UxL_rho.data();
    double* __restrict__ pUxL_rhou = row.UxL_rhou.data();
    double* __restrict__ pUxL_rhov = row.UxL_rhov.data();
    double* __restrict__ pUxL_E    = row.UxL_E.data();
    double* __restrict__ pUxR_rho  = row.UxR_rho.data();
    double* __restrict__ pUxR_rhou = row.UxR_rhou.data();
    double* __restrict__ pUxR_rhov = row.UxR_rhov.data();
    double* __restrict__ pUxR_E    = row.UxR_E.data();
    double* __restrict__ pUyD_rho  = row.UyD_rho.data();
    double* __restrict__ pUyD_rhou = row.UyD_rhou.data();
    double* __restrict__ pUyD_rhov = row.UyD_rhov.data();
    double* __restrict__ pUyD_E    = row.UyD_E.data();
    double* __restrict__ pUyU_rho  = row.UyU_rho.data();
    double* __restrict__ pUyU_rhou = row.UyU_rhou.data();
    double* __restrict__ pUyU_rhov = row.UyU_rhov.data();
    double* __restrict__ pUyU_E    = row.UyU_E.data();

    const int row_base = ib - 1;
    const int n = ie - (ib - 1) + 1;

    #pragma GCC ivdep
    for (int idx = 0; idx < n; ++idx) {
        const int i = row_base + idx;

        const double rhoC  = rho_c[i];
        const double rhouC = rhou_c[i];
        const double rhovC = rhov_c[i];
        const double EC    = E_c[i];

        const double sx_rho  = slope_vanleer_bf(rho_c[i-1],  rhoC,  rho_c[i+1]);
        const double sx_rhou = slope_vanleer_bf(rhou_c[i-1], rhouC, rhou_c[i+1]);
        const double sx_rhov = slope_vanleer_bf(rhov_c[i-1], rhovC, rhov_c[i+1]);
        const double sx_E    = slope_vanleer_bf(E_c[i-1],    EC,    E_c[i+1]);

        const double sy_rho  = slope_vanleer_bf(rho_d[i],  rhoC,  rho_u[i]);
        const double sy_rhou = slope_vanleer_bf(rhou_d[i], rhouC, rhou_u[i]);
        const double sy_rhov = slope_vanleer_bf(rhov_d[i], rhovC, rhov_u[i]);
        const double sy_E    = slope_vanleer_bf(E_d[i],    EC,    E_u[i]);

        pUxL_rho[idx]  = rhoC  - 0.5 * sx_rho;
        pUxL_rhou[idx] = rhouC - 0.5 * sx_rhou;
        pUxL_rhov[idx] = rhovC - 0.5 * sx_rhov;
        pUxL_E[idx]    = EC    - 0.5 * sx_E;

        pUxR_rho[idx]  = rhoC  + 0.5 * sx_rho;
        pUxR_rhou[idx] = rhouC + 0.5 * sx_rhou;
        pUxR_rhov[idx] = rhovC + 0.5 * sx_rhov;
        pUxR_E[idx]    = EC    + 0.5 * sx_E;

        pUyD_rho[idx]  = rhoC  - 0.5 * sy_rho;
        pUyD_rhou[idx] = rhouC - 0.5 * sy_rhou;
        pUyD_rhov[idx] = rhovC - 0.5 * sy_rhov;
        pUyD_E[idx]    = EC    - 0.5 * sy_E;

        pUyU_rho[idx]  = rhoC  + 0.5 * sy_rho;
        pUyU_rhou[idx] = rhouC + 0.5 * sy_rhou;
        pUyU_rhov[idx] = rhovC + 0.5 * sy_rhov;
        pUyU_E[idx]    = EC    + 0.5 * sy_E;
    }
}

inline void pass2_fluxes_and_dU(const RowSoA& row, RowScratch& scratch,
                                double rx, double ry, double gm1, int n) {
    const double* __restrict__ UxL_rho  = row.UxL_rho.data();
    const double* __restrict__ UxL_rhou = row.UxL_rhou.data();
    const double* __restrict__ UxL_rhov = row.UxL_rhov.data();
    const double* __restrict__ UxL_E    = row.UxL_E.data();
    const double* __restrict__ UxR_rho  = row.UxR_rho.data();
    const double* __restrict__ UxR_rhou = row.UxR_rhou.data();
    const double* __restrict__ UxR_rhov = row.UxR_rhov.data();
    const double* __restrict__ UxR_E    = row.UxR_E.data();
    const double* __restrict__ UyD_rho  = row.UyD_rho.data();
    const double* __restrict__ UyD_rhou = row.UyD_rhou.data();
    const double* __restrict__ UyD_rhov = row.UyD_rhov.data();
    const double* __restrict__ UyD_E    = row.UyD_E.data();
    const double* __restrict__ UyU_rho  = row.UyU_rho.data();
    const double* __restrict__ UyU_rhou = row.UyU_rhou.data();
    const double* __restrict__ UyU_rhov = row.UyU_rhov.data();
    const double* __restrict__ UyU_E    = row.UyU_E.data();

    double* __restrict__ pdU_rho  = scratch.dU_rho.data();
    double* __restrict__ pdU_rhou = scratch.dU_rhou.data();
    double* __restrict__ pdU_rhov = scratch.dU_rhov.data();
    double* __restrict__ pdU_E    = scratch.dU_E.data();

    #pragma GCC ivdep
    for (int idx = 0; idx < n; ++idx) {
        const double invRho_xL = 1.0 / UxL_rho[idx];
        const double u_xL      = UxL_rhou[idx] * invRho_xL;
        const double v_xL      = UxL_rhov[idx] * invRho_xL;
        const double kin_xL    = 0.5 * UxL_rho[idx] * (u_xL * u_xL + v_xL * v_xL);
        const double p_xL      = gm1 * (UxL_E[idx] - kin_xL);
        const double FL_rho  = UxL_rhou[idx];
        const double FL_rhou = UxL_rhou[idx] * u_xL + p_xL;
        const double FL_rhov = UxL_rhov[idx] * u_xL;
        const double FL_E    = (UxL_E[idx] + p_xL) * u_xL;

        const double invRho_xR = 1.0 / UxR_rho[idx];
        const double u_xR      = UxR_rhou[idx] * invRho_xR;
        const double v_xR      = UxR_rhov[idx] * invRho_xR;
        const double kin_xR    = 0.5 * UxR_rho[idx] * (u_xR * u_xR + v_xR * v_xR);
        const double p_xR      = gm1 * (UxR_E[idx] - kin_xR);
        const double FR_rho  = UxR_rhou[idx];
        const double FR_rhou = UxR_rhou[idx] * u_xR + p_xR;
        const double FR_rhov = UxR_rhov[idx] * u_xR;
        const double FR_E    = (UxR_E[idx] + p_xR) * u_xR;

        const double invRho_yD = 1.0 / UyD_rho[idx];
        const double u_yD      = UyD_rhou[idx] * invRho_yD;
        const double v_yD      = UyD_rhov[idx] * invRho_yD;
        const double kin_yD    = 0.5 * UyD_rho[idx] * (u_yD * u_yD + v_yD * v_yD);
        const double p_yD      = gm1 * (UyD_E[idx] - kin_yD);
        const double GD_rho  = UyD_rhov[idx];
        const double GD_rhou = UyD_rhou[idx] * v_yD;
        const double GD_rhov = UyD_rhov[idx] * v_yD + p_yD;
        const double GD_E    = (UyD_E[idx] + p_yD) * v_yD;

        const double invRho_yU = 1.0 / UyU_rho[idx];
        const double u_yU      = UyU_rhou[idx] * invRho_yU;
        const double v_yU      = UyU_rhov[idx] * invRho_yU;
        const double kin_yU    = 0.5 * UyU_rho[idx] * (u_yU * u_yU + v_yU * v_yU);
        const double p_yU      = gm1 * (UyU_E[idx] - kin_yU);
        const double GU_rho  = UyU_rhov[idx];
        const double GU_rhou = UyU_rhou[idx] * v_yU;
        const double GU_rhov = UyU_rhov[idx] * v_yU + p_yU;
        const double GU_E    = (UyU_E[idx] + p_yU) * v_yU;

        pdU_rho[idx]  = rx * (FL_rho  - FR_rho ) + ry * (GD_rho  - GU_rho );
        pdU_rhou[idx] = rx * (FL_rhou - FR_rhou) + ry * (GD_rhou - GU_rhou);
        pdU_rhov[idx] = rx * (FL_rhov - FR_rhov) + ry * (GD_rhov - GU_rhov);
        pdU_E[idx]    = rx * (FL_E    - FR_E   ) + ry * (GD_E    - GU_E   );
    }
}

inline void pass3_apply_dU(RowSoA& row, const RowScratch& scratch, int n) {
    double* __restrict__ pUxL_rho  = row.UxL_rho.data();
    double* __restrict__ pUxL_rhou = row.UxL_rhou.data();
    double* __restrict__ pUxL_rhov = row.UxL_rhov.data();
    double* __restrict__ pUxL_E    = row.UxL_E.data();
    double* __restrict__ pUxR_rho  = row.UxR_rho.data();
    double* __restrict__ pUxR_rhou = row.UxR_rhou.data();
    double* __restrict__ pUxR_rhov = row.UxR_rhov.data();
    double* __restrict__ pUxR_E    = row.UxR_E.data();
    double* __restrict__ pUyD_rho  = row.UyD_rho.data();
    double* __restrict__ pUyD_rhou = row.UyD_rhou.data();
    double* __restrict__ pUyD_rhov = row.UyD_rhov.data();
    double* __restrict__ pUyD_E    = row.UyD_E.data();
    double* __restrict__ pUyU_rho  = row.UyU_rho.data();
    double* __restrict__ pUyU_rhou = row.UyU_rhou.data();
    double* __restrict__ pUyU_rhov = row.UyU_rhov.data();
    double* __restrict__ pUyU_E    = row.UyU_E.data();

    const double* __restrict__ pdU_rho  = scratch.dU_rho.data();
    const double* __restrict__ pdU_rhou = scratch.dU_rhou.data();
    const double* __restrict__ pdU_rhov = scratch.dU_rhov.data();
    const double* __restrict__ pdU_E    = scratch.dU_E.data();

    #pragma GCC ivdep
    for (int idx = 0; idx < n; ++idx) {
        const double dr  = pdU_rho[idx];
        const double dru = pdU_rhou[idx];
        const double drv = pdU_rhov[idx];
        const double de  = pdU_E[idx];
        pUxL_rho[idx]  += dr;  pUxL_rhou[idx] += dru; pUxL_rhov[idx] += drv; pUxL_E[idx] += de;
        pUxR_rho[idx]  += dr;  pUxR_rhou[idx] += dru; pUxR_rhov[idx] += drv; pUxR_E[idx] += de;
        pUyD_rho[idx]  += dr;  pUyD_rhou[idx] += dru; pUyD_rhov[idx] += drv; pUyD_E[idx] += de;
        pUyU_rho[idx]  += dr;  pUyU_rhou[idx] += dru; pUyU_rhov[idx] += drv; pUyU_E[idx] += de;
    }
}

[[gnu::always_inline]] inline void cons_to_prim_pass(
    const double* __restrict__ Urho, const double* __restrict__ Urhou,
    const double* __restrict__ Urhov, const double* __restrict__ UE,
    double* __restrict__ Wrho, double* __restrict__ Wu,
    double* __restrict__ Wv, double* __restrict__ Wp,
    double gm1, int n) noexcept {
    constexpr double rho_floor = 1.0e-12;
    constexpr double p_floor   = 1.0e-12;
    #pragma GCC ivdep
    for (int idx = 0; idx < n; ++idx) {
        const double rho  = Urho[idx];
        const double rhou = Urhou[idx];
        const double rhov = Urhov[idx];
        const double E    = UE[idx];

        const double inv_rho = 1.0 / rho;
        const double u = rhou * inv_rho;
        const double v = rhov * inv_rho;
        const double kinetic = 0.5 * rho * (u * u + v * v);
        const double p = gm1 * (E - kinetic);

        double Wrho_v = rho;
        double Wp_v   = p;
        if (Wrho_v < rho_floor) Wrho_v = rho_floor;
        if (Wp_v   < p_floor)   Wp_v   = p_floor;

        Wrho[idx] = Wrho_v;
        Wu[idx]   = u;
        Wv[idx]   = v;
        Wp[idx]   = Wp_v;
    }
}

inline void pass4_compute_W(RowSoA& row, double gm1, int n) {
    cons_to_prim_pass(row.UxL_rho.data(), row.UxL_rhou.data(), row.UxL_rhov.data(), row.UxL_E.data(),
                      row.WxL_rho.data(), row.WxL_u.data(), row.WxL_v.data(), row.WxL_p.data(), gm1, n);
    cons_to_prim_pass(row.UxR_rho.data(), row.UxR_rhou.data(), row.UxR_rhov.data(), row.UxR_E.data(),
                      row.WxR_rho.data(), row.WxR_u.data(), row.WxR_v.data(), row.WxR_p.data(), gm1, n);
    cons_to_prim_pass(row.UyD_rho.data(), row.UyD_rhou.data(), row.UyD_rhov.data(), row.UyD_E.data(),
                      row.WyD_rho.data(), row.WyD_u.data(), row.WyD_v.data(), row.WyD_p.data(), gm1, n);
    cons_to_prim_pass(row.UyU_rho.data(), row.UyU_rhou.data(), row.UyU_rhov.data(), row.UyU_E.data(),
                      row.WyU_rho.data(), row.WyU_u.data(), row.WyU_v.data(), row.WyU_p.data(), gm1, n);
}

inline void build_half_pred_row(const HostGrid2D& grid, int j,
                                double rx, double ry,
                                const GasConstants& gas,
                                RowSoA& row, RowScratch& scratch) {
    const int ib = grid.i_begin();
    const int ie = grid.i_end();
    const int n  = ie - (ib - 1) + 1;
    pass1_slopes_and_halves(grid, j, row);
    pass2_fluxes_and_dU(row, scratch, rx, ry, gas.gm1, n);
    pass3_apply_dU(row, scratch, n);
    pass4_compute_W(row, gas.gm1, n);
}

using FaceFluxLine = std::vector<Conserved>;

template <SolverType solver>
inline void compute_x_flux_row_soa(const RowSoA& row,
                                   int nx,
                                   const GasConstants& gas,
                                   FaceFluxLine& fx_row) {
    const double* __restrict__ UxR_rho  = row.UxR_rho.data();
    const double* __restrict__ UxR_rhou = row.UxR_rhou.data();
    const double* __restrict__ UxR_rhov = row.UxR_rhov.data();
    const double* __restrict__ UxR_E    = row.UxR_E.data();
    const double* __restrict__ WxR_rho  = row.WxR_rho.data();
    const double* __restrict__ WxR_u    = row.WxR_u.data();
    const double* __restrict__ WxR_v    = row.WxR_v.data();
    const double* __restrict__ WxR_p    = row.WxR_p.data();
    const double* __restrict__ UxL_rho  = row.UxL_rho.data();
    const double* __restrict__ UxL_rhou = row.UxL_rhou.data();
    const double* __restrict__ UxL_rhov = row.UxL_rhov.data();
    const double* __restrict__ UxL_E    = row.UxL_E.data();
    const double* __restrict__ WxL_rho  = row.WxL_rho.data();
    const double* __restrict__ WxL_u    = row.WxL_u.data();
    const double* __restrict__ WxL_v    = row.WxL_v.data();
    const double* __restrict__ WxL_p    = row.WxL_p.data();

    Conserved* __restrict__ fp = fx_row.data();
    const int n = nx + 1;
    for (int iFace = 0; iFace < n; ++iFace) {
        const Primitive WL(WxR_rho[iFace], WxR_u[iFace], WxR_v[iFace], WxR_p[iFace]);
        const Conserved UL(UxR_rho[iFace], UxR_rhou[iFace], UxR_rhov[iFace], UxR_E[iFace]);
        const Primitive WR(WxL_rho[iFace + 1], WxL_u[iFace + 1], WxL_v[iFace + 1], WxL_p[iFace + 1]);
        const Conserved UR(UxL_rho[iFace + 1], UxL_rhou[iFace + 1], UxL_rhov[iFace + 1], UxL_E[iFace + 1]);
        fp[iFace] = riemann_flux_x<solver>(WL, UL, WR, UR, gas);
    }
}

template <SolverType solver>
inline void compute_y_flux_between_rows_soa(const RowSoA& south_row,
                                            const RowSoA& north_row,
                                            int nx,
                                            const GasConstants& gas,
                                            FaceFluxLine& fy_face) {
    const double* __restrict__ sUyU_rho  = south_row.UyU_rho.data();
    const double* __restrict__ sUyU_rhou = south_row.UyU_rhou.data();
    const double* __restrict__ sUyU_rhov = south_row.UyU_rhov.data();
    const double* __restrict__ sUyU_E    = south_row.UyU_E.data();
    const double* __restrict__ sWyU_rho  = south_row.WyU_rho.data();
    const double* __restrict__ sWyU_u    = south_row.WyU_u.data();
    const double* __restrict__ sWyU_v    = south_row.WyU_v.data();
    const double* __restrict__ sWyU_p    = south_row.WyU_p.data();
    const double* __restrict__ nUyD_rho  = north_row.UyD_rho.data();
    const double* __restrict__ nUyD_rhou = north_row.UyD_rhou.data();
    const double* __restrict__ nUyD_rhov = north_row.UyD_rhov.data();
    const double* __restrict__ nUyD_E    = north_row.UyD_E.data();
    const double* __restrict__ nWyD_rho  = north_row.WyD_rho.data();
    const double* __restrict__ nWyD_u    = north_row.WyD_u.data();
    const double* __restrict__ nWyD_v    = north_row.WyD_v.data();
    const double* __restrict__ nWyD_p    = north_row.WyD_p.data();

    Conserved* __restrict__ fp = fy_face.data();
    for (int i = 0; i < nx; ++i) {
        const int k = i + 1;
        const Primitive WL(sWyU_rho[k], sWyU_u[k], sWyU_v[k], sWyU_p[k]);
        const Conserved UL(sUyU_rho[k], sUyU_rhou[k], sUyU_rhov[k], sUyU_E[k]);
        const Primitive WR(nWyD_rho[k], nWyD_u[k], nWyD_v[k], nWyD_p[k]);
        const Conserved UR(nUyD_rho[k], nUyD_rhou[k], nUyD_rhov[k], nUyD_E[k]);
        fp[i] = riemann_flux_y<solver>(WL, UL, WR, UR, gas);
    }
}

// Row update + folded per-row max-signal pass (mirrors row_fused_mhd): the row
// of Unew just written is still cache-hot, so the next step's amax (same
// per-cell expression as timestep::compute_max_signal_cpu; max reduction is
// order-exact) is reduced here instead of by a separate full-grid sweep.
inline double update_row_from_flux_lines_soa(const HostGrid2D& grid, HostGrid2D& Unew,
                                           int jj,
                                           const FaceFluxLine& fx_row,
                                           const FaceFluxLine& fy_south,
                                           const FaceFluxLine& fy_north,
                                           double dtdx, double dtdy, int nx,
                                           const GasConstants& gas) {
    const int ib     = grid.i_begin();
    const int nx_tot = grid.total_nx();

    const double* __restrict__ grho  = grid.rho_data().data();
    const double* __restrict__ grhou = grid.rhou_data().data();
    const double* __restrict__ grhov = grid.rhov_data().data();
    const double* __restrict__ gE    = grid.E_data().data();
    double* __restrict__ nrho  = Unew.rho_data().data();
    double* __restrict__ nrhou = Unew.rhou_data().data();
    double* __restrict__ nrhov = Unew.rhov_data().data();
    double* __restrict__ nE    = Unew.E_data().data();

    const Conserved* __restrict__ fxr = fx_row.data();
    const Conserved* __restrict__ fyS = fy_south.data();
    const Conserved* __restrict__ fyN = fy_north.data();

    const std::size_t kbase =
        static_cast<std::size_t>(jj) * static_cast<std::size_t>(nx_tot)
      + static_cast<std::size_t>(ib);

    #pragma GCC ivdep
    for (int i = 0; i < nx; ++i) {
        const std::size_t k = kbase + static_cast<std::size_t>(i);

        const double fxL_rho  = fxr[i].rho;
        const double fxL_rhou = fxr[i].rhou;
        const double fxL_rhov = fxr[i].rhov;
        const double fxL_E    = fxr[i].E;

        const double fxR_rho  = fxr[i + 1].rho;
        const double fxR_rhou = fxr[i + 1].rhou;
        const double fxR_rhov = fxr[i + 1].rhov;
        const double fxR_E    = fxr[i + 1].E;

        const double fyB_rho  = fyS[i].rho;
        const double fyB_rhou = fyS[i].rhou;
        const double fyB_rhov = fyS[i].rhov;
        const double fyB_E    = fyS[i].E;

        const double fyT_rho  = fyN[i].rho;
        const double fyT_rhou = fyN[i].rhou;
        const double fyT_rhov = fyN[i].rhov;
        const double fyT_E    = fyN[i].E;

        nrho[k]  = grho[k]  - dtdx * (fxR_rho  - fxL_rho ) - dtdy * (fyT_rho  - fyB_rho );
        nrhou[k] = grhou[k] - dtdx * (fxR_rhou - fxL_rhou) - dtdy * (fyT_rhou - fyB_rhou);
        nrhov[k] = grhov[k] - dtdx * (fxR_rhov - fxL_rhov) - dtdy * (fyT_rhov - fyB_rhov);
        nE[k]    = gE[k]    - dtdx * (fxR_E    - fxL_E   ) - dtdy * (fyT_E    - fyB_E   );
    }

    const double gamma = gas.gamma;
    const double gm1   = gas.gm1;
    double amax = 0.0;
    for (int i = 0; i < nx; ++i) {
        const std::size_t k = kbase + static_cast<std::size_t>(i);

        const double rho  = nrho[k];
        const double rhou = nrhou[k];
        const double rhov = nrhov[k];
        const double E    = nE[k];

        const double inv_rho = 1.0 / rho;
        const double u = rhou * inv_rho;
        const double v = rhov * inv_rho;
        const double kinetic = 0.5 * rho * (u * u + v * v);
        const double p = gm1 * (E - kinetic);
        const double speed = std::sqrt(u * u + v * v)
                           + std::sqrt(gamma * p / rho);

        if (speed > amax) amax = speed;
    }
    return amax;
}

struct Workspace {
    RowSoA prev_row, curr_row, next_row;
    RowScratch scratch;
    FaceFluxLine fx_row, fy_south, fy_north;

    explicit Workspace(int nx) {
        const int row_cells = nx + 2;
        prev_row.resize(row_cells);
        curr_row.resize(row_cells);
        next_row.resize(row_cells);
        scratch.resize(row_cells);
        fx_row.resize(static_cast<std::size_t>(nx + 1));
        fy_south.resize(static_cast<std::size_t>(nx));
        fy_north.resize(static_cast<std::size_t>(nx));
    }
};

// One Workspace per OpenMP thread for the row-chunked parallel advance
// (mirrors row_fused_mhd::WorkspacePool).
struct WorkspacePool {
    std::vector<Workspace> ws;
    explicit WorkspacePool(int nx) {
#ifdef _OPENMP
        const int nth = omp_get_max_threads();
#else
        const int nth = 1;
#endif
        ws.reserve(nth);
        for (int t = 0; t < nth; ++t) ws.emplace_back(nx);
    }
};

// Sweeps rows [r0, r1) with one private Workspace -- the serial row pipeline.
template <SolverType solver>
inline double advance_chunk(const HostGrid2D& grid, HostGrid2D& Unew, int nx,
                            double rx, double ry, double dtdx, double dtdy,
                            const GasConstants& gas, Workspace& ws,
                            int r0, int r1) {
    build_half_pred_row(grid, r0 - 1, rx, ry, gas, ws.prev_row, ws.scratch);
    build_half_pred_row(grid, r0,     rx, ry, gas, ws.curr_row, ws.scratch);
    compute_y_flux_between_rows_soa<solver>(ws.prev_row, ws.curr_row, nx, gas, ws.fy_south);

    double amax = 0.0;
    for (int jj = r0; jj < r1; ++jj) {
        build_half_pred_row(grid, jj + 1, rx, ry, gas, ws.next_row, ws.scratch);
        compute_x_flux_row_soa<solver>(ws.curr_row, nx, gas, ws.fx_row);
        compute_y_flux_between_rows_soa<solver>(ws.curr_row, ws.next_row, nx, gas, ws.fy_north);
        const double row_amax = update_row_from_flux_lines_soa(
            grid, Unew, jj, ws.fx_row, ws.fy_south, ws.fy_north, dtdx, dtdy, nx, gas);
        if (row_amax > amax) amax = row_amax;
        swap_rows(ws.prev_row, ws.curr_row);
        swap_rows(ws.curr_row, ws.next_row);
        ws.fy_south.swap(ws.fy_north);
    }
    return amax;
}

// Advances rows [row_lo, row_hi) of grid -> Unew and returns the max signal
// speed of the updated rows -- the caller feeds it back as the next step's
// amax. advance() sweeps the whole interior; the MPI solver also calls this
// directly on the middle rows while the y halo is in flight, then on the two
// ng-wide edge strips once it lands.
//
// OpenMP: rows are split into one contiguous chunk per thread, each swept with
// a private Workspace. A chunk rebuilds the half-predicted row just below its
// first row, so every y-face flux is computed from identical inputs no matter
// which chunk -- or row-range call -- owns it -> byte-identical for ANY thread
// count and any row split; the max reduction is order-exact. Mirrors
// row_fused_mhd::advance_rows.
template <SolverType solver>
inline double advance_rows(const HostGrid2D& grid, HostGrid2D& Unew, double dt,
                           const GasConstants& gas, WorkspacePool& pool,
                           int row_lo, int row_hi) {
    const int nx   = grid.nx();
    const double rx   = 0.5 * dt / grid.dx();
    const double ry   = 0.5 * dt / grid.dy();
    const double dtdx = dt / grid.dx();
    const double dtdy = dt / grid.dy();

    const int nrows = row_hi - row_lo;
    if (nrows <= 0) return 0.0;
    // Every chunk duplicates two half-pred builds and one y-flux row at its
    // lower boundary, so don't hand a thread fewer than ~4 rows; small ranges
    // (e.g. the MPI edge strips, ng rows) skip the fork/join entirely.
    constexpr int kMinRowsPerChunk = 4;
#ifdef _OPENMP
    const int nth = std::max(1, std::min(omp_get_max_threads(),
                                         nrows / kMinRowsPerChunk));
#else
    const int nth = 1;
#endif
    if (nth == 1)
        return advance_chunk<solver>(grid, Unew, nx, rx, ry, dtdx, dtdy, gas,
                                     pool.ws[0], row_lo, row_hi);

    double amax = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(max : amax)
    {
        const int tid = omp_get_thread_num();
        const int per = (nrows + nth - 1) / nth;
        const int r0  = row_lo + tid * per;
        const int r1  = std::min(row_hi, r0 + per);
        if (r0 < r1) {
            const double a = advance_chunk<solver>(grid, Unew, nx, rx, ry,
                                                   dtdx, dtdy, gas,
                                                   pool.ws[tid], r0, r1);
            if (a > amax) amax = a;
        }
    }
#endif
    return amax;
}

template <SolverType solver>
inline double advance(const HostGrid2D& grid, HostGrid2D& Unew, double dt,
                      const GasConstants& gas, WorkspacePool& pool) {
    return advance_rows<solver>(grid, Unew, dt, gas, pool,
                                grid.j_begin(), grid.j_end());
}

}
