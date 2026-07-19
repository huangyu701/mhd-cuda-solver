#pragma once

#include <cstddef>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "host_grid_mhd.hpp"
#include "types_mhd.hpp"
#include "mhd.hpp"
#include "riemann_mhd.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// MHD CPU row-fused MUSCL-Hancock advance + its row-scratch data structures.
// Pairs with Euler's row_fused_euler.hpp.
namespace row_fused_mhd {

struct RowSoA {
    std::vector<double> UxL[NVARS], UxR[NVARS], UyD[NVARS], UyU[NVARS];
    void resize(int n) {
        const std::size_t sz = static_cast<std::size_t>(n);
        for (int v = 0; v < NVARS; ++v) {
            UxL[v].assign(sz, 0.0); UxR[v].assign(sz, 0.0);
            UyD[v].assign(sz, 0.0); UyU[v].assign(sz, 0.0);
        }
    }
};

inline void swap_rows(RowSoA& a, RowSoA& b) noexcept {
    for (int v = 0; v < NVARS; ++v) {
        a.UxL[v].swap(b.UxL[v]); a.UxR[v].swap(b.UxR[v]);
        a.UyD[v].swap(b.UyD[v]); a.UyU[v].swap(b.UyU[v]);
    }
}

struct RowScratch {
    std::vector<double> dU[NVARS];
    std::vector<unsigned char> bad;   // per-cell positivity flag (predictor fallback)
    void resize(int n) {
        const std::size_t sz = static_cast<std::size_t>(n);
        for (int v = 0; v < NVARS; ++v) dU[v].assign(sz, 0.0);
        bad.assign(sz, 0);
    }
};

struct FaceFluxSoA {
    std::vector<double> f[NVARS];
    void resize(int n_faces) {
        const std::size_t sz = static_cast<std::size_t>(n_faces);
        for (int v = 0; v < NVARS; ++v) f[v].assign(sz, 0.0);
    }
    void swap(FaceFluxSoA& o) noexcept {
        for (int v = 0; v < NVARS; ++v) f[v].swap(o.f[v]);
    }
};

struct Workspace {
    RowSoA prev, curr, next;
    RowScratch scratch;
    FaceFluxSoA fx_face, fy_south, fy_north;
    explicit Workspace(int nx) {
        const int row_cells = nx + 2;
        prev.resize(row_cells); curr.resize(row_cells); next.resize(row_cells);
        scratch.resize(row_cells);
        fx_face.resize(nx + 1);
        fy_south.resize(nx);
        fy_north.resize(nx);
    }
};

// One Workspace per OpenMP thread for the row-chunked parallel advance. Each
// thread sweeps a contiguous block of rows with its private row pipeline, so
// the only sharing is read-only g and disjoint rows of Unew.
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

// ---- row-fused implementation (header-only, mirrors row_fused_euler.hpp) ----
enum : int { CV_RHO=0, CV_MX=1, CV_MY=2, CV_MZ=3, CV_E=4, CV_BX=5, CV_BY=6, CV_BZ=7, CV_PSI=8 };

[[gnu::always_inline]] static inline double slope_vanleer_bf(double uL, double uC, double uR) noexcept {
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

static inline const double* grid_var(const MHDGrid2D& g, int v) {
    switch (v) {
        case CV_RHO: return g.rho_data().data();
        case CV_MX:  return g.mx_data().data();
        case CV_MY:  return g.my_data().data();
        case CV_MZ:  return g.mz_data().data();
        case CV_BY:  return g.by_data().data();
        case CV_BZ:  return g.bz_data().data();
        case CV_E:   return g.E_data().data();
        case CV_BX:  return g.bx_data().data();
        default:     return g.psi_data().data();
    }
}
static inline double* grid_var_mut(MHDGrid2D& g, int v) {
    switch (v) {
        case CV_RHO: return g.rho_data().data();
        case CV_MX:  return g.mx_data().data();
        case CV_MY:  return g.my_data().data();
        case CV_MZ:  return g.mz_data().data();
        case CV_BY:  return g.by_data().data();
        case CV_BZ:  return g.bz_data().data();
        case CV_E:   return g.E_data().data();
        case CV_BX:  return g.bx_data().data();
        default:     return g.psi_data().data();
    }
}

static void pass1_slopes_and_halves(const MHDGrid2D& g, int j, RowSoA& row) {
    const int ib = g.i_begin();
    const int ie = g.i_end();
    const int stride = g.stride_x();
    const int row_base = ib - 1;
    const int n = ie - (ib - 1) + 1;
    const std::size_t off_c = static_cast<std::size_t>(j)     * stride;
    const std::size_t off_d = static_cast<std::size_t>(j - 1) * stride;
    const std::size_t off_u = static_cast<std::size_t>(j + 1) * stride;

    for (int v = 0; v < NVARS; ++v) {
        const double* __restrict__ gC = grid_var(g, v) + off_c;
        const double* __restrict__ gD = grid_var(g, v) + off_d;
        const double* __restrict__ gU = grid_var(g, v) + off_u;
        double* __restrict__ pUxL = row.UxL[v].data();
        double* __restrict__ pUxR = row.UxR[v].data();
        double* __restrict__ pUyD = row.UyD[v].data();
        double* __restrict__ pUyU = row.UyU[v].data();
        #pragma GCC ivdep
        for (int idx = 0; idx < n; ++idx) {
            const int i  = row_base + idx;
            const double UC = gC[i];
            const double sx = slope_vanleer_bf(gC[i-1], UC, gC[i+1]);
            const double sy = slope_vanleer_bf(gD[i],   UC, gU[i]);
            pUxL[idx] = UC - 0.5*sx; pUxR[idx] = UC + 0.5*sx;
            pUyD[idx] = UC - 0.5*sy; pUyU[idx] = UC + 0.5*sy;
        }
    }
}

static void pass2_fluxes_and_dU(const RowSoA& row, RowScratch& scratch,
                                      double rx, double ry, const MHDGasConstants& gas, double ch, int n) {
    const double gm1 = gas.gm1;
    const double ch2 = ch * ch;

    const double* __restrict__ UxL_rho = row.UxL[CV_RHO].data();
    const double* __restrict__ UxL_mx  = row.UxL[CV_MX].data();
    const double* __restrict__ UxL_my  = row.UxL[CV_MY].data();
    const double* __restrict__ UxL_mz  = row.UxL[CV_MZ].data();
    const double* __restrict__ UxL_by  = row.UxL[CV_BY].data();
    const double* __restrict__ UxL_bz  = row.UxL[CV_BZ].data();
    const double* __restrict__ UxL_E   = row.UxL[CV_E].data();
    const double* __restrict__ UxL_bx  = row.UxL[CV_BX].data();
    const double* __restrict__ UxL_psi = row.UxL[CV_PSI].data();

    const double* __restrict__ UxR_rho = row.UxR[CV_RHO].data();
    const double* __restrict__ UxR_mx  = row.UxR[CV_MX].data();
    const double* __restrict__ UxR_my  = row.UxR[CV_MY].data();
    const double* __restrict__ UxR_mz  = row.UxR[CV_MZ].data();
    const double* __restrict__ UxR_by  = row.UxR[CV_BY].data();
    const double* __restrict__ UxR_bz  = row.UxR[CV_BZ].data();
    const double* __restrict__ UxR_E   = row.UxR[CV_E].data();
    const double* __restrict__ UxR_bx  = row.UxR[CV_BX].data();
    const double* __restrict__ UxR_psi = row.UxR[CV_PSI].data();

    const double* __restrict__ UyD_rho = row.UyD[CV_RHO].data();
    const double* __restrict__ UyD_mx  = row.UyD[CV_MX].data();
    const double* __restrict__ UyD_my  = row.UyD[CV_MY].data();
    const double* __restrict__ UyD_mz  = row.UyD[CV_MZ].data();
    const double* __restrict__ UyD_by  = row.UyD[CV_BY].data();
    const double* __restrict__ UyD_bz  = row.UyD[CV_BZ].data();
    const double* __restrict__ UyD_E   = row.UyD[CV_E].data();
    const double* __restrict__ UyD_bx  = row.UyD[CV_BX].data();
    const double* __restrict__ UyD_psi = row.UyD[CV_PSI].data();

    const double* __restrict__ UyU_rho = row.UyU[CV_RHO].data();
    const double* __restrict__ UyU_mx  = row.UyU[CV_MX].data();
    const double* __restrict__ UyU_my  = row.UyU[CV_MY].data();
    const double* __restrict__ UyU_mz  = row.UyU[CV_MZ].data();
    const double* __restrict__ UyU_by  = row.UyU[CV_BY].data();
    const double* __restrict__ UyU_bz  = row.UyU[CV_BZ].data();
    const double* __restrict__ UyU_E   = row.UyU[CV_E].data();
    const double* __restrict__ UyU_bx  = row.UyU[CV_BX].data();
    const double* __restrict__ UyU_psi = row.UyU[CV_PSI].data();

    double* __restrict__ dU_rho = scratch.dU[CV_RHO].data();
    double* __restrict__ dU_mx  = scratch.dU[CV_MX].data();
    double* __restrict__ dU_my  = scratch.dU[CV_MY].data();
    double* __restrict__ dU_mz  = scratch.dU[CV_MZ].data();
    double* __restrict__ dU_by  = scratch.dU[CV_BY].data();
    double* __restrict__ dU_bz  = scratch.dU[CV_BZ].data();
    double* __restrict__ dU_E   = scratch.dU[CV_E].data();
    double* __restrict__ dU_bx  = scratch.dU[CV_BX].data();
    double* __restrict__ dU_psi = scratch.dU[CV_PSI].data();

    #pragma GCC ivdep
    for (int i = 0; i < n; ++i) {
        {
            const double rho=UxL_rho[i], mx=UxL_mx[i], my=UxL_my[i], mz=UxL_mz[i];
            const double bbx=UxL_bx[i], bby=UxL_by[i], bbz=UxL_bz[i];
            const double EE=UxL_E[i], psi=UxL_psi[i];
            const double inv_rho = 1.0 / rho;
            const double u=mx*inv_rho, v=my*inv_rho, w=mz*inv_rho;
            const double bsq = bbx*bbx + bby*bby + bbz*bbz;
            const double kin = 0.5*rho*(u*u + v*v + w*w);
            const double p   = gm1*(EE - kin - 0.5*bsq);
            const double pT  = p + 0.5*bsq;
            const double vdotB = u*bbx + v*bby + w*bbz;
            const double FL_rho = rho*u;
            const double FL_mx  = rho*u*u + pT - bbx*bbx;
            const double FL_my  = rho*v*u - bbx*bby;
            const double FL_mz  = rho*w*u - bbx*bbz;
            const double FL_by  = bby*u - bbx*v;
            const double FL_bz  = bbz*u - bbx*w;
            const double FL_E   = (EE + pT)*u - bbx*vdotB;
            const double FL_bx  = psi;
            const double FL_psi = ch2*bbx;
            const double rhoR=UxR_rho[i], mxR=UxR_mx[i], myR=UxR_my[i], mzR=UxR_mz[i];
            const double bxR=UxR_bx[i], byR=UxR_by[i], bzR=UxR_bz[i];
            const double ER=UxR_E[i], psiR=UxR_psi[i];
            const double inv_rhoR = 1.0 / rhoR;
            const double uR=mxR*inv_rhoR, vR=myR*inv_rhoR, wR=mzR*inv_rhoR;
            const double bsqR = bxR*bxR + byR*byR + bzR*bzR;
            const double kinR = 0.5*rhoR*(uR*uR + vR*vR + wR*wR);
            const double pR   = gm1*(ER - kinR - 0.5*bsqR);
            const double pTR  = pR + 0.5*bsqR;
            const double vdotBR = uR*bxR + vR*byR + wR*bzR;
            const double FR_rho = rhoR*uR;
            const double FR_mx  = rhoR*uR*uR + pTR - bxR*bxR;
            const double FR_my  = rhoR*vR*uR - bxR*byR;
            const double FR_mz  = rhoR*wR*uR - bxR*bzR;
            const double FR_by  = byR*uR - bxR*vR;
            const double FR_bz  = bzR*uR - bxR*wR;
            const double FR_E   = (ER + pTR)*uR - bxR*vdotBR;
            const double FR_bx  = psiR;
            const double FR_psi = ch2*bxR;
            const double rhoD=UyD_rho[i], mxD=UyD_mx[i], myD=UyD_my[i], mzD=UyD_mz[i];
            const double bxD=UyD_bx[i], byD=UyD_by[i], bzD=UyD_bz[i];
            const double ED=UyD_E[i], psiD=UyD_psi[i];
            const double inv_rhoD = 1.0 / rhoD;
            const double uD=mxD*inv_rhoD, vD=myD*inv_rhoD, wD=mzD*inv_rhoD;
            const double bsqD = bxD*bxD + byD*byD + bzD*bzD;
            const double kinD = 0.5*rhoD*(uD*uD + vD*vD + wD*wD);
            const double pD   = gm1*(ED - kinD - 0.5*bsqD);
            const double pTD  = pD + 0.5*bsqD;
            const double vdotBD = uD*bxD + vD*byD + wD*bzD;
            const double GD_rho = rhoD*vD;
            const double GD_mx  = rhoD*uD*vD - byD*bxD;
            const double GD_my  = rhoD*vD*vD + pTD - byD*byD;
            const double GD_mz  = rhoD*wD*vD - byD*bzD;
            const double GD_by  = psiD;
            const double GD_bz  = bzD*vD - byD*wD;
            const double GD_E   = (ED + pTD)*vD - byD*vdotBD;
            const double GD_bx  = bxD*vD - byD*uD;
            const double GD_psi = ch2*byD;
            const double rhoU=UyU_rho[i], mxU=UyU_mx[i], myU=UyU_my[i], mzU=UyU_mz[i];
            const double bxU=UyU_bx[i], byU=UyU_by[i], bzU=UyU_bz[i];
            const double EU=UyU_E[i], psiU=UyU_psi[i];
            const double inv_rhoU = 1.0 / rhoU;
            const double uU=mxU*inv_rhoU, vU=myU*inv_rhoU, wU=mzU*inv_rhoU;
            const double bsqU = bxU*bxU + byU*byU + bzU*bzU;
            const double kinU = 0.5*rhoU*(uU*uU + vU*vU + wU*wU);
            const double pU_  = gm1*(EU - kinU - 0.5*bsqU);
            const double pTU  = pU_ + 0.5*bsqU;
            const double vdotBU = uU*bxU + vU*byU + wU*bzU;
            const double GU_rho = rhoU*vU;
            const double GU_mx  = rhoU*uU*vU - byU*bxU;
            const double GU_my  = rhoU*vU*vU + pTU - byU*byU;
            const double GU_mz  = rhoU*wU*vU - byU*bzU;
            const double GU_by  = psiU;
            const double GU_bz  = bzU*vU - byU*wU;
            const double GU_E   = (EU + pTU)*vU - byU*vdotBU;
            const double GU_bx  = bxU*vU - byU*uU;
            const double GU_psi = ch2*byU;
            dU_rho[i] = rx*(FL_rho - FR_rho) + ry*(GD_rho - GU_rho);
            dU_mx [i] = rx*(FL_mx  - FR_mx ) + ry*(GD_mx  - GU_mx );
            dU_my [i] = rx*(FL_my  - FR_my ) + ry*(GD_my  - GU_my );
            dU_mz [i] = rx*(FL_mz  - FR_mz ) + ry*(GD_mz  - GU_mz );
            dU_by [i] = rx*(FL_by  - FR_by ) + ry*(GD_by  - GU_by );
            dU_bz [i] = rx*(FL_bz  - FR_bz ) + ry*(GD_bz  - GU_bz );
            dU_E  [i] = rx*(FL_E   - FR_E  ) + ry*(GD_E   - GU_E  );
            dU_bx [i] = rx*(FL_bx  - FR_bx ) + ry*(GD_bx  - GU_bx );
            dU_psi[i] = rx*(FL_psi - FR_psi) + ry*(GD_psi - GU_psi);
        }
    }
}

static void pass3_apply_dU(RowSoA& row, RowScratch& scratch, int n) {
    for (int v = 0; v < NVARS; ++v) {
        double* __restrict__ pUxL = row.UxL[v].data();
        double* __restrict__ pUxR = row.UxR[v].data();
        double* __restrict__ pUyD = row.UyD[v].data();
        double* __restrict__ pUyU = row.UyU[v].data();
        const double* __restrict__ pdU = scratch.dU[v].data();
        #pragma GCC ivdep
        for (int i = 0; i < n; ++i) {
            const double d = pdU[i];
            pUxL[i] += d; pUxR[i] += d; pUyD[i] += d; pUyU[i] += d;
        }
    }

    // Vectorized positivity scan: flag each cell whose predicted half-states
    // would carry non-positive density or pressure on any of the 4 faces.
    // Per-side pressure is the same branchless math as the old scalar `check`
    // (rho<=0 -> inv_rho is +inf -> p is NaN -> (p>0.0) is false -> side fails),
    // so the set of flagged cells is bit-for-bit the one the scalar loop found.
    // Well-resolved flows leave every flag clear, so the scalar fallback below
    // is skipped entirely.
    unsigned char* __restrict__ bad = scratch.bad.data();
    const double* __restrict__ Lr=row.UxL[CV_RHO].data(); const double* __restrict__ Lmx=row.UxL[CV_MX].data();
    const double* __restrict__ Lmy=row.UxL[CV_MY].data(); const double* __restrict__ Lmz=row.UxL[CV_MZ].data();
    const double* __restrict__ Lby=row.UxL[CV_BY].data(); const double* __restrict__ Lbz=row.UxL[CV_BZ].data();
    const double* __restrict__ LE=row.UxL[CV_E].data();   const double* __restrict__ Lbx=row.UxL[CV_BX].data();
    const double* __restrict__ Rr=row.UxR[CV_RHO].data(); const double* __restrict__ Rmx=row.UxR[CV_MX].data();
    const double* __restrict__ Rmy=row.UxR[CV_MY].data(); const double* __restrict__ Rmz=row.UxR[CV_MZ].data();
    const double* __restrict__ Rby=row.UxR[CV_BY].data(); const double* __restrict__ Rbz=row.UxR[CV_BZ].data();
    const double* __restrict__ RE=row.UxR[CV_E].data();   const double* __restrict__ Rbx=row.UxR[CV_BX].data();
    const double* __restrict__ Dr=row.UyD[CV_RHO].data(); const double* __restrict__ Dmx=row.UyD[CV_MX].data();
    const double* __restrict__ Dmy=row.UyD[CV_MY].data(); const double* __restrict__ Dmz=row.UyD[CV_MZ].data();
    const double* __restrict__ Dby=row.UyD[CV_BY].data(); const double* __restrict__ Dbz=row.UyD[CV_BZ].data();
    const double* __restrict__ DE=row.UyD[CV_E].data();   const double* __restrict__ Dbx=row.UyD[CV_BX].data();
    const double* __restrict__ Ur=row.UyU[CV_RHO].data(); const double* __restrict__ Umx=row.UyU[CV_MX].data();
    const double* __restrict__ Umy=row.UyU[CV_MY].data(); const double* __restrict__ Umz=row.UyU[CV_MZ].data();
    const double* __restrict__ Uby=row.UyU[CV_BY].data(); const double* __restrict__ Ubz=row.UyU[CV_BZ].data();
    const double* __restrict__ UE=row.UyU[CV_E].data();   const double* __restrict__ Ubx=row.UyU[CV_BX].data();

    // Division-free positivity test. For rho>0 (and gamma>1), p>0 is equivalent
    // to  rho*(E - mag) - 0.5*(mx^2+my^2+mz^2) > 0, which avoids the per-side
    // 1/rho. (gm1 > 0 does not affect the sign so it is dropped.)
    auto side_ok = [](double rho, double mx, double my, double mz,
                      double by, double bz, double E, double bx) -> int {
        const double msq = mx*mx + my*my + mz*mz;
        const double mag = 0.5*(bx*bx + by*by + bz*bz);
        const double lhs = rho*(E - mag) - 0.5*msq;
        return (rho > 0.0) & (lhs > 0.0);
    };

    int any = 0;
    #pragma GCC ivdep
    for (int i = 0; i < n; ++i) {
        const int ok = side_ok(Lr[i],Lmx[i],Lmy[i],Lmz[i],Lby[i],Lbz[i],LE[i],Lbx[i])
                     & side_ok(Rr[i],Rmx[i],Rmy[i],Rmz[i],Rby[i],Rbz[i],RE[i],Rbx[i])
                     & side_ok(Dr[i],Dmx[i],Dmy[i],Dmz[i],Dby[i],Dbz[i],DE[i],Dbx[i])
                     & side_ok(Ur[i],Umx[i],Umy[i],Umz[i],Uby[i],Ubz[i],UE[i],Ubx[i]);
        const unsigned char b = ok ? 0 : 1;
        bad[i] = b;
        any |= b;
    }
    if (any) {
        for (int i = 0; i < n; ++i) {
            if (!bad[i]) continue;
            for (int v = 0; v < NVARS; ++v) {
                const double dU = scratch.dU[v][i];
                const double avg = 0.25 * ((row.UxL[v][i] - dU) + (row.UxR[v][i] - dU)
                                         + (row.UyD[v][i] - dU) + (row.UyU[v][i] - dU));
                row.UxL[v][i] = avg; row.UxR[v][i] = avg;
                row.UyD[v][i] = avg; row.UyU[v][i] = avg;
            }
        }
    }
}

static void build_half_pred_row(const MHDGrid2D& g, int j, double rx, double ry,
                                const MHDGasConstants& gas, double ch,
                                RowSoA& row, RowScratch& scratch) {
    const int ib = g.i_begin(), ie = g.i_end();
    const int n  = ie - (ib - 1) + 1;
    pass1_slopes_and_halves(g, j, row);
    pass2_fluxes_and_dU(row, scratch, rx, ry, gas, ch, n);
    pass3_apply_dU(row, scratch, n);
}

struct HlldFlux { double rho, mn, mt, mz, bt, bz, E, bn, psi; };

// Production HLL CPU path. This scalar-argument form preserves the structured
// solver's selected expressions while exposing the row's SoA streams to the
// vectorizer, mirroring the established HLLD CPU specialization below. It is
// shared by serial and MPI.
[[gnu::always_inline]] static inline HlldFlux hll_core(
        double rL, double mnL, double mtL, double mzL, double btL, double bzL,
        double EL, double bnL, double psiL,
        double rR, double mnR, double mtR, double mzR, double btR, double bzR,
        double ER, double bnR, double psiR,
        double gamma, double gm1, double ch) noexcept {
    const double Bx = 0.5*(bnL+bnR) - (psiR-psiL)/(2.0*ch);
    const double psi_s = 0.5*(psiL+psiR) - 0.5*ch*(bnR-bnL);
    const double Bx2 = Bx*Bx;

    const double irL=1.0/rL, uL=mnL*irL, vL=mtL*irL, wL=mzL*irL;
    const double kinL=0.5*rL*(uL*uL+vL*vL+wL*wL);
    const double magL=0.5*(Bx2+btL*btL+bzL*bzL);
    const double pL=gm1*(EL-kinL-magL);
    const double irR=1.0/rR, uR=mnR*irR, vR=mtR*irR, wR=mzR*irR;
    const double kinR=0.5*rR*(uR*uR+vR*vR+wR*wR);
    const double magR=0.5*(Bx2+btR*btR+bzR*bzR);
    const double pR=gm1*(ER-kinR-magR);

    const double b2L=Bx2+btL*btL+bzL*bzL;
    const double gpL=gamma*pL, ssL=gpL+b2L;
    const double discL=ssL*ssL-4.0*gpL*Bx2;
    const double dL=discL>0.0?std::sqrt(discL):0.0;
    const double cf2L=0.5*(ssL+dL)/rL;
    const double cfL=std::sqrt(cf2L>0.0?cf2L:0.0);
    const double b2R=Bx2+btR*btR+bzR*bzR;
    const double gpR=gamma*pR, ssR=gpR+b2R;
    const double discR=ssR*ssR-4.0*gpR*Bx2;
    const double dR=discR>0.0?std::sqrt(discR):0.0;
    const double cf2R=0.5*(ssR+dR)/rR;
    const double cfR=std::sqrt(cf2R>0.0?cf2R:0.0);
    const double cmax=std::max(cfL,cfR);
    const double SL=std::min(uL,uR)-cmax;
    const double SR=std::max(uL,uR)+cmax;

    const double pTL=pL+magL, pTR=pR+magR;
    const double vdotBL=uL*Bx+vL*btL+wL*bzL;
    const double vdotBR=uR*Bx+vR*btR+wR*bzR;
    const double FL_rho=rL*uL;
    const double FL_mn=rL*uL*uL+pTL-Bx2;
    const double FL_mt=rL*vL*uL-Bx*btL;
    const double FL_mz=rL*wL*uL-Bx*bzL;
    const double FL_bt=btL*uL-Bx*vL;
    const double FL_bz=bzL*uL-Bx*wL;
    const double FL_E=(EL+pTL)*uL-Bx*vdotBL;
    const double FR_rho=rR*uR;
    const double FR_mn=rR*uR*uR+pTR-Bx2;
    const double FR_mt=rR*vR*uR-Bx*btR;
    const double FR_mz=rR*wR*uR-Bx*bzR;
    const double FR_bt=btR*uR-Bx*vR;
    const double FR_bz=bzR*uR-Bx*wR;
    const double FR_E=(ER+pTR)*uR-Bx*vdotBR;

    const double inv=1.0/(SR-SL);
    #define HLL_PICK(FL_,FR_,UL_,UR_) \
        (SL>=0.0?FL_:(SR<=0.0?FR_:inv*(SR*FL_-SL*FR_+(SR*SL)*(UR_-UL_))))
    HlldFlux F;
    F.rho=HLL_PICK(FL_rho,FR_rho,rL,rR);
    F.mn =HLL_PICK(FL_mn, FR_mn, mnL,mnR);
    F.mt =HLL_PICK(FL_mt, FR_mt, mtL,mtR);
    F.mz =HLL_PICK(FL_mz, FR_mz, mzL,mzR);
    F.bt =HLL_PICK(FL_bt, FR_bt, btL,btR);
    F.bz =HLL_PICK(FL_bz, FR_bz, bzL,bzR);
    F.E  =HLL_PICK(FL_E,  FR_E,  EL, ER);
    #undef HLL_PICK
    F.bn=psi_s;
    F.psi=ch*ch*Bx;
    return F;
}

// Flattened (scalar-SoA) HLLD core for the CPU row sweep: same physics as the
// structured mhd::hlld_flux_x that the GPU shares, but takes plain doubles so
// the `#pragma GCC ivdep` row loops auto-vectorize. This is a CPU-only
// specialization with no Euler counterpart (Euler's HLLC calls the structured
// Riemann solver directly).
// Keep in physical sync with mhd::hlld_flux_x (same selected expressions and
// values); not part of the GPU bit-exact set. Evaluation strategy diverges
// deliberately since 2026-07-17: the structured solver skips the unselected
// double-star side behind a branch, while this core computes both sides and
// picks -- in the ivdep-vectorized rows a data-dependent branch becomes
// per-lane masking, so the skip saves nothing and would jeopardise SIMD
// codegen. Selected values are identical either way.
// Used by both serial and MPI (both call row_fused_mhd::advance).
[[gnu::always_inline]] static inline HlldFlux hlld_core(
        double rL, double mnL, double mtL, double mzL, double btL, double bzL,
        double EL, double bnL, double psiL,
        double rR, double mnR, double mtR, double mzR, double btR, double bzR,
        double ER, double bnR, double psiR,
        double gamma, double gm1, double ch, double ch2, double inv2ch) noexcept {
    const double Bx    = 0.5*(bnL+bnR) - (psiR-psiL)*inv2ch;
    const double psi_s = 0.5*(psiL+psiR) - 0.5*ch*(bnR-bnL);
    const double Bx2 = Bx*Bx;
    const double absBx = std::fabs(Bx);

    const double irL=1.0/rL, uL=mnL*irL, vL=mtL*irL, wL=mzL*irL;
    const double b2L = Bx2 + btL*btL + bzL*bzL, magL = 0.5*b2L;
    const double pL = gm1*(EL - 0.5*rL*(uL*uL+vL*vL+wL*wL) - magL);
    const double irR=1.0/rR, uR=mnR*irR, vR=mtR*irR, wR=mzR*irR;
    const double b2R = Bx2 + btR*btR + bzR*bzR, magR = 0.5*b2R;
    const double pR = gm1*(ER - 0.5*rR*(uR*uR+vR*vR+wR*wR) - magR);

    const double gpL=gamma*pL, sL_=gpL+b2L;
    const double discL=sL_*sL_-4.0*gpL*Bx2;
    const double cf2L=0.5*(sL_+(discL>0.0?std::sqrt(discL):0.0))*irL;
    const double cfL=std::sqrt(cf2L>0.0?cf2L:0.0);
    const double gpR=gamma*pR, sR_=gpR+b2R;
    const double discR=sR_*sR_-4.0*gpR*Bx2;
    const double cf2R=0.5*(sR_+(discR>0.0?std::sqrt(discR):0.0))*irR;
    const double cfR=std::sqrt(cf2R>0.0?cf2R:0.0);
    // Miyoshi & Kusano (2005) Eq.(67); ch excluded (GLM psi<->Bx solved separately).
    // Keep in sync with mhd::waveSpeeds in riemann_mhd.hpp.
    const double cmax=std::max(cfL,cfR);
    const double SL=std::min(uL,uR)-cmax;
    const double SR=std::max(uL,uR)+cmax;

    const double pTL=pL+magL, pTR=pR+magR;
    const double vdotBL=uL*Bx+vL*btL+wL*bzL;
    const double vdotBR=uR*Bx+vR*btR+wR*bzR;
    const double FL_rho=rL*uL;
    const double FL_mn =rL*uL*uL+pTL-Bx2;
    const double FL_mt =rL*vL*uL-Bx*btL;
    const double FL_mz =rL*wL*uL-Bx*bzL;
    const double FL_bt =btL*uL-Bx*vL;
    const double FL_bz =bzL*uL-Bx*wL;
    const double FL_E  =(EL+pTL)*uL-Bx*vdotBL;
    const double FR_rho=rR*uR;
    const double FR_mn =rR*uR*uR+pTR-Bx2;
    const double FR_mt =rR*vR*uR-Bx*btR;
    const double FR_mz =rR*wR*uR-Bx*bzR;
    const double FR_bt =btR*uR-Bx*vR;
    const double FR_bz =bzR*uR-Bx*wR;
    const double FR_E  =(ER+pTR)*uR-Bx*vdotBR;

    const double denomM=(SR-uR)*rR-(SL-uL)*rL;
    const double SM=((SR-uR)*rR*uR-(SL-uL)*rL*uL-pTR+pTL)/denomM;
    const double pTs=((SR-uR)*rR*pTL-(SL-uL)*rL*pTR
                      +rL*rR*(SR-uR)*(SL-uL)*(uR-uL))/denomM;

    const double rhosL=rL*(SL-uL)/(SL-SM);
    const double denomL=rL*(SL-uL)*(SL-SM)-Bx2;
    const bool   singL=std::fabs(denomL)<1e-30*(rL*(SL-uL)*(SL-uL)+1.0);
    const double invL=1.0/denomL;
    const double tbyzL=(rL*(SL-uL)*(SL-uL)-Bx2)*invL;
    const double vsL =singL?vL :vL-Bx*btL*(SM-uL)*invL;
    const double wsL =singL?wL :wL-Bx*bzL*(SM-uL)*invL;
    const double bysL=singL?btL:btL*tbyzL;
    const double bzsL=singL?bzL:bzL*tbyzL;
    const double vsdotBL=SM*Bx+vsL*bysL+wsL*bzsL;
    const double EsL=((SL-uL)*EL-pTL*uL+pTs*SM+Bx*(vdotBL-vsdotBL))/(SL-SM);

    const double rhosR=rR*(SR-uR)/(SR-SM);
    const double denomR=rR*(SR-uR)*(SR-SM)-Bx2;
    const bool   singR=std::fabs(denomR)<1e-30*(rR*(SR-uR)*(SR-uR)+1.0);
    const double invR=1.0/denomR;
    const double tbyzR=(rR*(SR-uR)*(SR-uR)-Bx2)*invR;
    const double vsR =singR?vR :vR-Bx*btR*(SM-uR)*invR;
    const double wsR =singR?wR :wR-Bx*bzR*(SM-uR)*invR;
    const double bysR=singR?btR:btR*tbyzR;
    const double bzsR=singR?bzR:bzR*tbyzR;
    const double vsdotBR=SM*Bx+vsR*bysR+wsR*bzsR;
    const double EsR=((SR-uR)*ER-pTR*uR+pTs*SM+Bx*(vdotBR-vsdotBR))/(SR-SM);

    const double FsL_rho=FL_rho+SL*(rhosL-rL);
    const double FsL_mn =FL_mn +SL*(rhosL*SM-mnL);
    const double FsL_mt =FL_mt +SL*(rhosL*vsL-mtL);
    const double FsL_mz =FL_mz +SL*(rhosL*wsL-mzL);
    const double FsL_bt =FL_bt +SL*(bysL-btL);
    const double FsL_bz =FL_bz +SL*(bzsL-bzL);
    const double FsL_E  =FL_E  +SL*(EsL-EL);
    const double FsR_rho=FR_rho+SR*(rhosR-rR);
    const double FsR_mn =FR_mn +SR*(rhosR*SM-mnR);
    const double FsR_mt =FR_mt +SR*(rhosR*vsR-mtR);
    const double FsR_mz =FR_mz +SR*(rhosR*wsR-mzR);
    const double FsR_bt =FR_bt +SR*(bysR-btR);
    const double FsR_bz =FR_bz +SR*(bzsR-bzR);
    const double FsR_E  =FR_E  +SR*(EsR-ER);

    const double sqrtL=std::sqrt(rhosL), sqrtR=std::sqrt(rhosR);
    const double SsL=SM-absBx/sqrtL;
    const double SsR=SM+absBx/sqrtR;
    const bool degenerate=absBx<1e-12*(1.0+std::fabs(SR-SL));
    const double sgn=Bx>0.0?1.0:-1.0;
    const double denomV=sqrtL+sqrtR;
    const double vss =(sqrtL*vsL+sqrtR*vsR+(bysR-bysL)*sgn)/denomV;
    const double wss =(sqrtL*wsL+sqrtR*wsR+(bzsR-bzsL)*sgn)/denomV;
    const double byss=(sqrtL*bysR+sqrtR*bysL+sqrtL*sqrtR*(vsR-vsL)*sgn)/denomV;
    const double bzss=(sqrtL*bzsR+sqrtR*bzsL+sqrtL*sqrtR*(wsR-wsL)*sgn)/denomV;
    const double vssdotB=SM*Bx+vss*byss+wss*bzss;
    const double UssLE=EsL-sqrtL*(vsdotBL-vssdotB)*sgn;
    const double UssRE=EsR+sqrtR*(vsdotBR-vssdotB)*sgn;

    const double FssL_mt=FsL_mt+SsL*(rhosL*vss-rhosL*vsL);
    const double FssL_mz=FsL_mz+SsL*(rhosL*wss-rhosL*wsL);
    const double FssL_bt=FsL_bt+SsL*(byss-bysL);
    const double FssL_bz=FsL_bz+SsL*(bzss-bzsL);
    const double FssL_E =FsL_E +SsL*(UssLE-EsL);
    const double FssR_mt=FsR_mt+SsR*(rhosR*vss-rhosR*vsR);
    const double FssR_mz=FsR_mz+SsR*(rhosR*wss-rhosR*wsR);
    const double FssR_bt=FsR_bt+SsR*(byss-bysR);
    const double FssR_bz=FsR_bz+SsR*(bzss-bzsR);
    const double FssR_E =FsR_E +SsR*(UssRE-EsR);

    const bool uFL=SL>=0.0;
    const bool uFR=SR<=0.0;
    #define HLLD_PICK(FL_,FR_,FsL_,FssL_,FssR_,FsR_,half_) \
        (uFL?FL_:(uFR?FR_:(degenerate \
           ? (SM>=0.0?FsL_:(SR>=0.0?FsR_:half_)) \
           : (SsL>=0.0?FsL_:(SM>=0.0?FssL_:(SsR>=0.0?FssR_:(SR>=0.0?FsR_:half_)))))))
    HlldFlux F;
    F.rho=HLLD_PICK(FL_rho,FR_rho,FsL_rho,FsL_rho,FsR_rho,FsR_rho,0.5*(FL_rho+FR_rho));
    F.mn =HLLD_PICK(FL_mn ,FR_mn ,FsL_mn ,FsL_mn ,FsR_mn ,FsR_mn ,0.5*(FL_mn +FR_mn ));
    F.mt =HLLD_PICK(FL_mt ,FR_mt ,FsL_mt ,FssL_mt,FssR_mt,FsR_mt ,0.5*(FL_mt +FR_mt ));
    F.mz =HLLD_PICK(FL_mz ,FR_mz ,FsL_mz ,FssL_mz,FssR_mz,FsR_mz ,0.5*(FL_mz +FR_mz ));
    F.bt =HLLD_PICK(FL_bt ,FR_bt ,FsL_bt ,FssL_bt,FssR_bt,FsR_bt ,0.5*(FL_bt +FR_bt ));
    F.bz =HLLD_PICK(FL_bz ,FR_bz ,FsL_bz ,FssL_bz,FssR_bz,FsR_bz ,0.5*(FL_bz +FR_bz ));
    F.E  =HLLD_PICK(FL_E  ,FR_E  ,FsL_E  ,FssL_E ,FssR_E ,FsR_E  ,0.5*(FL_E  +FR_E  ));
    #undef HLLD_PICK
    F.bn = psi_s;
    F.psi= ch2*Bx;
    return F;
}

static void hlld_x_row_simd(const RowSoA& row, int nx, const MHDGasConstants& gas, double ch,
                            FaceFluxSoA& out) {
    const double gm1 = gas.gm1, ch2 = ch*ch, inv2ch = 1.0/(2.0*ch);
    const int n = nx + 1;
    const double* __restrict__ Lr=row.UxR[CV_RHO].data(); const double* __restrict__ Lmx=row.UxR[CV_MX].data();
    const double* __restrict__ Lmy=row.UxR[CV_MY].data(); const double* __restrict__ Lmz=row.UxR[CV_MZ].data();
    const double* __restrict__ Lby=row.UxR[CV_BY].data(); const double* __restrict__ Lbz=row.UxR[CV_BZ].data();
    const double* __restrict__ LE=row.UxR[CV_E].data();   const double* __restrict__ Lbx=row.UxR[CV_BX].data();
    const double* __restrict__ Lps=row.UxR[CV_PSI].data();
    const double* __restrict__ Rr=row.UxL[CV_RHO].data()+1; const double* __restrict__ Rmx=row.UxL[CV_MX].data()+1;
    const double* __restrict__ Rmy=row.UxL[CV_MY].data()+1; const double* __restrict__ Rmz=row.UxL[CV_MZ].data()+1;
    const double* __restrict__ Rby=row.UxL[CV_BY].data()+1; const double* __restrict__ Rbz=row.UxL[CV_BZ].data()+1;
    const double* __restrict__ RE=row.UxL[CV_E].data()+1;   const double* __restrict__ Rbx=row.UxL[CV_BX].data()+1;
    const double* __restrict__ Rps=row.UxL[CV_PSI].data()+1;
    double* __restrict__ orho=out.f[CV_RHO].data(); double* __restrict__ omx=out.f[CV_MX].data();
    double* __restrict__ omy=out.f[CV_MY].data();   double* __restrict__ omz=out.f[CV_MZ].data();
    double* __restrict__ oby=out.f[CV_BY].data();   double* __restrict__ obz=out.f[CV_BZ].data();
    double* __restrict__ oE=out.f[CV_E].data();     double* __restrict__ obx=out.f[CV_BX].data();
    double* __restrict__ opsi=out.f[CV_PSI].data();

    #pragma GCC ivdep
    for (int i = 0; i < n; ++i) {
        const HlldFlux F = hlld_core(
            Lr[i],Lmx[i],Lmy[i],Lmz[i],Lby[i],Lbz[i],LE[i],Lbx[i],Lps[i],
            Rr[i],Rmx[i],Rmy[i],Rmz[i],Rby[i],Rbz[i],RE[i],Rbx[i],Rps[i],
            gas.gamma,gm1,ch,ch2,inv2ch);
        orho[i]=F.rho; omx[i]=F.mn; omy[i]=F.mt; omz[i]=F.mz;
        oby[i]=F.bt;   obz[i]=F.bz; oE[i]=F.E;   obx[i]=F.bn; opsi[i]=F.psi;
    }
}

static void hlld_y_row_simd(const RowSoA& south, const RowSoA& north,
                            int nx, const MHDGasConstants& gas, double ch, FaceFluxSoA& out) {
    const double gm1 = gas.gm1, ch2 = ch*ch, inv2ch = 1.0/(2.0*ch);
    const double* __restrict__ Sr=south.UyU[CV_RHO].data()+1; const double* __restrict__ Smx=south.UyU[CV_MX].data()+1;
    const double* __restrict__ Smy=south.UyU[CV_MY].data()+1; const double* __restrict__ Smz=south.UyU[CV_MZ].data()+1;
    const double* __restrict__ Sby=south.UyU[CV_BY].data()+1; const double* __restrict__ Sbz=south.UyU[CV_BZ].data()+1;
    const double* __restrict__ SE=south.UyU[CV_E].data()+1;   const double* __restrict__ Sbx=south.UyU[CV_BX].data()+1;
    const double* __restrict__ Sps=south.UyU[CV_PSI].data()+1;
    const double* __restrict__ Nr=north.UyD[CV_RHO].data()+1; const double* __restrict__ Nmx=north.UyD[CV_MX].data()+1;
    const double* __restrict__ Nmy=north.UyD[CV_MY].data()+1; const double* __restrict__ Nmz=north.UyD[CV_MZ].data()+1;
    const double* __restrict__ Nby=north.UyD[CV_BY].data()+1; const double* __restrict__ Nbz=north.UyD[CV_BZ].data()+1;
    const double* __restrict__ NE=north.UyD[CV_E].data()+1;   const double* __restrict__ Nbx=north.UyD[CV_BX].data()+1;
    const double* __restrict__ Nps=north.UyD[CV_PSI].data()+1;
    double* __restrict__ orho=out.f[CV_RHO].data(); double* __restrict__ omx=out.f[CV_MX].data();
    double* __restrict__ omy=out.f[CV_MY].data();   double* __restrict__ omz=out.f[CV_MZ].data();
    double* __restrict__ oby=out.f[CV_BY].data();   double* __restrict__ obz=out.f[CV_BZ].data();
    double* __restrict__ oE=out.f[CV_E].data();     double* __restrict__ obx=out.f[CV_BX].data();
    double* __restrict__ opsi=out.f[CV_PSI].data();

    #pragma GCC ivdep
    for (int i = 0; i < nx; ++i) {
        const HlldFlux F = hlld_core(
            Sr[i],Smy[i],Smx[i],Smz[i],Sbx[i],Sbz[i],SE[i],Sby[i],Sps[i],
            Nr[i],Nmy[i],Nmx[i],Nmz[i],Nbx[i],Nbz[i],NE[i],Nby[i],Nps[i],
            gas.gamma,gm1,ch,ch2,inv2ch);
        orho[i]=F.rho; omy[i]=F.mn; omx[i]=F.mt; omz[i]=F.mz;
        oby[i]=F.bn;   obx[i]=F.bt; obz[i]=F.bz; oE[i]=F.E; opsi[i]=F.psi;
    }
}

static void hll_x_row_simd(const RowSoA& row, int nx, const MHDGasConstants& gas,
                           double ch, FaceFluxSoA& out) {
    const int n=nx+1;
    const double* __restrict__ Lr=row.UxR[CV_RHO].data(); const double* __restrict__ Lmx=row.UxR[CV_MX].data();
    const double* __restrict__ Lmy=row.UxR[CV_MY].data(); const double* __restrict__ Lmz=row.UxR[CV_MZ].data();
    const double* __restrict__ Lby=row.UxR[CV_BY].data(); const double* __restrict__ Lbz=row.UxR[CV_BZ].data();
    const double* __restrict__ LE=row.UxR[CV_E].data();   const double* __restrict__ Lbx=row.UxR[CV_BX].data();
    const double* __restrict__ Lps=row.UxR[CV_PSI].data();
    const double* __restrict__ Rr=row.UxL[CV_RHO].data()+1; const double* __restrict__ Rmx=row.UxL[CV_MX].data()+1;
    const double* __restrict__ Rmy=row.UxL[CV_MY].data()+1; const double* __restrict__ Rmz=row.UxL[CV_MZ].data()+1;
    const double* __restrict__ Rby=row.UxL[CV_BY].data()+1; const double* __restrict__ Rbz=row.UxL[CV_BZ].data()+1;
    const double* __restrict__ RE=row.UxL[CV_E].data()+1;   const double* __restrict__ Rbx=row.UxL[CV_BX].data()+1;
    const double* __restrict__ Rps=row.UxL[CV_PSI].data()+1;
    double* __restrict__ orho=out.f[CV_RHO].data(); double* __restrict__ omx=out.f[CV_MX].data();
    double* __restrict__ omy=out.f[CV_MY].data();   double* __restrict__ omz=out.f[CV_MZ].data();
    double* __restrict__ oby=out.f[CV_BY].data();   double* __restrict__ obz=out.f[CV_BZ].data();
    double* __restrict__ oE=out.f[CV_E].data();     double* __restrict__ obx=out.f[CV_BX].data();
    double* __restrict__ opsi=out.f[CV_PSI].data();
    #pragma GCC ivdep
    for(int i=0;i<n;++i){
        const HlldFlux F=hll_core(
            Lr[i],Lmx[i],Lmy[i],Lmz[i],Lby[i],Lbz[i],LE[i],Lbx[i],Lps[i],
            Rr[i],Rmx[i],Rmy[i],Rmz[i],Rby[i],Rbz[i],RE[i],Rbx[i],Rps[i],
            gas.gamma,gas.gm1,ch);
        orho[i]=F.rho; omx[i]=F.mn; omy[i]=F.mt; omz[i]=F.mz;
        oby[i]=F.bt; obz[i]=F.bz; oE[i]=F.E; obx[i]=F.bn; opsi[i]=F.psi;
    }
}

static void hll_y_row_simd(const RowSoA& south, const RowSoA& north, int nx,
                           const MHDGasConstants& gas, double ch, FaceFluxSoA& out) {
    const double* __restrict__ Sr=south.UyU[CV_RHO].data()+1; const double* __restrict__ Smx=south.UyU[CV_MX].data()+1;
    const double* __restrict__ Smy=south.UyU[CV_MY].data()+1; const double* __restrict__ Smz=south.UyU[CV_MZ].data()+1;
    const double* __restrict__ Sby=south.UyU[CV_BY].data()+1; const double* __restrict__ Sbz=south.UyU[CV_BZ].data()+1;
    const double* __restrict__ SE=south.UyU[CV_E].data()+1;   const double* __restrict__ Sbx=south.UyU[CV_BX].data()+1;
    const double* __restrict__ Sps=south.UyU[CV_PSI].data()+1;
    const double* __restrict__ Nr=north.UyD[CV_RHO].data()+1; const double* __restrict__ Nmx=north.UyD[CV_MX].data()+1;
    const double* __restrict__ Nmy=north.UyD[CV_MY].data()+1; const double* __restrict__ Nmz=north.UyD[CV_MZ].data()+1;
    const double* __restrict__ Nby=north.UyD[CV_BY].data()+1; const double* __restrict__ Nbz=north.UyD[CV_BZ].data()+1;
    const double* __restrict__ NE=north.UyD[CV_E].data()+1;   const double* __restrict__ Nbx=north.UyD[CV_BX].data()+1;
    const double* __restrict__ Nps=north.UyD[CV_PSI].data()+1;
    double* __restrict__ orho=out.f[CV_RHO].data(); double* __restrict__ omx=out.f[CV_MX].data();
    double* __restrict__ omy=out.f[CV_MY].data();   double* __restrict__ omz=out.f[CV_MZ].data();
    double* __restrict__ oby=out.f[CV_BY].data();   double* __restrict__ obz=out.f[CV_BZ].data();
    double* __restrict__ oE=out.f[CV_E].data();     double* __restrict__ obx=out.f[CV_BX].data();
    double* __restrict__ opsi=out.f[CV_PSI].data();
    #pragma GCC ivdep
    for(int i=0;i<nx;++i){
        const HlldFlux F=hll_core(
            Sr[i],Smy[i],Smx[i],Smz[i],Sbx[i],Sbz[i],SE[i],Sby[i],Sps[i],
            Nr[i],Nmy[i],Nmx[i],Nmz[i],Nbx[i],Nbz[i],NE[i],Nby[i],Nps[i],
            gas.gamma,gas.gm1,ch);
        orho[i]=F.rho; omy[i]=F.mn; omx[i]=F.mt; omz[i]=F.mz;
        oby[i]=F.bn; obx[i]=F.bt; obz[i]=F.bz; oE[i]=F.E; opsi[i]=F.psi;
    }
}

template <MHDSolverType S>
static inline void x_flux_dispatch(const RowSoA& row, int nx, const MHDGasConstants& gas,
                                   double ch, FaceFluxSoA& out) {
    if constexpr (S == MHDSolverType::HLLD) {
        hlld_x_row_simd(row, nx, gas, ch, out);
    } else {
        static_assert(S == MHDSolverType::HLL, "unsupported MHD solver");
        hll_x_row_simd(row, nx, gas, ch, out);
    }
}

template <MHDSolverType S>
static inline void y_flux_dispatch(const RowSoA& south, const RowSoA& north,
                                   int nx, const MHDGasConstants& gas, double ch,
                                   FaceFluxSoA& out) {
    if constexpr (S == MHDSolverType::HLLD) {
        hlld_y_row_simd(south, north, nx, gas, ch, out);
    } else {
        static_assert(S == MHDSolverType::HLL, "unsupported MHD solver");
        hll_y_row_simd(south, north, nx, gas, ch, out);
    }
}

// Row update + two folded per-row passes (both mirror the GPU opt fused
// kernel, which folds the same work into its flux+update kernel):
//  - psi damping: Unew.psi picks up the Dedner exp(-ch*dt/c_r) factor here,
//    replacing the separate full-grid damp_psi sweep after the swap. Applying
//    the factor right after the flux update is the same two FP ops in the same
//    order, so the result is bit-identical.
//  - max signal speed: the row of Unew just written is still cache-hot, so the
//    next step's smax (same per-cell expression as
//    timestep_mhd::compute_max_signal_cpu; max reduction is order-exact) is
//    reduced here instead of by a separate full-grid sweep at the top of the
//    next step. psi is not part of the signal speed, so damping doesn't alter it.
static double update_row_from_flux_lines_soa(const MHDGrid2D& g, MHDGrid2D& Unew, int jj,
                       const FaceFluxSoA& fx,
                       const FaceFluxSoA& fyS,
                       const FaceFluxSoA& fyN,
                       double dtdx, double dtdy, int nx,
                       const MHDGasConstants& gas, double psi_damp) {
    const int ib = g.i_begin();
    const int stride = g.stride_x();
    const std::size_t kbase = static_cast<std::size_t>(jj) * stride + ib;

    const double* __restrict__ grho = g.rho_data().data();
    const double* __restrict__ gmx  = g.mx_data().data();
    const double* __restrict__ gmy  = g.my_data().data();
    const double* __restrict__ gmz  = g.mz_data().data();
    const double* __restrict__ gby  = g.by_data().data();
    const double* __restrict__ gbz  = g.bz_data().data();
    const double* __restrict__ gE   = g.E_data().data();
    const double* __restrict__ gbx  = g.bx_data().data();
    const double* __restrict__ gpsi = g.psi_data().data();
    double* __restrict__ nrho = Unew.rho_data().data();
    double* __restrict__ nmx  = Unew.mx_data().data();
    double* __restrict__ nmy  = Unew.my_data().data();
    double* __restrict__ nmz  = Unew.mz_data().data();
    double* __restrict__ nby  = Unew.by_data().data();
    double* __restrict__ nbz  = Unew.bz_data().data();
    double* __restrict__ nE   = Unew.E_data().data();
    double* __restrict__ nbx  = Unew.bx_data().data();
    double* __restrict__ npsi = Unew.psi_data().data();

    const double* __restrict__ xr=fx.f[CV_RHO].data(); const double* __restrict__ xmx=fx.f[CV_MX].data();
    const double* __restrict__ xmy=fx.f[CV_MY].data(); const double* __restrict__ xmz=fx.f[CV_MZ].data();
    const double* __restrict__ xby=fx.f[CV_BY].data(); const double* __restrict__ xbz=fx.f[CV_BZ].data();
    const double* __restrict__ xE=fx.f[CV_E].data();   const double* __restrict__ xbx=fx.f[CV_BX].data();
    const double* __restrict__ xps=fx.f[CV_PSI].data();
    const double* __restrict__ Sr=fyS.f[CV_RHO].data(); const double* __restrict__ Smx=fyS.f[CV_MX].data();
    const double* __restrict__ Smy=fyS.f[CV_MY].data(); const double* __restrict__ Smz=fyS.f[CV_MZ].data();
    const double* __restrict__ Sby=fyS.f[CV_BY].data(); const double* __restrict__ Sbz=fyS.f[CV_BZ].data();
    const double* __restrict__ SE=fyS.f[CV_E].data();   const double* __restrict__ Sbx=fyS.f[CV_BX].data();
    const double* __restrict__ Sps=fyS.f[CV_PSI].data();
    const double* __restrict__ Nr=fyN.f[CV_RHO].data(); const double* __restrict__ Nmx=fyN.f[CV_MX].data();
    const double* __restrict__ Nmy=fyN.f[CV_MY].data(); const double* __restrict__ Nmz=fyN.f[CV_MZ].data();
    const double* __restrict__ Nby=fyN.f[CV_BY].data(); const double* __restrict__ Nbz=fyN.f[CV_BZ].data();
    const double* __restrict__ NE=fyN.f[CV_E].data();   const double* __restrict__ Nbx=fyN.f[CV_BX].data();
    const double* __restrict__ Nps=fyN.f[CV_PSI].data();

    double smax = 0.0;
    #pragma GCC ivdep
    for (int i = 0; i < nx; ++i) {
        const std::size_t k = kbase + i;
        const int r = i + 1;
        nrho[k] = grho[k] - dtdx*(xr [r]-xr [i]) - dtdy*(Nr [i]-Sr [i]);
        nmx [k] = gmx [k] - dtdx*(xmx[r]-xmx[i]) - dtdy*(Nmx[i]-Smx[i]);
        nmy [k] = gmy [k] - dtdx*(xmy[r]-xmy[i]) - dtdy*(Nmy[i]-Smy[i]);
        nmz [k] = gmz [k] - dtdx*(xmz[r]-xmz[i]) - dtdy*(Nmz[i]-Smz[i]);
        nby [k] = gby [k] - dtdx*(xby[r]-xby[i]) - dtdy*(Nby[i]-Sby[i]);
        nbz [k] = gbz [k] - dtdx*(xbz[r]-xbz[i]) - dtdy*(Nbz[i]-Sbz[i]);
        nE  [k] = gE  [k] - dtdx*(xE [r]-xE [i]) - dtdy*(NE [i]-SE [i]);
        nbx [k] = gbx [k] - dtdx*(xbx[r]-xbx[i]) - dtdy*(Nbx[i]-Sbx[i]);
        npsi[k] = (gpsi[k] - dtdx*(xps[r]-xps[i]) - dtdy*(Nps[i]-Sps[i])) * psi_damp;
    }

    for (int i = 0; i < nx; ++i) {
        const std::size_t k = kbase + i;
        const double inv_rho = 1.0 / nrho[k];
        const double mmx = nmx[k], mmy = nmy[k], mmz = nmz[k];
        const double u = mmx * inv_rho;
        const double v = mmy * inv_rho;
        const double w = mmz * inv_rho;
        const double bbx = nbx[k], bby = nby[k], bbz = nbz[k];
        const double kin = 0.5 * (mmx*u + mmy*v + mmz*w);
        const double bsq = bbx*bbx + bby*bby + bbz*bbz;
        const double p   = gas.gm1 * (nE[k] - kin - 0.5*bsq);
        const double gp  = gas.gamma * p;
        const double s_x = gp + bsq;
        const double sx2 = s_x * s_x;
        const double half_s_inv_rho  = 0.5 * s_x * inv_rho;
        const double dx_ = sx2 - 4.0*gp*bbx*bbx;
        const double dx  = (dx_ > 0.0) ? std::sqrt(dx_) : 0.0;
        const double cfx2 = half_s_inv_rho + 0.5 * dx * inv_rho;
        const double cfx  = std::sqrt(cfx2 > 0.0 ? cfx2 : 0.0);
        const double dy_ = sx2 - 4.0*gp*bby*bby;
        const double dy  = (dy_ > 0.0) ? std::sqrt(dy_) : 0.0;
        const double cfy2 = half_s_inv_rho + 0.5 * dy * inv_rho;
        const double cfy  = std::sqrt(cfy2 > 0.0 ? cfy2 : 0.0);
        const double s = std::max(std::abs(u) + cfx, std::abs(v) + cfy);
        if (s > smax) smax = s;
    }
    return smax;
}

// Advances rows [row_lo, row_hi) of g -> Unew (psi damping included) and
// returns the max signal speed of the updated rows -- the caller feeds it back
// as the next step's smax/ch, mirroring the GPU opt loop in solver_gpu_mhd.cu.
// advance() sweeps the whole interior; the MPI solver also calls this directly
// on the middle rows while the y halo is in flight, then on the two ng-wide
// edge strips once it lands (rows < jb+ng / >= je-ng are the only ones whose
// 5-row update stencil reaches the y ghosts).
//
// OpenMP: the rows are split into one contiguous chunk per thread, each swept
// with a private Workspace. A chunk rebuilds the half-predicted row just below
// its first row (the same GPU-style duplicated block-edge work), so every
// y-face flux is computed from identical inputs no matter which chunk -- or
// row-range call -- owns it -> the result is byte-identical for ANY thread
// count and any row-range split, and the max reduction is order-exact.
// OMP_NUM_THREADS=1 (or building without -fopenmp) reproduces the serial sweep.
// Sweeps rows [r0, r1) with one private Workspace -- the serial row pipeline.
template <MHDSolverType S>
static double advance_chunk(MHDGrid2D& g, MHDGrid2D& Unew, int nx,
                            double rx, double ry, double dtdx, double dtdy,
                            const MHDGasConstants& gas, double ch, double psi_damp,
                            Workspace& ws, int r0, int r1) {
    build_half_pred_row(g, r0 - 1, rx, ry, gas, ch, ws.prev, ws.scratch);
    build_half_pred_row(g, r0,     rx, ry, gas, ch, ws.curr, ws.scratch);
    y_flux_dispatch<S>(ws.prev, ws.curr, nx, gas, ch, ws.fy_south);

    double smax = 0.0;
    for (int jj = r0; jj < r1; ++jj) {
        build_half_pred_row(g, jj + 1, rx, ry, gas, ch, ws.next, ws.scratch);
        x_flux_dispatch<S>(ws.curr, nx, gas, ch, ws.fx_face);
        y_flux_dispatch<S>(ws.curr, ws.next, nx, gas, ch, ws.fy_north);
        const double row_smax = update_row_from_flux_lines_soa(
            g, Unew, jj, ws.fx_face, ws.fy_south, ws.fy_north, dtdx, dtdy, nx,
            gas, psi_damp);
        if (row_smax > smax) smax = row_smax;
        swap_rows(ws.prev, ws.curr);
        swap_rows(ws.curr, ws.next);
        ws.fy_south.swap(ws.fy_north);
    }
    return smax;
}

template <MHDSolverType S>
double advance_rows(MHDGrid2D& g, MHDGrid2D& Unew, double dt, const MHDGasConstants& gas,
                    double ch, WorkspacePool& pool, int row_lo, int row_hi) {
    const int nx = g.nx();
    const double rx   = 0.5 * dt / g.dx();
    const double ry   = 0.5 * dt / g.dy();
    const double dtdx = dt / g.dx();
    const double dtdy = dt / g.dy();
    // Dedner et al. (2002) c_r-form parabolic damping (Millmore Cambridge MHD
    // lecture / PPT p.64): psi <- psi * exp(-dt * c_h / c_r), c_r = c_p^2/c_h
    // = 0.18. Keep in sync with the GPU update/advance paths, which fold
    // this same trailing multiply into their update kernels.
    constexpr double cr = 0.18;
    const double psi_damp = std::exp(-ch * dt / cr);

    const int nrows = row_hi - row_lo;
    if (nrows <= 0) return 0.0;
    // Every chunk duplicates two half-pred builds and one y-flux row at its
    // lower boundary, so don't hand a thread fewer than ~4 rows; small ranges
    // (e.g. the MPI edge strips, ng rows) skip the fork/join entirely. The
    // chunk layout never changes results (see above), only where time goes.
    constexpr int kMinRowsPerChunk = 4;
#ifdef _OPENMP
    const int nth = std::max(1, std::min(omp_get_max_threads(),
                                         nrows / kMinRowsPerChunk));
#else
    const int nth = 1;
#endif
    if (nth == 1)
        return advance_chunk<S>(g, Unew, nx, rx, ry, dtdx, dtdy, gas, ch,
                                psi_damp, pool.ws[0], row_lo, row_hi);

    double smax = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(max : smax)
    {
        const int tid = omp_get_thread_num();
        const int per = (nrows + nth - 1) / nth;
        const int r0  = row_lo + tid * per;
        const int r1  = std::min(row_hi, r0 + per);
        if (r0 < r1) {
            const double s = advance_chunk<S>(g, Unew, nx, rx, ry, dtdx, dtdy,
                                              gas, ch, psi_damp, pool.ws[tid],
                                              r0, r1);
            if (s > smax) smax = s;
        }
    }
#endif
    return smax;
}

template <MHDSolverType S>
double advance(MHDGrid2D& g, MHDGrid2D& Unew, double dt, const MHDGasConstants& gas,
               double ch, WorkspacePool& pool) {
    return advance_rows<S>(g, Unew, dt, gas, ch, pool, g.j_begin(), g.j_end());
}
}
