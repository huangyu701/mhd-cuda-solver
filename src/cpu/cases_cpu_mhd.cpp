#include "cases_mhd.hpp"

#include "mhd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace cases_mhd {

static void init_orszag_tang(MHDGrid2D& g, const MHDGasConstants& gas,
                      double x_min_g, double y_min_g,
                      double dx_g, double dy_g,
                      int i_offset, int j_offset) {
    const double rho0 = gas.gamma * gas.gamma, p0 = gas.gamma;
    const int stride = g.stride_x();
    double* rho = g.rho_data().data();
    double* mx  = g.mx_data().data();
    double* my  = g.my_data().data();
    double* mz  = g.mz_data().data();
    double* by  = g.by_data().data();
    double* bz  = g.bz_data().data();
    double* E   = g.E_data().data();
    double* bx  = g.bx_data().data();
    double* psi = g.psi_data().data();
    for (int j = g.j_begin(); j < g.j_end(); ++j) {
        const int j_glob = (j - g.ng()) + j_offset;
        const double y = y_min_g + (j_glob + 0.5) * dy_g;
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            const int i_glob = (i - g.ng()) + i_offset;
            const double x = x_min_g + (i_glob + 0.5) * dx_g;
            const double u = -std::sin(y);
            const double v =  std::sin(x);
            const double w =  0.0;
            const double bbx = -std::sin(y);
            const double bby =  std::sin(2.0 * x);
            const double bbz =  0.0;
            const double kin = 0.5 * rho0 * (u*u + v*v + w*w);
            const double mag = 0.5 * (bbx*bbx + bby*bby + bbz*bbz);
            const std::size_t k = static_cast<std::size_t>(j) * stride + i;
            rho[k] = rho0;
            mx[k]  = rho0 * u;
            my[k]  = rho0 * v;
            mz[k]  = rho0 * w;
            by[k]  = bby;
            bz[k]  = bbz;
            E[k]   = p0 * gas.inv_gm1 + kin + mag;
            bx[k]  = bbx;
            psi[k] = 0.0;
        }
    }
}

// MHD rotor (Toth 2000); CPU mirror of init_rotor_kernel. gamma=1.4.
static void init_rotor(MHDGrid2D& g, const MHDGasConstants& gas,
                double x_min_g, double y_min_g,
                double dx_g, double dy_g,
                int i_offset, int j_offset) {
    constexpr double xc = 0.5, yc = 0.5, r0 = 0.1, r1 = 0.115;
    constexpr double v0 = 2.0, p0 = 1.0, rho_in = 10.0;
    const double Bx0 = 5.0 / std::sqrt(4.0 * M_PI);
    const int stride = g.stride_x();
    double* rho = g.rho_data().data();
    double* mx  = g.mx_data().data();
    double* my  = g.my_data().data();
    double* mz  = g.mz_data().data();
    double* by  = g.by_data().data();
    double* bz  = g.bz_data().data();
    double* E   = g.E_data().data();
    double* bx  = g.bx_data().data();
    double* psi = g.psi_data().data();
    for (int j = g.j_begin(); j < g.j_end(); ++j) {
        const int j_glob = (j - g.ng()) + j_offset;
        const double y = y_min_g + (j_glob + 0.5) * dy_g;
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            const int i_glob = (i - g.ng()) + i_offset;
            const double x = x_min_g + (i_glob + 0.5) * dx_g;
            const double ddx = x - xc, ddy = y - yc;
            const double r = std::sqrt(ddx*ddx + ddy*ddy);
            double rho0, u, v;
            if (r <= r0) {
                rho0 = rho_in; u = -v0 * ddy / r0; v = v0 * ddx / r0;
            } else if (r < r1) {
                const double f = (r1 - r) / (r1 - r0);
                rho0 = 1.0 + 9.0 * f; u = -f * v0 * ddy / r; v = f * v0 * ddx / r;
            } else {
                rho0 = 1.0; u = 0.0; v = 0.0;
            }
            const double kin = 0.5 * rho0 * (u*u + v*v);
            const double mag = 0.5 * (Bx0 * Bx0);
            const std::size_t k = static_cast<std::size_t>(j) * stride + i;
            rho[k] = rho0;
            mx[k]  = rho0 * u; my[k] = rho0 * v; mz[k] = 0.0;
            by[k]  = 0.0; bz[k] = 0.0;
            E[k]   = p0 * gas.inv_gm1 + kin + mag;
            bx[k]  = Bx0;
            psi[k] = 0.0;
        }
    }
}

static void init_brio_wu(MHDGrid2D& g, const MHDGasConstants& gas,
                  double x_min_g, double dx_g, int i_offset) {
    constexpr double x_disc = 0.5;
    constexpr double Bx = 0.75;
    constexpr double rhoL = 1.0,   pL = 1.0, ByL =  1.0;
    constexpr double rhoR = 0.125, pR = 0.1, ByR = -1.0;
    const int stride = g.stride_x();
    double* rho = g.rho_data().data();
    double* mx  = g.mx_data().data();
    double* my  = g.my_data().data();
    double* mz  = g.mz_data().data();
    double* by  = g.by_data().data();
    double* bz  = g.bz_data().data();
    double* E   = g.E_data().data();
    double* bx  = g.bx_data().data();
    double* psi = g.psi_data().data();
    for (int j = g.j_begin(); j < g.j_end(); ++j) {
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            const int i_glob = (i - g.ng()) + i_offset;
            const double x = x_min_g + (i_glob + 0.5) * dx_g;
            const bool left = x < x_disc;
            const double rho0 = left ? rhoL : rhoR;
            const double p0   = left ? pL   : pR;
            const double bby  = left ? ByL  : ByR;
            const double mag = 0.5 * (Bx*Bx + bby*bby);
            const std::size_t k = static_cast<std::size_t>(j) * stride + i;
            rho[k] = rho0;
            mx[k]  = 0.0;
            my[k]  = 0.0;
            mz[k]  = 0.0;
            by[k]  = bby;
            bz[k]  = 0.0;
            E[k]   = p0 * gas.inv_gm1 + mag;  // velocities are zero -> no kinetic term
            bx[k]  = Bx;
            psi[k] = 0.0;
        }
    }
}

void initialize_cpu(MHDGrid2D& g, const ConfigMHD& cfg, const SubdomainMHD2D& sub) {
    const double dx = sub.dx;
    const double dy = sub.dy;
    const MHDGasConstants gas = make_mhd_gas_constants(cfg.gamma);
    switch (cfg.case_type) {
        case MHDCaseType::BrioWu:
            init_brio_wu(g, gas, cfg.x_min, dx, sub.i_offset);
            break;
        case MHDCaseType::Rotor:
            init_rotor(g, gas, cfg.x_min, cfg.y_min, dx, dy, sub.i_offset, sub.j_offset);
            break;
        case MHDCaseType::OrszagTang:
            init_orszag_tang(g, gas, cfg.x_min, cfg.y_min, dx, dy, sub.i_offset, sub.j_offset);
            break;
    }
}

void initialize_cpu(MHDGrid2D& g, const ConfigMHD& cfg) {
    initialize_cpu(g, cfg, make_serial_subdomain(cfg));
}

}
