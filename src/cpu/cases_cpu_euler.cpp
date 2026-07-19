#include "cases_euler.hpp"

#include <cmath>
#include <stdexcept>

#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "domain_euler.hpp"
#include "euler.hpp"
#include "host_grid_euler.hpp"
#include "types_euler.hpp"

namespace cases {
namespace {

void init_shock_bubble(HostGrid2D& grid,
                           const Config& cfg,
                           const GasConstants& gas) {
    const double gamma_p1 = gas.gp1;
    const double gamma_m1 = gas.gm1;

    const double Mach = cfg.shock_mach;
    const double rho_air = cfg.rho_air;
    const double rho_he = cfg.rho_he;
    const double p_atm = cfg.p_atm;

    const double bubble_radius = cfg.bubble_radius;
    const double bubble_x = cfg.bubble_x;
    const double bubble_y = cfg.bubble_y;
    const double shock_x = cfg.shock_x;

    const double c_air = std::sqrt(gas.gamma * p_atm / rho_air);
    const double M2 = Mach * Mach;
    const double rho_ps = rho_air * (gamma_p1 * M2) / (gamma_m1 * M2 + 2.0);
    const double p_ps = p_atm * (1.0 + 2.0 * gas.gamma / gamma_p1 * (M2 - 1.0));
    const double u_ps = (2.0 * c_air / gamma_p1) * (Mach - 1.0 / Mach);

    for (int j = 0; j < grid.total_ny(); ++j) {
        for (int i = 0; i < grid.total_nx(); ++i) {
            const double x = grid.x_center(i);
            const double y = grid.y_center(j);

            double rho = (x < shock_x) ? rho_ps : rho_air;
            double u = (x < shock_x) ? u_ps : 0.0;
            double v = 0.0;
            double p = (x < shock_x) ? p_ps : p_atm;

            const double dx = x - bubble_x;
            const double dy = y - bubble_y;
            const double r2 = dx * dx + dy * dy;
            if (r2 < bubble_radius * bubble_radius) {
                rho = rho_he;
            }

            grid.store(i, j, euler::primToCons(Primitive(rho, u, v, p), gas));
        }
    }
}

void init_riemann2d(HostGrid2D& grid,
                         const Config& cfg,
                         const GasConstants& gas) {
    const double xm = 0.5 * (cfg.x_min + cfg.x_max);
    const double ym = 0.5 * (cfg.y_min + cfg.y_max);

    const Primitive Q1(0.5313, 0.0,    0.0,    0.4);
    const Primitive Q2(1.0,    0.7276, 0.0,    1.0);
    const Primitive Q3(0.8,    0.0,    0.0,    1.0);
    const Primitive Q4(1.0,    0.0,    0.7276, 1.0);

    for (int j = 0; j < grid.total_ny(); ++j) {
        for (int i = 0; i < grid.total_nx(); ++i) {
            const double x = grid.x_center(i);
            const double y = grid.y_center(j);

            Primitive W;
            if (x >= xm && y >= ym) {
                W = Q1;
            } else if (x < xm && y >= ym) {
                W = Q2;
            } else if (x < xm && y < ym) {
                W = Q3;
            } else {
                W = Q4;
            }

            grid.store(i, j, euler::primToCons(W, gas));
        }
    }
}

}

void initialize_cpu(HostGrid2D& grid,
                    const Config& cfg,
                    const GasConstants& gas,
                    const Subdomain2D& subdomain) {
    if (subdomain.nx_local != grid.nx() || subdomain.ny_local != grid.ny()) {
        throw std::runtime_error("Subdomain size does not match HostGrid2D layout.");
    }

    switch (cfg.case_type) {
        case CaseType::ShockBubble:
            init_shock_bubble(grid, cfg, gas);
            break;
        case CaseType::Riemann2D:
            init_riemann2d(grid, cfg, gas);
            break;
        default:
            throw std::runtime_error("Unsupported case type.");
    }
}

void initialize_cpu(HostGrid2D& grid,
                    const Config& cfg,
                    const GasConstants& gas) {
    initialize_cpu(grid, cfg, gas, make_serial_subdomain(cfg));
}

}
