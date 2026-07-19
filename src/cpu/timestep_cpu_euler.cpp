#include "timestep_euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "euler.hpp"
#include "host_grid_euler.hpp"

namespace timestep {

double compute_max_signal_cpu(const HostGrid2D& grid,
                              const GasConstants& gas) {
    double amax = 0.0;

    const int jb = grid.j_begin();
    const int je = grid.j_end();
    const int ib = grid.i_begin();
    const int ie = grid.i_end();
    const int nx_tot = grid.total_nx();

    const double* __restrict__ prho  = grid.rho_data().data();
    const double* __restrict__ prhou = grid.rhou_data().data();
    const double* __restrict__ prhov = grid.rhov_data().data();
    const double* __restrict__ pE    = grid.E_data().data();

    const double gamma = gas.gamma;
    const double gm1   = gas.gm1;

    for (int j = jb; j < je; ++j) {
        for (int i = ib; i < ie; ++i) {
            const std::size_t k =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_tot)
              + static_cast<std::size_t>(i);

            const double rho  = prho[k];
            const double rhou = prhou[k];
            const double rhov = prhov[k];
            const double E    = pE[k];

            const double inv_rho = 1.0 / rho;
            const double u = rhou * inv_rho;
            const double v = rhov * inv_rho;
            const double kinetic = 0.5 * rho * (u * u + v * v);
            const double p = gm1 * (E - kinetic);
            const double speed = std::sqrt(u * u + v * v)
                               + std::sqrt(gamma * p / rho);

            if (speed > amax) amax = speed;
        }
    }

    return amax;
}

double compute_dt_from_max_signal(const HostGrid2D& grid,
                                  const Config& cfg,
                                  double max_signal_speed) {
    if (max_signal_speed <= std::numeric_limits<double>::epsilon()) {
        return std::numeric_limits<double>::max();
    }

    return cfg.cfl * std::min(grid.dx(), grid.dy()) / max_signal_speed;
}

}
