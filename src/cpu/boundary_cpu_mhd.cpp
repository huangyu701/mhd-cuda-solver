#include "boundary_mhd.hpp"

#include "mhd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace boundary_mhd {

enum : int { CV_RHO=0, CV_MX=1, CV_MY=2, CV_MZ=3, CV_E=4, CV_BX=5, CV_BY=6, CV_BZ=7, CV_PSI=8 };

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

void apply_periodic_local(MHDGrid2D& g) {
    const int ng = g.ng();
    const int nx = g.nx();
    const int ny = g.ny();
    const int stride = g.stride_x();
    const int tny = ny + 2*ng;
    const int tnx = nx + 2*ng;
    for (int v = 0; v < NVARS; ++v) {
        double* __restrict__ a = grid_var_mut(g, v);
        for (int j = 0; j < tny; ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int k = 0; k < ng; ++k) {
                a[row + k]            = a[row + (ng + nx - ng + k)];
                a[row + (ng + nx + k)] = a[row + (ng + k)];
            }
        }
        for (int i = 0; i < tnx; ++i) {
            for (int k = 0; k < ng; ++k) {
                a[static_cast<std::size_t>(k)             * stride + i] =
                    a[static_cast<std::size_t>(ng + ny - ng + k) * stride + i];
                a[static_cast<std::size_t>(ng + ny + k)   * stride + i] =
                    a[static_cast<std::size_t>(ng + k)         * stride + i];
            }
        }
    }
}

void apply_periodic_y_local(MHDGrid2D& g) {
    const int ng = g.ng();
    const int nx = g.nx();
    const int ny = g.ny();
    const int stride = g.stride_x();
    const int tnx = nx + 2*ng;
    for (int v = 0; v < NVARS; ++v) {
        double* __restrict__ a = grid_var_mut(g, v);
        for (int i = 0; i < tnx; ++i) {
            for (int k = 0; k < ng; ++k) {
                a[static_cast<std::size_t>(k)             * stride + i] =
                    a[static_cast<std::size_t>(ng + ny - ng + k) * stride + i];
                a[static_cast<std::size_t>(ng + ny + k)   * stride + i] =
                    a[static_cast<std::size_t>(ng + k)         * stride + i];
            }
        }
    }
}

void apply_outflow_x_local(MHDGrid2D& g, bool west_edge, bool east_edge) {
    const int ng = g.ng();
    const int nx = g.nx();
    const int ny = g.ny();
    const int stride = g.stride_x();
    const int tny = ny + 2*ng;
    const int ib = ng;          // first interior column
    const int ie = ng + nx;     // one past last interior column
    for (int v = 0; v < NVARS; ++v) {
        double* __restrict__ a = grid_var_mut(g, v);
        for (int j = 0; j < tny; ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            if (west_edge) {
                const double bv = a[row + ib];
                for (int k = 0; k < ng; ++k) a[row + k] = bv;
            }
            if (east_edge) {
                const double bv = a[row + (ie - 1)];
                for (int k = 0; k < ng; ++k) a[row + (ie + k)] = bv;
            }
        }
    }
}

}
