#include "boundary_euler.hpp"

#include "domain_euler.hpp"
#include "host_grid_euler.hpp"

namespace boundary {

void apply_physical_boundary_x_cpu(HostGrid2D& grid,
                                   const Subdomain2D& subdomain) {
    const int ng = grid.ng();
    const int total_x = grid.total_nx();
    const int total_y = grid.total_ny();
    const int srcL = grid.i_begin();
    const int srcR = grid.i_end() - 1;

    if (subdomain.owns_xmin_boundary) {
        for (int g = 0; g < ng; ++g) {
            for (int j = 0; j < total_y; ++j) {
                grid.rho(g, j)  = grid.rho(srcL, j);
                grid.rhou(g, j) = grid.rhou(srcL, j);
                grid.rhov(g, j) = grid.rhov(srcL, j);
                grid.E(g, j)    = grid.E(srcL, j);
            }
        }
    }

    if (subdomain.owns_xmax_boundary) {
        for (int g = 0; g < ng; ++g) {
            const int dst = total_x - 1 - g;
            for (int j = 0; j < total_y; ++j) {
                grid.rho(dst, j)  = grid.rho(srcR, j);
                grid.rhou(dst, j) = grid.rhou(srcR, j);
                grid.rhov(dst, j) = grid.rhov(srcR, j);
                grid.E(dst, j)    = grid.E(srcR, j);
            }
        }
    }
}

void apply_physical_boundary_y_cpu(HostGrid2D& grid,
                                   const Subdomain2D& subdomain) {
    const int ng = grid.ng();
    const int total_y = grid.total_ny();
    const int total_x = grid.total_nx();
    const int srcD = grid.j_begin();
    const int srcU = grid.j_end() - 1;

    if (subdomain.owns_ymin_boundary) {
        for (int g = 0; g < ng; ++g) {
            for (int i = 0; i < total_x; ++i) {
                grid.rho(i, g)  = grid.rho(i, srcD);
                grid.rhou(i, g) = grid.rhou(i, srcD);
                grid.rhov(i, g) = grid.rhov(i, srcD);
                grid.E(i, g)    = grid.E(i, srcD);
            }
        }
    }

    if (subdomain.owns_ymax_boundary) {
        for (int g = 0; g < ng; ++g) {
            const int dst = total_y - 1 - g;
            for (int i = 0; i < total_x; ++i) {
                grid.rho(i, dst)  = grid.rho(i, srcU);
                grid.rhou(i, dst) = grid.rhou(i, srcU);
                grid.rhov(i, dst) = grid.rhov(i, srcU);
                grid.E(i, dst)    = grid.E(i, srcU);
            }
        }
    }
}

void apply_physical_boundary_cpu(HostGrid2D& grid,
                                 const Subdomain2D& subdomain) {
    apply_physical_boundary_x_cpu(grid, subdomain);
    apply_physical_boundary_y_cpu(grid, subdomain);
}

}
