#include "io_euler.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

#include "host_grid_euler.hpp"
#include "constants_euler.hpp"
#include "euler.hpp"

namespace io {

void write_csv(const HostGrid2D& grid,
               const GasConstants& gas,
               const std::string& filename) {
    std::ofstream out(filename);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + filename);
    }

    out << std::setprecision(17);
    out << "i,j,x,y,rho,u,v,p,E\n";

    for (int j = grid.j_begin(); j < grid.j_end(); ++j) {
        for (int i = grid.i_begin(); i < grid.i_end(); ++i) {
            const double x = grid.x_center(i);
            const double y = grid.y_center(j);

            const Conserved U = grid.load(i, j);
            const Primitive W = euler::consToPrim(U, gas);

            out << i << ','
                << j << ','
                << x << ','
                << y << ','
                << W.rho << ','
                << W.u << ','
                << W.v << ','
                << W.p << ','
                << U.E << '\n';
        }
    }
}

}
