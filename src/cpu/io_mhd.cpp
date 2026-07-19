#include "io_mhd.hpp"

#include "host_grid_mhd.hpp"
#include "mhd.hpp"

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace io_mhd {

void write_csv(const MHDGrid2D& grid,
               const MHDGasConstants& gas,
               const std::string& filename) {
    std::ofstream out(filename);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + filename);
    }

    out << std::setprecision(17);
    out << "i,j,x,y,rho,u,v,w,p,bx,by,bz,psi\n";

    const int ib = grid.i_begin();
    const int jb = grid.j_begin();
    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            const int gi = ib + i;
            const int gj = jb + j;
            const std::size_t s = grid.flat_index(gi, gj);
            MHDCons U;
            U.rho = grid.rho_data()[s];
            U.mx  = grid.mx_data()[s];
            U.my  = grid.my_data()[s];
            U.mz  = grid.mz_data()[s];
            U.E   = grid.E_data()[s];
            U.bx  = grid.bx_data()[s];
            U.by  = grid.by_data()[s];
            U.bz  = grid.bz_data()[s];
            U.psi = grid.psi_data()[s];

            const auto W = mhd::consToPrim(U, gas);
            out << i << ',' << j << ','
                << grid.x_center(gi) << ',' << grid.y_center(gj) << ','
                << W.rho << ',' << W.u << ',' << W.v << ',' << W.w << ','
                << W.p << ',' << W.bx << ',' << W.by << ',' << W.bz << ','
                << W.psi << '\n';
        }
    }
}

}
