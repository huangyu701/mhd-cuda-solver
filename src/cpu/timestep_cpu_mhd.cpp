#include "timestep_mhd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace timestep_mhd {

// Hand-written SoA copy of mhd::maxSignalSpeed (mhd.hpp): same fast-
// magnetosonic formula, but reads the component arrays directly and avoids
// constructing an MHDCons per cell. Keep this in sync with the canonical helper.
double compute_max_signal_cpu(const MHDGrid2D& g, const MHDGasConstants& gas) {
    const int stride = g.stride_x();
    const double* __restrict__ rho = g.rho_data().data();
    const double* __restrict__ mx  = g.mx_data().data();
    const double* __restrict__ my  = g.my_data().data();
    const double* __restrict__ mz  = g.mz_data().data();
    const double* __restrict__ by  = g.by_data().data();
    const double* __restrict__ bz  = g.bz_data().data();
    const double* __restrict__ E   = g.E_data().data();
    const double* __restrict__ bx  = g.bx_data().data();
    double smax = 0.0;
    for (int j = g.j_begin(); j < g.j_end(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            const std::size_t k = row + i;
            const double inv_rho = 1.0 / rho[k];
            const double mmx = mx[k], mmy = my[k], mmz = mz[k];
            const double u = mmx * inv_rho;
            const double v = mmy * inv_rho;
            const double w = mmz * inv_rho;
            const double bbx = bx[k], bby = by[k], bbz = bz[k];
            const double kin = 0.5 * (mmx*u + mmy*v + mmz*w);
            const double bsq = bbx*bbx + bby*bby + bbz*bbz;
            const double p   = gas.gm1 * (E[k] - kin - 0.5*bsq);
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
    }
    return smax;
}

}
