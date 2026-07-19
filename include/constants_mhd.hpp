#pragma once

#include <stdexcept>

#include "config_mhd.hpp"

// Ideal-gas constants for the MHD solver, mirroring Euler's GasConstants
// (constants_euler.hpp) but holding only the three quantities the MHD scheme
// actually uses: gamma (flux/wave speeds), gm1 = gamma-1 (consToPrim pressure),
// and inv_gm1 = 1/(gamma-1) (primToCons energy). Precomputing them once on the
// host and threading the struct -- instead of a raw `double gamma` -- matches
// Euler's pipeline and lets primToCons multiply by inv_gm1 rather than divide.
struct MHDGasConstants {
    double gamma = 5.0 / 3.0;
    double gm1 = 5.0 / 3.0 - 1.0;
    double inv_gm1 = 1.0 / (5.0 / 3.0 - 1.0);
};

inline MHDGasConstants make_mhd_gas_constants(double g) {
    if (g <= 1.0) {
        throw std::invalid_argument("MHDGasConstants requires gamma > 1.0");
    }
    MHDGasConstants gas;
    gas.gamma = g;
    gas.gm1 = g - 1.0;
    gas.inv_gm1 = 1.0 / gas.gm1;
    return gas;
}

inline MHDGasConstants make_mhd_gas_constants(const ConfigMHD& cfg) {
    return make_mhd_gas_constants(cfg.gamma);
}
