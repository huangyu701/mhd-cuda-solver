#pragma once

#include <stdexcept>

#include "config_euler.hpp"
#include "types.hpp"

struct GasConstants {
    double gamma = 1.4;
    double gm1 = 0.4;
    double gp1 = 2.4;
    double inv_gm1 = 2.5;
    double gm1_over_2g = 0.4 / (2.0 * 1.4);
    double gp1_over_2g = 2.4 / (2.0 * 1.4);
};

inline GasConstants make_gas_constants(double g) {
    if (g <= 1.0) {
        throw std::invalid_argument("GasConstants requires gamma > 1.0");
    }

    GasConstants gas;
    gas.gamma = g;
    gas.gm1 = g - 1.0;
    gas.gp1 = g + 1.0;
    gas.inv_gm1 = 1.0 / gas.gm1;
    gas.gm1_over_2g = gas.gm1 / (2.0 * g);
    gas.gp1_over_2g = gas.gp1 / (2.0 * g);
    return gas;
}

inline GasConstants make_gas_constants(const Config& cfg) {
    return make_gas_constants(cfg.gamma);
}
