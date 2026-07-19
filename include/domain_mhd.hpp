#pragma once

#include "config_mhd.hpp"

// MHD subdomain descriptor. Pairs with Euler's domain_euler.hpp (Subdomain2D):
// the serial run is the degenerate 1-rank decomposition, so serial and MPI build
// their grid + initial conditions through the same subdomain fields.
struct SubdomainMHD2D {
    int nx_global = 0;
    int ny_global = 0;
    int nx_local = 0;
    int ny_local = 0;
    int ng = 0;

    int i_offset = 0;
    int j_offset = 0;

    bool owns_xmin_boundary = true;
    bool owns_xmax_boundary = true;
    bool owns_ymin_boundary = true;
    bool owns_ymax_boundary = true;

    double x_min = 0.0;
    double x_max = 0.0;
    double y_min = 0.0;
    double y_max = 0.0;
    double dx = 0.0;
    double dy = 0.0;
};

inline SubdomainMHD2D make_serial_subdomain(const ConfigMHD& cfg) {
    SubdomainMHD2D sub;
    sub.nx_global = cfg.nx;
    sub.ny_global = cfg.ny;
    sub.nx_local = cfg.nx;
    sub.ny_local = cfg.ny;
    sub.ng = cfg.ng;
    sub.i_offset = 0;
    sub.j_offset = 0;
    sub.owns_xmin_boundary = true;
    sub.owns_xmax_boundary = true;
    sub.owns_ymin_boundary = true;
    sub.owns_ymax_boundary = true;
    sub.x_min = cfg.x_min;
    sub.x_max = cfg.x_max;
    sub.y_min = cfg.y_min;
    sub.y_max = cfg.y_max;
    sub.dx = (cfg.x_max - cfg.x_min) / static_cast<double>(cfg.nx);
    sub.dy = (cfg.y_max - cfg.y_min) / static_cast<double>(cfg.ny);
    return sub;
}
