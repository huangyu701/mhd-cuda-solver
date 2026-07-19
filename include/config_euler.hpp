#pragma once

#include "types_euler.hpp"

enum class Backend { CPU, GPU };
enum class GPUAdvanceMode { Separate, Fused };

struct Config {
    Backend backend = Backend::CPU;
    GPUAdvanceMode gpu_advance = GPUAdvanceMode::Fused;

    bool gpu_lifetime_opt = false;
    bool gpu_prim_cache   = false;

    int nx = 500;
    int ny = 197;
    int ng = 2;

    double x_min = 0.0;
    double x_max = 0.225;
    double y_min = 0.0;
    double y_max = 0.089;

    double gamma = 1.4;
    double cfl = 0.45;
    double t_end = 0.0011741;

    SolverType solver = SolverType::HLLC;
    CaseType case_type = CaseType::ShockBubble;

    bool enable_io = false;
    int num_outputs = 2;
    bool print_progress = false;
    int max_steps = -1;
    int mpi_px = 0;
    int mpi_py = 0;

    double shock_mach = 1.22;
    double rho_air = 1.29;
    double rho_he = 0.214;
    double p_atm = 101325.0;
    double bubble_radius = 0.025;
    double bubble_x = 0.035;
    double bubble_y = 0.0445;
    double shock_x = 0.005;
};

inline void apply_case_defaults(Config& cfg) {
    switch (cfg.case_type) {
        case CaseType::ShockBubble:
            cfg.x_min = 0.0;
            cfg.x_max = 0.225;
            cfg.y_min = 0.0;
            cfg.y_max = 0.089;
            cfg.nx = 500;
            cfg.ny = 197;
            cfg.t_end = 0.0011741;
            cfg.cfl = 0.45;
            break;
        case CaseType::Riemann2D:

            cfg.x_min = 0.0;
            cfg.x_max = 1.0;
            cfg.y_min = 0.0;
            cfg.y_max = 1.0;
            cfg.nx = 400;
            cfg.ny = 400;
            cfg.t_end = 0.25;
            cfg.cfl = 0.45;
            break;
    }
}
