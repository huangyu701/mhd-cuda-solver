#pragma once

#include "types_mhd.hpp"  // MHDSolverType (single shared definition)

enum class MHDBackend { CPU, GPU };
enum class MHDGPUAdvanceMode { Separate, Fused, Opt };
enum class MHDCaseType { OrszagTang, BrioWu, Rotor };

struct ConfigMHD {
    MHDBackend backend = MHDBackend::CPU;
    MHDGPUAdvanceMode gpu_advance = MHDGPUAdvanceMode::Fused;

    int nx = 256;
    int ny = 256;
    int ng = 2;

    double x_min = 0.0;
    double x_max = 2.0 * 3.14159265358979323846;
    double y_min = 0.0;
    double y_max = 2.0 * 3.14159265358979323846;

    double gamma = 5.0 / 3.0;
    double cfl = 0.45;
    double t_end = 3.14159265358979323846;

    MHDSolverType solver = MHDSolverType::HLLD;
    MHDCaseType case_type = MHDCaseType::OrszagTang;

    bool enable_io = false;
    int num_outputs = 2;
    bool print_progress = false;
    bool gpu_lifetime_opt = false;
    bool gpu_prim_cache = false;
    int max_steps = -1;
    int mpi_px = 0;
    int mpi_py = 0;
};

inline void apply_case_defaults(ConfigMHD& cfg) {
    constexpr double pi = 3.14159265358979323846;
    switch (cfg.case_type) {
        case MHDCaseType::BrioWu:
            cfg.x_min = 0.0;
            cfg.x_max = 1.0;
            cfg.y_min = 0.0;
            cfg.y_max = 1.0;
            cfg.gamma = 2.0;
            cfg.ny = 1;
            cfg.t_end = 0.1;
            cfg.cfl = 0.45;
            break;
        case MHDCaseType::Rotor:
            cfg.x_min = 0.0;
            cfg.x_max = 1.0;
            cfg.y_min = 0.0;
            cfg.y_max = 1.0;
            cfg.gamma = 1.4;
            cfg.t_end = 0.15;
            cfg.cfl = 0.4;   // Mignone et al. (2010) 2D Courant number
            break;
        case MHDCaseType::OrszagTang:
            cfg.x_min = 0.0;
            cfg.x_max = 2.0 * pi;
            cfg.y_min = 0.0;
            cfg.y_max = 2.0 * pi;
            cfg.gamma = 5.0 / 3.0;
            cfg.nx = 256;
            cfg.ny = 256;
            cfg.t_end = 2.0 * pi;  // Mignone (2010) t=1 on [0,1]^2 (2pi scaling); central magnetic island
            cfg.cfl = 0.4;         // Mignone (2010) Courant number for 2D computations
            break;
    }
}
