#pragma once

#include <algorithm>
#include <limits>

#include "config_mhd.hpp"
#include "constants_mhd.hpp"
#include "host_grid_mhd.hpp"

class DeviceMHDGrid2D;

namespace timestep_mhd {

double compute_max_signal_cpu(const MHDGrid2D& g, const MHDGasConstants& gas);

// GPU max-signal-speed reduction (defined in timestep_gpu_mhd.cu).
double compute_smax_gpu(DeviceMHDGrid2D grid, const MHDGasConstants& gas);

inline double compute_dt_from_max_signal(const MHDGrid2D& g, const ConfigMHD& cfg, double smax) {
    // Guard against a zero max signal speed (mirrors Euler's
    // compute_dt_from_max_signal). smax is always > 0 in practice (sound/Alfven
    // speeds are strictly positive), so this never triggers -- it is a defensive
    // no-op kept for parity with Euler.
    if (smax <= std::numeric_limits<double>::epsilon()) {
        return std::numeric_limits<double>::max();
    }
    return cfg.cfl * std::min(g.dx(), g.dy()) / smax;
}

inline double next_output_time(int next_output_idx, const ConfigMHD& cfg) {
    if (!cfg.enable_io || cfg.num_outputs <= 0 ||
        next_output_idx >= cfg.num_outputs || cfg.num_outputs == 1) {
        return cfg.t_end;
    }
    return static_cast<double>(next_output_idx) * cfg.t_end /
           static_cast<double>(cfg.num_outputs - 1);
}

inline double clip_dt_for_output(double dt, double t,
                                 const ConfigMHD& cfg, int next_output_idx) {
    dt = std::min(dt, cfg.t_end - t);
    if (cfg.enable_io && next_output_idx < cfg.num_outputs) {
        dt = std::min(dt, next_output_time(next_output_idx, cfg) - t);
    }
    return dt;
}

inline bool should_emit_output(double t, int next_output_idx, const ConfigMHD& cfg) {
    constexpr double tol = 1.0e-14;
    if (!cfg.enable_io || next_output_idx >= cfg.num_outputs) return false;
    return t >= next_output_time(next_output_idx, cfg) - tol;
}

}
