#pragma once

#include <algorithm>

#include "config_euler.hpp"

class HostGrid2D;
class DeviceGrid2D;
struct GasConstants;

namespace timestep {

double compute_max_signal_cpu(const HostGrid2D& grid,
                              const GasConstants& gas);

double compute_dt_from_max_signal(const HostGrid2D& grid,
                                  const Config& cfg,
                                  double max_signal_speed);

double compute_dt_gpu(DeviceGrid2D grid,
                      const Config& cfg,
                      const GasConstants& gas);

inline double next_output_time(int next_output_idx, const Config& cfg) {
    if (!cfg.enable_io || cfg.num_outputs <= 0 ||
        next_output_idx >= cfg.num_outputs || cfg.num_outputs == 1) {
        return cfg.t_end;
    }
    return static_cast<double>(next_output_idx) * cfg.t_end /
           static_cast<double>(cfg.num_outputs - 1);
}

inline double clip_dt_for_output(double dt, double t,
                                 const Config& cfg, int next_output_idx) {
    dt = std::min(dt, cfg.t_end - t);
    if (cfg.enable_io && next_output_idx < cfg.num_outputs) {
        dt = std::min(dt, next_output_time(next_output_idx, cfg) - t);
    }
    return dt;
}

inline bool should_emit_output(double t, int next_output_idx, const Config& cfg) {
    constexpr double tol = 1.0e-14;
    if (!cfg.enable_io || next_output_idx >= cfg.num_outputs) return false;
    return t >= next_output_time(next_output_idx, cfg) - tol;
}

}
