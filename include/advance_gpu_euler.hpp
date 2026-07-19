#pragma once

#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "device_grid_euler.hpp"

namespace advance_gpu {

enum class KernelVariant { NoLifetimeOpt, LifetimeOpt };

enum class PrimitiveStrategy { Recompute, Cache };

double advance_gpu_step(DeviceGrid2D grid,
                        DeviceGrid2D Unew,
                        double dt,
                        const Config& cfg,
                        const GasConstants& gas,
                        KernelVariant variant,
                        PrimitiveStrategy strategy);

}
