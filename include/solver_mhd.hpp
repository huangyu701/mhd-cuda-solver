#pragma once

#include "config_mhd.hpp"

namespace solver_mhd {

int run_cpu(const ConfigMHD& cfg);
int run_gpu(const ConfigMHD& cfg);
int run_mpi(const ConfigMHD& cfg);

}
