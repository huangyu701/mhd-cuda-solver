#pragma once

#include "config_euler.hpp"

namespace solver {

int run_cpu(const Config& cfg);
int run_gpu(const Config& cfg);
int run_mpi(const Config& cfg);

}
