#pragma once

#include "domain_mhd.hpp"
#include "host_grid_mhd.hpp"

class DeviceMHDGrid2D;

// MHD initial conditions. Pairs with Euler's cases_euler.hpp: only the
// dispatchers are public; the per-case fills (CPU init_* and GPU launchers) are
// file-local in cases_cpu_mhd.cpp / cases_gpu_mhd.cu, selected by cfg.case_type.
namespace cases_mhd {

// CPU dispatcher: fills only the subdomain owned by this rank (serial = the
// degenerate 1-rank subdomain); the global origin + spacing come from cfg.
void initialize_cpu(MHDGrid2D& g, const ConfigMHD& cfg, const SubdomainMHD2D& sub);
void initialize_cpu(MHDGrid2D& g, const ConfigMHD& cfg);

// GPU dispatcher: launches the per-case kernel that fills the whole device grid.
void initialize_gpu(DeviceMHDGrid2D grid, const ConfigMHD& cfg);

}
