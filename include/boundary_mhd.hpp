#pragma once

#include "host_grid_mhd.hpp"

class DeviceMHDGrid2D;

// MHD CPU boundary fills. Pairs with Euler's boundary_euler.hpp. (GLM psi
// damping is folded into row_fused_mhd's row update on CPU, and lives in
// solver_gpu_mhd.cu / the opt fused kernel on GPU.)
namespace boundary_mhd {

void apply_periodic_local(MHDGrid2D& g);

// Periodic fill of the y (south/north) ghost layers only. Used together with
// apply_outflow_x_local for cases that are periodic in y but not in x.
void apply_periodic_y_local(MHDGrid2D& g);

// Zero-gradient (outflow / transmissive) fill of the x (west/east) ghost
// layers. west_edge / east_edge select which physical boundary to fill; an
// MPI rank passes false for an interior side whose ghosts come from a halo
// exchange instead. To reproduce the serial fill order, call this BEFORE the
// y-direction fill (apply_periodic_y_local), matching x-then-y ghost ordering.
void apply_outflow_x_local(MHDGrid2D& g, bool west_edge, bool east_edge);

// GPU boundary fills (defined in boundary_gpu_mhd.cu). apply_periodic_gpu is the
// fully periodic fill; apply_brio_wu_bc_gpu is outflow in x + periodic in y.
void apply_periodic_gpu(DeviceMHDGrid2D grid);
void apply_brio_wu_bc_gpu(DeviceMHDGrid2D grid);

}
