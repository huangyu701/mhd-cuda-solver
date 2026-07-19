#include "boundary_mhd.hpp"

#include "cuda_check.hpp"
#include "device_grid_mhd.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace {

__device__ __forceinline__ void copy_cell(DeviceMHDGrid2D& g,
                                          int di, int dj, int si, int sj) {
    const std::size_t kd = g.flat_index(di, dj);
    const std::size_t ks = g.flat_index(si, sj);
    g.rho_[kd] = g.rho_[ks]; g.mx_[kd] = g.mx_[ks]; g.my_[kd] = g.my_[ks];
    g.mz_[kd]  = g.mz_[ks];  g.by_[kd] = g.by_[ks]; g.bz_[kd] = g.bz_[ks];
    g.E_[kd]   = g.E_[ks];   g.bx_[kd] = g.bx_[ks]; g.psi_[kd] = g.psi_[ks];
}

__global__ void apply_periodic_x_kernel(DeviceMHDGrid2D grid) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= grid.total_ny()) return;
    const int ng = grid.ng();
    const int nx = grid.nx();
    for (int g = 0; g < ng; ++g) {
        copy_cell(grid, g,               j, ng + nx - ng + g, j);
        copy_cell(grid, ng + nx + g,     j, ng + g,           j);
    }
}

__global__ void apply_periodic_y_kernel(DeviceMHDGrid2D grid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= grid.total_nx()) return;
    const int ng = grid.ng();
    const int ny = grid.ny();
    for (int g = 0; g < ng; ++g) {
        copy_cell(grid, i, g,               i, ng + ny - ng + g);
        copy_cell(grid, i, ng + ny + g,     i, ng + g);
    }
}

// Zero-gradient (outflow) fill of the west/east x ghost layers: each ghost
// column copies the nearest interior column at the same row.
__global__ void apply_outflow_x_kernel(DeviceMHDGrid2D grid) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= grid.total_ny()) return;
    const int ng = grid.ng();
    const int nx = grid.nx();
    const int ib = ng;          // first interior column
    const int ie = ng + nx;     // one past last interior column
    for (int g = 0; g < ng; ++g) {
        copy_cell(grid, g,          j, ib,     j);  // west ghosts <- first interior
        copy_cell(grid, ie + g,     j, ie - 1, j);  // east ghosts <- last interior
    }
}

}

namespace boundary_mhd {

void apply_periodic_gpu(DeviceMHDGrid2D grid) {
    if (!grid.valid())
        throw std::invalid_argument("apply_periodic_gpu: invalid DeviceMHDGrid2D");

    constexpr int threads = 256;

    const int bx = (grid.total_ny() + threads - 1) / threads;
    apply_periodic_x_kernel<<<bx, threads>>>(grid);
    check_cuda(cudaGetLastError(), "launch apply_periodic_x_kernel");

    const int by = (grid.total_nx() + threads - 1) / threads;
    apply_periodic_y_kernel<<<by, threads>>>(grid);
    check_cuda(cudaGetLastError(), "launch apply_periodic_y_kernel");
}

// Brio-Wu shock tube: outflow in x, periodic in y. Fill x ghosts first, then y
// (matching the x-then-y order of the serial/MPI host fill).
void apply_brio_wu_bc_gpu(DeviceMHDGrid2D grid) {
    if (!grid.valid())
        throw std::invalid_argument("apply_brio_wu_bc_gpu: invalid DeviceMHDGrid2D");

    constexpr int threads = 256;

    const int bx = (grid.total_ny() + threads - 1) / threads;
    apply_outflow_x_kernel<<<bx, threads>>>(grid);
    check_cuda(cudaGetLastError(), "launch apply_outflow_x_kernel");

    const int by = (grid.total_nx() + threads - 1) / threads;
    apply_periodic_y_kernel<<<by, threads>>>(grid);
    check_cuda(cudaGetLastError(), "launch apply_periodic_y_kernel (brio-wu)");
}

}
