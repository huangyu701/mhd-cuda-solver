#include "boundary_euler.hpp"
#include "cuda_check.hpp"
#include "device_grid_euler.hpp"

#include <cuda_runtime.h>

namespace {

__global__ void apply_boundary_x_kernel(DeviceGrid2D grid) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= grid.total_ny()) {
        return;
    }

    const int ng = grid.ng();
    if (ng <= 0) {
        return;
    }

    const int total_x = grid.total_nx();
    const int srcL = grid.i_begin();
    const int srcR = grid.i_end() - 1;

    for (int g = 0; g < ng; ++g) {
        const int kL = g;
        const int kR = total_x - 1 - g;

        grid.rho(kL, j)  = grid.rho(srcL, j);
        grid.rhou(kL, j) = grid.rhou(srcL, j);
        grid.rhov(kL, j) = grid.rhov(srcL, j);
        grid.E(kL, j)    = grid.E(srcL, j);

        grid.rho(kR, j)  = grid.rho(srcR, j);
        grid.rhou(kR, j) = grid.rhou(srcR, j);
        grid.rhov(kR, j) = grid.rhov(srcR, j);
        grid.E(kR, j)    = grid.E(srcR, j);
    }
}

__global__ void apply_boundary_y_kernel(DeviceGrid2D grid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= grid.total_nx()) {
        return;
    }

    const int ng = grid.ng();
    if (ng <= 0) {
        return;
    }

    const int total_y = grid.total_ny();
    const int srcD = grid.j_begin();
    const int srcU = grid.j_end() - 1;

    for (int g = 0; g < ng; ++g) {
        const int kD = g;
        const int kU = total_y - 1 - g;

        grid.rho(i, kD)  = grid.rho(i, srcD);
        grid.rhou(i, kD) = grid.rhou(i, srcD);
        grid.rhov(i, kD) = grid.rhov(i, srcD);
        grid.E(i, kD)    = grid.E(i, srcD);

        grid.rho(i, kU)  = grid.rho(i, srcU);
        grid.rhou(i, kU) = grid.rhou(i, srcU);
        grid.rhov(i, kU) = grid.rhov(i, srcU);
        grid.E(i, kU)    = grid.E(i, srcU);
    }
}

}

namespace boundary {

void apply_boundary_gpu(DeviceGrid2D grid) {
    if (!grid.valid()) {
        throw std::invalid_argument("apply_boundary_gpu received an invalid DeviceGrid2D");
    }

    const int threads = 256;

    const int blocks_x = (grid.total_ny() + threads - 1) / threads;
    apply_boundary_x_kernel<<<blocks_x, threads>>>(grid);
    check_cuda(cudaGetLastError(), "launch apply_boundary_x_kernel");

    const int blocks_y = (grid.total_nx() + threads - 1) / threads;
    apply_boundary_y_kernel<<<blocks_y, threads>>>(grid);
    check_cuda(cudaGetLastError(), "launch apply_boundary_y_kernel");

}

}
