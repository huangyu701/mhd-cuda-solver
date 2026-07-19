#include "timestep_euler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#include "config_euler.hpp"
#include "euler.hpp"
#include "constants_euler.hpp"
#include "cuda_check.hpp"
#include "device_grid_euler.hpp"

namespace {

constexpr int kWarpSize = 32;
constexpr int kBx = 32;
constexpr int kBy = 8;
constexpr int kThreadsPerBlock = kBx * kBy;

__device__ inline double atomicMaxDouble(double* addr, double value) {
    auto* addr_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *addr_as_ull;
    unsigned long long int assumed;

    while (true) {
        assumed = old;
        const double old_val = __longlong_as_double(static_cast<long long>(assumed));
        if (old_val >= value) {
            break;
        }

        old = atomicCAS(
            addr_as_ull,
            assumed,
            static_cast<unsigned long long>(__double_as_longlong(value)));
        if (old == assumed) {
            break;
        }
    }

    return __longlong_as_double(static_cast<long long>(old));
}

__device__ __forceinline__ double warp_reduce_max(double val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__global__ __launch_bounds__(kThreadsPerBlock, 2)
void compute_amax_kernel(DeviceGrid2D grid, GasConstants gas, double* amax_out) {
    __shared__ double warp_max[kThreadsPerBlock / kWarpSize];

    const int i = blockIdx.x * blockDim.x + threadIdx.x + grid.i_begin();
    const int j = blockIdx.y * blockDim.y + threadIdx.y + grid.j_begin();

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;

    double local_max = 0.0;

    if (i < grid.i_end() && j < grid.j_end()) {
        const int nx_tot = grid.total_nx();
        const std::size_t k = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_tot)
                            + static_cast<std::size_t>(i);

        const double* __restrict__ rho = grid.rho_;
        const double* __restrict__ rhou = grid.rhou_;
        const double* __restrict__ rhov = grid.rhov_;
        const double* __restrict__ E = grid.E_;

        const Conserved U{rho[k], rhou[k], rhov[k], E[k]};
        // Shared per-cell expression (euler::maxSignalSpeed) so separate and
        // fused compute bit-identical amax -> identical dt across modes.
        local_max = euler::maxSignalSpeed(U, gas);
    }

    local_max = warp_reduce_max(local_max);

    if (lane == 0) {
        warp_max[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0) {
        double block_max = (lane < (kThreadsPerBlock / kWarpSize)) ? warp_max[lane] : 0.0;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) {
            atomicMaxDouble(amax_out, block_max);
        }
    }
}

double* get_amax_buffer() {
    static double* d_amax = nullptr;
    static std::once_flag init_flag;

    std::call_once(init_flag, []() {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_amax), sizeof(double)),
                   "cudaMalloc persistent d_amax");
    });

    return d_amax;
}

}

namespace timestep {

double compute_dt_gpu(DeviceGrid2D grid, const Config& cfg, const GasConstants& gas) {
    if (!grid.valid()) {
        throw std::invalid_argument("compute_dt_gpu received an invalid DeviceGrid2D");
    }

    double* d_amax = get_amax_buffer();
    check_cuda(cudaMemset(d_amax, 0, sizeof(double)), "cudaMemset d_amax");

    const dim3 block(kBx, kBy);
    const dim3 launch_grid(
        static_cast<unsigned>((grid.nx() + kBx - 1) / kBx),
        static_cast<unsigned>((grid.ny() + kBy - 1) / kBy));

    compute_amax_kernel<<<launch_grid, block>>>(grid, gas, d_amax);
    check_cuda(cudaGetLastError(), "launch compute_amax_kernel");

    double amax = 0.0;
    check_cuda(cudaMemcpy(&amax, d_amax, sizeof(double), cudaMemcpyDeviceToHost),
               "cudaMemcpy D2H amax");

    if (amax <= std::numeric_limits<double>::epsilon()) {
        return std::numeric_limits<double>::max();
    }

    return cfg.cfl * std::min(grid.dx(), grid.dy()) / amax;
}

}
