#include "timestep_mhd.hpp"

#include "cuda_check.hpp"
#include "device_grid_mhd.hpp"
#include "mhd.hpp"

#include <cuda_runtime.h>

#include <mutex>

namespace timestep_mhd {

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
        if (old_val >= value) break;
        old = atomicCAS(addr_as_ull, assumed,
                        static_cast<unsigned long long>(__double_as_longlong(value)));
        if (old == assumed) break;
    }
    return __longlong_as_double(static_cast<long long>(old));
}

__device__ __forceinline__ double warp_reduce_max(double v) {
    for (int off = kWarpSize / 2; off > 0; off >>= 1)
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__global__ __launch_bounds__(kThreadsPerBlock, 2)
void compute_smax_kernel(DeviceMHDGrid2D grid, MHDGasConstants gas, double* smax_out) {
    __shared__ double warp_max[kThreadsPerBlock / kWarpSize];
    const int i = blockIdx.x * blockDim.x + threadIdx.x + grid.i_begin();
    const int j = blockIdx.y * blockDim.y + threadIdx.y + grid.j_begin();
    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;

    double local = 0.0;
    if (i < grid.i_end() && j < grid.j_end()) {
        local = mhd::maxSignalSpeed(grid.load(i, j), gas);
    }
    double v = warp_reduce_max(local);
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < (kThreadsPerBlock / kWarpSize)) ? warp_max[lane] : 0.0;
        v = warp_reduce_max(v);
        if (lane == 0) atomicMaxDouble(smax_out, v);
    }
}

double* get_smax_buffer() {
    static double* d_smax = nullptr;
    static std::once_flag init_flag;

    std::call_once(init_flag, []() {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_smax), sizeof(double)),
                   "cudaMalloc persistent d_smax");
    });

    return d_smax;
}

}

double compute_smax_gpu(DeviceMHDGrid2D grid, const MHDGasConstants& gas) {
    double* d_smax = get_smax_buffer();
    check_cuda(cudaMemset(d_smax, 0, sizeof(double)), "cudaMemset d_smax");

    const dim3 block(kBx, kBy);
    const dim3 grid_dim((grid.nx() + kBx - 1) / kBx,
                        (grid.ny() + kBy - 1) / kBy);
    compute_smax_kernel<<<grid_dim, block>>>(grid, gas, d_smax);
    check_cuda(cudaGetLastError(), "launch compute_smax_kernel");

    double h_smax = 0.0;
    check_cuda(cudaMemcpy(&h_smax, d_smax, sizeof(double), cudaMemcpyDeviceToHost), "copy smax to host");
    return h_smax;
}

}
