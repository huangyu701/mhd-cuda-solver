#include "cases_mhd.hpp"

#include "cuda_check.hpp"
#include "device_grid_mhd.hpp"
#include "mhd.hpp"
#include "types_mhd.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>

namespace {

__global__ void init_orszag_tang_kernel(DeviceMHDGrid2D grid, MHDGasConstants gas) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= grid.total_nx() || j >= grid.total_ny()) return;

    const double rho0 = gas.gamma * gas.gamma;
    const double p0   = gas.gamma;
    const double x = grid.x_center(i);
    const double y = grid.y_center(j);

    MHDPrim W;
    W.rho = rho0; W.p = p0;
    W.u  = -sin(y); W.v  = sin(x); W.w  = 0.0;
    W.bx = -sin(y); W.by = sin(2.0 * x); W.bz = 0.0;
    W.psi = 0.0;
    grid.store(i, j, mhd::primToCons(W, gas));
}

// Brio & Wu (1988) coplanar MHD shock tube. Device mirror of
// cases_mhd::init_brio_wu: 1-D Riemann problem (state depends only on x) with
// discontinuity at x=0.5, gamma=2, Bx=0.75 constant. Left (x<0.5): rho=1, p=1,
// By=+1; right (x>0.5): rho=0.125, p=0.1, By=-1; all velocities and Bz zero.
__global__ void init_brio_wu_kernel(DeviceMHDGrid2D grid, MHDGasConstants gas) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= grid.total_nx() || j >= grid.total_ny()) return;

    constexpr double x_disc = 0.5;
    constexpr double Bx = 0.75;
    const double x = grid.x_center(i);
    const bool left = x < x_disc;

    MHDPrim W;
    W.rho = left ? 1.0 : 0.125;
    W.p   = left ? 1.0 : 0.1;
    W.u = 0.0; W.v = 0.0; W.w = 0.0;
    W.bx = Bx;
    W.by = left ? 1.0 : -1.0;
    W.bz = 0.0;
    W.psi = 0.0;
    grid.store(i, j, mhd::primToCons(W, gas));
}

// MHD rotor (Balsara & Spicer 1999; Toth 2000): dense rotating disk in a
// uniform magnetized ambient. Sharp rotational discontinuities + outgoing
// torsional Alfven waves -> strongly heterogeneous, divergence-rich workload.
// gamma=1.4. Periodic here (ambient is uniform, waves don't reach the boundary
// by t=0.15); a long publication run would use outflow.
__global__ void init_rotor_kernel(DeviceMHDGrid2D grid, MHDGasConstants gas) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= grid.total_nx() || j >= grid.total_ny()) return;

    constexpr double PI = 3.14159265358979323846;
    constexpr double xc = 0.5, yc = 0.5, r0 = 0.1, r1 = 0.115;
    constexpr double v0 = 2.0, p0 = 1.0, rho_in = 10.0;
    const double Bx0 = 5.0 / sqrt(4.0 * PI);
    const double x = grid.x_center(i);
    const double y = grid.y_center(j);
    const double dx = x - xc, dy = y - yc;
    const double r  = sqrt(dx * dx + dy * dy);

    double rho, u, v;
    if (r <= r0) {
        rho = rho_in; u = -v0 * dy / r0; v = v0 * dx / r0;
    } else if (r < r1) {
        const double f = (r1 - r) / (r1 - r0);
        rho = 1.0 + 9.0 * f; u = -f * v0 * dy / r; v = f * v0 * dx / r;
    } else {
        rho = 1.0; u = 0.0; v = 0.0;
    }

    MHDPrim W;
    W.rho = rho; W.p = p0;
    W.u = u; W.v = v; W.w = 0.0;
    W.bx = Bx0; W.by = 0.0; W.bz = 0.0;
    W.psi = 0.0;
    grid.store(i, j, mhd::primToCons(W, gas));
}

}

namespace cases_mhd {

static void initialize_orszag_tang_gpu(DeviceMHDGrid2D grid, const MHDGasConstants& gas) {
    if (!grid.valid())
        throw std::runtime_error("initialize_orszag_tang_gpu: invalid grid view");
    constexpr int bx = 16, by = 16;
    const dim3 block(bx, by);
    const dim3 launch_grid((grid.total_nx() + bx - 1) / bx,
                           (grid.total_ny() + by - 1) / by);
    init_orszag_tang_kernel<<<launch_grid, block>>>(grid, gas);
    check_cuda(cudaGetLastError(), "launch init_orszag_tang_kernel");
    check_cuda(cudaDeviceSynchronize(), "init_orszag_tang_kernel sync");
}

static void initialize_brio_wu_gpu(DeviceMHDGrid2D grid, const MHDGasConstants& gas) {
    if (!grid.valid())
        throw std::runtime_error("initialize_brio_wu_gpu: invalid grid view");
    constexpr int bx = 16, by = 16;
    const dim3 block(bx, by);
    const dim3 launch_grid((grid.total_nx() + bx - 1) / bx,
                           (grid.total_ny() + by - 1) / by);
    init_brio_wu_kernel<<<launch_grid, block>>>(grid, gas);
    check_cuda(cudaGetLastError(), "launch init_brio_wu_kernel");
    check_cuda(cudaDeviceSynchronize(), "init_brio_wu_kernel sync");
}

static void initialize_rotor_gpu(DeviceMHDGrid2D grid, const MHDGasConstants& gas) {
    if (!grid.valid())
        throw std::runtime_error("initialize_rotor_gpu: invalid grid view");
    constexpr int bx = 16, by = 16;
    const dim3 block(bx, by);
    const dim3 launch_grid((grid.total_nx() + bx - 1) / bx,
                           (grid.total_ny() + by - 1) / by);
    init_rotor_kernel<<<launch_grid, block>>>(grid, gas);
    check_cuda(cudaGetLastError(), "launch init_rotor_kernel");
    check_cuda(cudaDeviceSynchronize(), "init_rotor_kernel sync");
}

void initialize_gpu(DeviceMHDGrid2D grid, const ConfigMHD& cfg) {
    const MHDGasConstants gas = make_mhd_gas_constants(cfg.gamma);
    switch (cfg.case_type) {
        case MHDCaseType::BrioWu:     initialize_brio_wu_gpu(grid, gas); break;
        case MHDCaseType::Rotor:      initialize_rotor_gpu(grid, gas); break;
        case MHDCaseType::OrszagTang: initialize_orszag_tang_gpu(grid, gas); break;
    }
}

}
