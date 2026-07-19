#include "flux_gpu_euler.hpp"

#include <cuda_runtime.h>

#include "cuda_check.hpp"

namespace flux_gpu {
namespace {

constexpr int BX = 32;
constexpr int BY = 8;
constexpr int X_TILE = (BX + 1) * BY;
constexpr int Y_TILE = BX * (BY + 1);

__global__ __launch_bounds__(BX * BY, 2)
void update_separate_kernel(DeviceGrid2D grid,
                            DeviceGrid2D Unew,
                            DeviceFluxGridView Fx,
                            DeviceFluxGridView Fy,
                            double dt) {
    __shared__ double s_fx_mass[X_TILE];
    __shared__ double s_fx_momx[X_TILE];
    __shared__ double s_fx_momy[X_TILE];
    __shared__ double s_fx_energy[X_TILE];

    __shared__ double s_fy_mass[Y_TILE];
    __shared__ double s_fy_momx[Y_TILE];
    __shared__ double s_fy_momy[Y_TILE];
    __shared__ double s_fy_energy[Y_TILE];

    const int linear_tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;

    const int i0 = blockIdx.x * blockDim.x;
    const int j0 = blockIdx.y * blockDim.y;

    const double* __restrict__ fx_mass = Fx.mass;
    const double* __restrict__ fx_momx = Fx.mom_x;
    const double* __restrict__ fx_momy = Fx.mom_y;
    const double* __restrict__ fx_energy = Fx.energy;
    const double* __restrict__ fy_mass = Fy.mass;
    const double* __restrict__ fy_momx = Fy.mom_x;
    const double* __restrict__ fy_momy = Fy.mom_y;
    const double* __restrict__ fy_energy = Fy.energy;

    for (int t = linear_tid; t < X_TILE; t += threads_per_block) {
        const int lx = t % (BX + 1);
        const int ly = t / (BX + 1);
        const int gi = i0 + lx;
        const int gj = j0 + ly;
        if (gi < Fx.nx_faces && gj < Fx.ny_faces) {
            const std::size_t k = static_cast<std::size_t>(gj) * static_cast<std::size_t>(Fx.nx_faces)
                                + static_cast<std::size_t>(gi);
            s_fx_mass[t] = fx_mass[k];
            s_fx_momx[t] = fx_momx[k];
            s_fx_momy[t] = fx_momy[k];
            s_fx_energy[t] = fx_energy[k];
        }
    }

    for (int t = linear_tid; t < Y_TILE; t += threads_per_block) {
        const int lx = t % BX;
        const int ly = t / BX;
        const int gi = i0 + lx;
        const int gj = j0 + ly;
        if (gi < Fy.nx_faces && gj < Fy.ny_faces) {
            const std::size_t k = static_cast<std::size_t>(gj) * static_cast<std::size_t>(Fy.nx_faces)
                                + static_cast<std::size_t>(gi);
            s_fy_mass[t] = fy_mass[k];
            s_fy_momx[t] = fy_momx[k];
            s_fy_momy[t] = fy_momy[k];
            s_fy_energy[t] = fy_energy[k];
        }
    }

    __syncthreads();

    const int i = i0 + threadIdx.x;
    const int j = j0 + threadIdx.y;
    if (i >= grid.nx() || j >= grid.ny()) {
        return;
    }

    const int ii = grid.i_begin() + i;
    const int jj = grid.j_begin() + j;
    const double dtdx = dt / grid.dx();
    const double dtdy = dt / grid.dy();

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int fx_l = ty * (BX + 1) + tx;
    const int fx_r = fx_l + 1;
    const int fy_b = ty * BX + tx;
    const int fy_t = fy_b + BX;

    const int nx_tot = grid.total_nx();
    const std::size_t uk = static_cast<std::size_t>(jj) * static_cast<std::size_t>(nx_tot)
                         + static_cast<std::size_t>(ii);

    const double* __restrict__ rho = grid.rho_;
    const double* __restrict__ rhou = grid.rhou_;
    const double* __restrict__ rhov = grid.rhov_;
    const double* __restrict__ E = grid.E_;
    double* __restrict__ rho_new = Unew.rho_;
    double* __restrict__ rhou_new = Unew.rhou_;
    double* __restrict__ rhov_new = Unew.rhov_;
    double* __restrict__ E_new = Unew.E_;

    const double U_rho = rho[uk];
    const double U_rhou = rhou[uk];
    const double U_rhov = rhov[uk];
    const double U_E = E[uk];

    rho_new[uk] = U_rho - dtdx * (s_fx_mass[fx_r] - s_fx_mass[fx_l])
                        - dtdy * (s_fy_mass[fy_t] - s_fy_mass[fy_b]);
    rhou_new[uk] = U_rhou - dtdx * (s_fx_momx[fx_r] - s_fx_momx[fx_l])
                          - dtdy * (s_fy_momx[fy_t] - s_fy_momx[fy_b]);
    rhov_new[uk] = U_rhov - dtdx * (s_fx_momy[fx_r] - s_fx_momy[fx_l])
                          - dtdy * (s_fy_momy[fy_t] - s_fy_momy[fy_b]);
    E_new[uk] = U_E - dtdx * (s_fx_energy[fx_r] - s_fx_energy[fx_l])
                    - dtdy * (s_fy_energy[fy_t] - s_fy_energy[fy_b]);
}

}

void update_gpu(DeviceGrid2D grid,
                DeviceGrid2D Unew,
                DeviceFluxGridView Fx,
                DeviceFluxGridView Fy,
                double dt) {
    if (!grid.valid() || !Unew.valid()) {
        throw std::invalid_argument("update_gpu: invalid grid view");
    }
    if (!Fx.valid() || !Fy.valid()) {
        throw std::invalid_argument("update_gpu: invalid flux grid view");
    }

    const dim3 block(BX, BY);
    const dim3 grid_dim(static_cast<unsigned>((grid.nx() + block.x - 1) / block.x),
                        static_cast<unsigned>((grid.ny() + block.y - 1) / block.y));

    update_separate_kernel<<<grid_dim, block>>>(grid, Unew, Fx, Fy, dt);
    check_cuda(cudaGetLastError(), "update_separate_kernel launch");
}

}
