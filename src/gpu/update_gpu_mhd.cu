#include "flux_gpu_mhd.hpp"

#include "cuda_check.hpp"
#include "mhd.hpp"
#include "types_mhd.hpp"

#include <cuda_runtime.h>

// MHD conservative update for the separate path, mirroring Euler's
// update_separate_kernel (update_gpu_euler.cu) including its shared-memory
// staging of the face fluxes: neighboring cells share their common face, so
// each face flux is read from global memory once per block instead of twice.
// Same load values and update arithmetic as the unstaged form -> bit-identical
// (mhd_verify). The opt path fuses its update into flux_update_fused_kernel
// (flux_gpu_mhd.cu) instead.
namespace flux_gpu_mhd {

namespace {

constexpr int BX = 32;
constexpr int BY = 8;
constexpr int X_TILE = (BX + 1) * BY;
constexpr int Y_TILE = BX * (BY + 1);
constexpr int NC = 9;

__global__ __launch_bounds__(BX * BY, 2)
void update_separate_kernel(
    DeviceMHDGrid2D grid, DeviceMHDGrid2D Unew,
    FaceFluxView Fx, FaceFluxView Fy, double dt) {
    __shared__ double s_fx[NC][X_TILE];
    __shared__ double s_fy[NC][Y_TILE];

    const int linear_tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;

    const int i0 = blockIdx.x * blockDim.x;
    const int j0 = blockIdx.y * blockDim.y;

    const double* __restrict__ fx_v[NC] = {Fx.rho, Fx.mx, Fx.my, Fx.mz,
                                           Fx.E, Fx.bx, Fx.by, Fx.bz, Fx.psi};
    const double* __restrict__ fy_v[NC] = {Fy.rho, Fy.mx, Fy.my, Fy.mz,
                                           Fy.E, Fy.bx, Fy.by, Fy.bz, Fy.psi};

    for (int t = linear_tid; t < X_TILE; t += threads_per_block) {
        const int lx = t % (BX + 1);
        const int ly = t / (BX + 1);
        const int gi = i0 + lx;
        const int gj = j0 + ly;
        if (gi < Fx.nx && gj < Fx.ny) {
            const std::size_t k = Fx.index(gi, gj);
            for (int v = 0; v < NC; ++v) s_fx[v][t] = fx_v[v][k];
        }
    }
    for (int t = linear_tid; t < Y_TILE; t += threads_per_block) {
        const int lx = t % BX;
        const int ly = t / BX;
        const int gi = i0 + lx;
        const int gj = j0 + ly;
        if (gi < Fy.nx && gj < Fy.ny) {
            const std::size_t k = Fy.index(gi, gj);
            for (int v = 0; v < NC; ++v) s_fy[v][t] = fy_v[v][k];
        }
    }
    __syncthreads();

    const int fi = i0 + threadIdx.x;
    const int fj = j0 + threadIdx.y;
    if (fi >= grid.nx() || fj >= grid.ny()) return;

    const int gi = grid.i_begin() + fi;
    const int gj = grid.j_begin() + fj;

    const int fx_l = threadIdx.y * (BX + 1) + threadIdx.x;
    const int fx_r = fx_l + 1;
    const int fy_s = threadIdx.y * BX + threadIdx.x;
    const int fy_n = fy_s + BX;

    const MHDCons FxL(s_fx[0][fx_l], s_fx[1][fx_l], s_fx[2][fx_l], s_fx[3][fx_l],
                      s_fx[4][fx_l], s_fx[5][fx_l], s_fx[6][fx_l],
                      s_fx[7][fx_l], s_fx[8][fx_l]);
    const MHDCons FxR(s_fx[0][fx_r], s_fx[1][fx_r], s_fx[2][fx_r], s_fx[3][fx_r],
                      s_fx[4][fx_r], s_fx[5][fx_r], s_fx[6][fx_r],
                      s_fx[7][fx_r], s_fx[8][fx_r]);
    const MHDCons GyS(s_fy[0][fy_s], s_fy[1][fy_s], s_fy[2][fy_s], s_fy[3][fy_s],
                      s_fy[4][fy_s], s_fy[5][fy_s], s_fy[6][fy_s],
                      s_fy[7][fy_s], s_fy[8][fy_s]);
    const MHDCons GyN(s_fy[0][fy_n], s_fy[1][fy_n], s_fy[2][fy_n], s_fy[3][fy_n],
                      s_fy[4][fy_n], s_fy[5][fy_n], s_fy[6][fy_n],
                      s_fy[7][fy_n], s_fy[8][fy_n]);
    const double rx = dt / grid.dx();
    const double ry = dt / grid.dy();
    const MHDCons Uc = grid.load(gi, gj);
    const MHDCons Uupd = Uc - rx * (FxR - FxL) - ry * (GyN - GyS);
    Unew.store(gi, gj, Uupd);
}

}

void update_gpu(DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                FaceFluxView Fx, FaceFluxView Fy, double dt) {
    const dim3 block(BX, BY);
    const dim3 grid_up((g.nx() + BX - 1)/BX, (g.ny() + BY - 1)/BY);
    update_separate_kernel<<<grid_up, block>>>(g, Unew, Fx, Fy, dt);
    check_cuda(cudaGetLastError(), "launch update_separate_kernel");
}

}
