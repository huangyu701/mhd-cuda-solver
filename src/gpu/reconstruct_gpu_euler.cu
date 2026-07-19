#include "reconstruct_gpu_euler.hpp"

#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_check.hpp"

namespace reconstruct_gpu {
namespace {

constexpr int BX = 32;
constexpr int BY = 8;
constexpr int TILE_W = BX + 2;
constexpr int TILE_H = BY + 2;
constexpr int TILE_SIZE = TILE_W * TILE_H;

__device__ __forceinline__ Conserved tile_load(const double* s_rho,
                                               const double* s_rhou,
                                               const double* s_rhov,
                                               const double* s_E,
                                               int lx,
                                               int ly) {
    const int idx = ly * TILE_W + lx;
    return Conserved{s_rho[idx], s_rhou[idx], s_rhov[idx], s_E[idx]};
}

__global__ __launch_bounds__(BX * BY, 2)
void build_half_pred_kernel(DeviceGrid2D grid,
                        double dt,
                        GasConstants gas,
                        HalfPredictView half_pred) {
    __shared__ double s_rho[TILE_SIZE];
    __shared__ double s_rhou[TILE_SIZE];
    __shared__ double s_rhov[TILE_SIZE];
    __shared__ double s_E[TILE_SIZE];

    const int linear_tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;

    const int block_i0 = blockIdx.x * blockDim.x + (grid.i_begin() - 1);
    const int block_j0 = blockIdx.y * blockDim.y + (grid.j_begin() - 1);

    const int nx_tot = grid.total_nx();
    const int ny_tot = grid.total_ny();
    const double* __restrict__ rho = grid.rho_;
    const double* __restrict__ rhou = grid.rhou_;
    const double* __restrict__ rhov = grid.rhov_;
    const double* __restrict__ E = grid.E_;

    for (int t = linear_tid; t < TILE_SIZE; t += threads_per_block) {
        const int lx = t % TILE_W;
        const int ly = t / TILE_W;
        // Clamp the tile-load index into the padded array (mirrors the MHD
        // reconstruct kernels). Edge blocks otherwise index past the array ends
        // (compute-sanitizer flags it); the clamped slots are never consumed by
        // an in-range thread, so the output is byte-identical -- this just kills
        // the out-of-bounds read.
        const int gi = max(0, min(block_i0 + lx - 1, nx_tot - 1));
        const int gj = max(0, min(block_j0 + ly - 1, ny_tot - 1));
        const std::size_t k = static_cast<std::size_t>(gj) * static_cast<std::size_t>(nx_tot)
                            + static_cast<std::size_t>(gi);
        s_rho[t] = rho[k];
        s_rhou[t] = rhou[k];
        s_rhov[t] = rhov[k];
        s_E[t] = E[k];
    }
    __syncthreads();

    const int i = block_i0 + threadIdx.x;
    const int j = block_j0 + threadIdx.y;
    if (i > grid.i_end() || j > grid.j_end()) {
        return;
    }

    const int lx = threadIdx.x + 1;
    const int ly = threadIdx.y + 1;

    const Conserved Uij = tile_load(s_rho, s_rhou, s_rhov, s_E, lx, ly);
    const Conserved UxLn = tile_load(s_rho, s_rhou, s_rhov, s_E, lx - 1, ly);
    const Conserved UxRn = tile_load(s_rho, s_rhou, s_rhov, s_E, lx + 1, ly);
    const Conserved UyDn = tile_load(s_rho, s_rhou, s_rhov, s_E, lx, ly - 1);
    const Conserved UyUn = tile_load(s_rho, s_rhou, s_rhov, s_E, lx, ly + 1);

    Conserved UxL_half, UxR_half, UyD_half, UyU_half;
    Primitive WxL_half, WxR_half, WyD_half, WyU_half;

    detail::halfPredictCell(UxLn,
                                        Uij,
                                        UxRn,
                                        UyDn,
                                        UyUn,
                                        dt,
                                        grid.dx(),
                                        grid.dy(),
                                        gas,
                                        UxL_half,
                                        WxL_half,
                                        UxR_half,
                                        WxR_half,
                                        UyD_half,
                                        WyD_half,
                                        UyU_half,
                                        WyU_half);

    const int k = half_pred.index(i, j);
    Conserved* __restrict__ UxL = half_pred.UxL;
    Conserved* __restrict__ UxR = half_pred.UxR;
    Conserved* __restrict__ UyD = half_pred.UyD;
    Conserved* __restrict__ UyU = half_pred.UyU;
    Primitive* __restrict__ WxL = half_pred.WxL;
    Primitive* __restrict__ WxR = half_pred.WxR;
    Primitive* __restrict__ WyD = half_pred.WyD;
    Primitive* __restrict__ WyU = half_pred.WyU;
    UxL[k] = UxL_half;
    UxR[k] = UxR_half;
    UyD[k] = UyD_half;
    UyU[k] = UyU_half;
    WxL[k] = WxL_half;
    WxR[k] = WxR_half;
    WyD[k] = WyD_half;
    WyU[k] = WyU_half;
}

}

HalfPredictStorage::~HalfPredictStorage() {
    release();
}

HalfPredictStorage::HalfPredictStorage(const DeviceGrid2D& grid) {
    allocate_like(grid);
}

HalfPredictStorage::HalfPredictStorage(HalfPredictStorage&& other) noexcept
    : view_(other.view_) {
    other.view_ = {};
}

HalfPredictStorage& HalfPredictStorage::operator=(HalfPredictStorage&& other) noexcept {
    if (this != &other) {
        release();
        view_ = other.view_;
        other.view_ = {};
    }
    return *this;
}

std::size_t HalfPredictStorage::num_cells_total() const {
    return static_cast<std::size_t>(view_.nx_tot) * static_cast<std::size_t>(view_.ny_tot);
}

void HalfPredictStorage::allocate(int nx_tot, int ny_tot) {
    if (nx_tot <= 0 || ny_tot <= 0) {
        throw std::invalid_argument("HalfPredictStorage::allocate: dimensions must be positive");
    }
    if (view_.nx_tot == nx_tot && view_.ny_tot == ny_tot && view_.valid()) {
        return;
    }

    release();
    view_.nx_tot = nx_tot;
    view_.ny_tot = ny_tot;

    const std::size_t n = num_cells_total();
    const std::size_t bytes_W = n * sizeof(Primitive);
    const std::size_t bytes_U = n * sizeof(Conserved);
    try {
        check_cuda(cudaMalloc(&view_.WxL, bytes_W), "cudaMalloc WxL");
        check_cuda(cudaMalloc(&view_.WxR, bytes_W), "cudaMalloc WxR");
        check_cuda(cudaMalloc(&view_.WyD, bytes_W), "cudaMalloc WyD");
        check_cuda(cudaMalloc(&view_.WyU, bytes_W), "cudaMalloc WyU");
        check_cuda(cudaMalloc(&view_.UxL, bytes_U), "cudaMalloc UxL");
        check_cuda(cudaMalloc(&view_.UxR, bytes_U), "cudaMalloc UxR");
        check_cuda(cudaMalloc(&view_.UyD, bytes_U), "cudaMalloc UyD");
        check_cuda(cudaMalloc(&view_.UyU, bytes_U), "cudaMalloc UyU");
    } catch (...) {
        release();
        throw;
    }
}

void HalfPredictStorage::allocate_like(const DeviceGrid2D& grid) {
    allocate(grid.total_nx(), grid.total_ny());
    // Stash the interior geometry so the flux stage needs no base-grid argument.
    view_.nx_int = grid.nx();
    view_.ny_int = grid.ny();
    view_.i_begin = grid.i_begin();
    view_.j_begin = grid.j_begin();
}

void HalfPredictStorage::release() noexcept {
    if (view_.WxL) cudaFree(view_.WxL);
    if (view_.WxR) cudaFree(view_.WxR);
    if (view_.WyD) cudaFree(view_.WyD);
    if (view_.WyU) cudaFree(view_.WyU);
    if (view_.UxL) cudaFree(view_.UxL);
    if (view_.UxR) cudaFree(view_.UxR);
    if (view_.UyD) cudaFree(view_.UyD);
    if (view_.UyU) cudaFree(view_.UyU);
    view_ = HalfPredictView{};
}

void HalfPredictStorage::swap(HalfPredictStorage& other) noexcept {
    using std::swap;
    swap(view_, other.view_);
}

void build_half_pred_gpu(DeviceGrid2D grid,
                     double dt,
                     const GasConstants& gas,
                     HalfPredictStorage& half_pred) {
    if (half_pred.nx_tot() != grid.total_nx() || half_pred.ny_tot() != grid.total_ny()) {
        half_pred.allocate_like(grid);
    }

    const dim3 block(BX, BY);
    const dim3 grid_dim(static_cast<unsigned>((grid.nx() + 2 + block.x - 1) / block.x),
                        static_cast<unsigned>((grid.ny() + 2 + block.y - 1) / block.y));

    build_half_pred_kernel<<<grid_dim, block>>>(grid, dt, gas, half_pred.view());
    check_cuda(cudaGetLastError(), "build_half_pred_gpu launch");
}

}
