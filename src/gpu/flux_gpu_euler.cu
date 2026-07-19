#include "flux_gpu_euler.hpp"

#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_check.hpp"
#include "riemann_euler.hpp"

namespace flux_gpu {
namespace {

constexpr int BX = 32;
constexpr int BY = 8;

template <SolverType Solver>
__global__ __launch_bounds__(BX * BY, 2)
void compute_fluxes_x_kernel(reconstruct_gpu::HalfPredictView half_pred,
                             DeviceFluxGridView Fx,
                             GasConstants gas) {
    const int iFace = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (iFace >= half_pred.nx_int + 1 || j >= half_pred.ny_int) {
        return;
    }

    const int iL = half_pred.i_begin - 1 + iFace;
    const int jj = half_pred.j_begin + j;

    Primitive WL, WR;
    Conserved UL, UR;
    reconstruct_gpu::interfaceStatesX(half_pred, iL, jj, WL, UL, WR, UR);

    Conserved F;
    if constexpr (Solver == SolverType::HLL) {
        F = riemann::hllFluxX(WL, UL, WR, UR, gas);
    } else if constexpr (Solver == SolverType::HLLC) {
        F = riemann::hllcFluxX(WL, UL, WR, UR, gas);
    } else {
        F = riemann::exactFluxX(WL, UL, WR, UR, gas);
    }

    const std::size_t pitch = static_cast<std::size_t>(Fx.nx_faces);
    const std::size_t k = static_cast<std::size_t>(j) * pitch + static_cast<std::size_t>(iFace);
    double* __restrict__ mass = Fx.mass;
    double* __restrict__ mom_x = Fx.mom_x;
    double* __restrict__ mom_y = Fx.mom_y;
    double* __restrict__ energy = Fx.energy;
    mass[k] = F.rho;
    mom_x[k] = F.rhou;
    mom_y[k] = F.rhov;
    energy[k] = F.E;
}

template <SolverType Solver>
__global__ __launch_bounds__(BX * BY, 2)
void compute_fluxes_y_kernel(reconstruct_gpu::HalfPredictView half_pred,
                             DeviceFluxGridView Fy,
                             GasConstants gas) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int jFace = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= half_pred.nx_int || jFace >= half_pred.ny_int + 1) {
        return;
    }

    const int ii = half_pred.i_begin + i;
    const int jB = half_pred.j_begin - 1 + jFace;

    Primitive WB, WT;
    Conserved UB, UT;
    reconstruct_gpu::interfaceStatesY(half_pred, ii, jB, WB, UB, WT, UT);

    Conserved G;
    if constexpr (Solver == SolverType::HLL) {
        G = riemann::hllFluxY(WB, UB, WT, UT, gas);
    } else if constexpr (Solver == SolverType::HLLC) {
        G = riemann::hllcFluxY(WB, UB, WT, UT, gas);
    } else {
        G = riemann::exactFluxY(WB, UB, WT, UT, gas);
    }

    const std::size_t pitch = static_cast<std::size_t>(Fy.nx_faces);
    const std::size_t k = static_cast<std::size_t>(jFace) * pitch + static_cast<std::size_t>(i);
    double* __restrict__ mass = Fy.mass;
    double* __restrict__ mom_x = Fy.mom_x;
    double* __restrict__ mom_y = Fy.mom_y;
    double* __restrict__ energy = Fy.energy;
    mass[k] = G.rho;
    mom_x[k] = G.rhou;
    mom_y[k] = G.rhov;
    energy[k] = G.E;
}

}

DeviceFluxGridStorage::DeviceFluxGridStorage(int nx_faces, int ny_faces) {
    allocate(nx_faces, ny_faces);
}

DeviceFluxGridStorage::~DeviceFluxGridStorage() {
    release();
}

DeviceFluxGridStorage::DeviceFluxGridStorage(DeviceFluxGridStorage&& other) noexcept
    : view_(other.view_) {
    other.view_ = {};
}

DeviceFluxGridStorage& DeviceFluxGridStorage::operator=(DeviceFluxGridStorage&& other) noexcept {
    if (this != &other) {
        release();
        view_ = other.view_;
        other.view_ = {};
    }
    return *this;
}

void DeviceFluxGridStorage::allocate(int nx_faces, int ny_faces) {
    if (nx_faces <= 0 || ny_faces <= 0) {
        throw std::invalid_argument("DeviceFluxGridStorage::allocate: nx_faces, ny_faces must be positive");
    }
    if (view_.nx_faces == nx_faces && view_.ny_faces == ny_faces && view_.valid()) {
        return;
    }

    release();
    view_.nx_faces = nx_faces;
    view_.ny_faces = ny_faces;
    const std::size_t n = static_cast<std::size_t>(nx_faces) * static_cast<std::size_t>(ny_faces);

    const std::size_t bytes = n * sizeof(double);
    try {
        check_cuda(cudaMalloc(&view_.mass,   bytes), "cudaMalloc flux.mass");
        check_cuda(cudaMalloc(&view_.mom_x,  bytes), "cudaMalloc flux.mom_x");
        check_cuda(cudaMalloc(&view_.mom_y,  bytes), "cudaMalloc flux.mom_y");
        check_cuda(cudaMalloc(&view_.energy, bytes), "cudaMalloc flux.energy");
    } catch (...) {
        release();
        throw;
    }
}

void DeviceFluxGridStorage::release() noexcept {
    if (view_.mass)   cudaFree(view_.mass);
    if (view_.mom_x)  cudaFree(view_.mom_x);
    if (view_.mom_y)  cudaFree(view_.mom_y);
    if (view_.energy) cudaFree(view_.energy);
    view_ = {};
}

void DeviceFluxGridStorage::swap(DeviceFluxGridStorage& other) noexcept {
    using std::swap;
    swap(view_, other.view_);
}

void compute_fluxes_x_gpu(const reconstruct_gpu::HalfPredictView& half_pred,
                          DeviceFluxGridView Fx,
                          const GasConstants& gas,
                          SolverType solver) {
    const dim3 block(BX, BY);
    const dim3 grid_dim(static_cast<unsigned>((half_pred.nx_int + 1 + block.x - 1) / block.x),
                        static_cast<unsigned>((half_pred.ny_int + block.y - 1) / block.y));

    switch (solver) {
    case SolverType::HLL:
        compute_fluxes_x_kernel<SolverType::HLL><<<grid_dim, block>>>(half_pred, Fx, gas);
        break;
    case SolverType::HLLC:
        compute_fluxes_x_kernel<SolverType::HLLC><<<grid_dim, block>>>(half_pred, Fx, gas);
        break;
    case SolverType::Exact:
        compute_fluxes_x_kernel<SolverType::Exact><<<grid_dim, block>>>(half_pred, Fx, gas);
        break;
    }
    check_cuda(cudaGetLastError(), "compute_fluxes_x_kernel launch");
}

void compute_fluxes_y_gpu(const reconstruct_gpu::HalfPredictView& half_pred,
                          DeviceFluxGridView Fy,
                          const GasConstants& gas,
                          SolverType solver) {
    const dim3 block(BX, BY);
    const dim3 grid_dim(static_cast<unsigned>((half_pred.nx_int + block.x - 1) / block.x),
                        static_cast<unsigned>((half_pred.ny_int + 1 + block.y - 1) / block.y));

    switch (solver) {
    case SolverType::HLL:
        compute_fluxes_y_kernel<SolverType::HLL><<<grid_dim, block>>>(half_pred, Fy, gas);
        break;
    case SolverType::HLLC:
        compute_fluxes_y_kernel<SolverType::HLLC><<<grid_dim, block>>>(half_pred, Fy, gas);
        break;
    case SolverType::Exact:
        compute_fluxes_y_kernel<SolverType::Exact><<<grid_dim, block>>>(half_pred, Fy, gas);
        break;
    }
    check_cuda(cudaGetLastError(), "compute_fluxes_y_kernel launch");
}

}
