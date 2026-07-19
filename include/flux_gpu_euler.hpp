#pragma once

#include <cassert>
#include <cstddef>
#include <cuda_runtime.h>

#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "device_grid_euler.hpp"
#include "reconstruct_gpu_euler.hpp"
#include "types_euler.hpp"

namespace flux_gpu {

struct DeviceFluxGridView {
    int nx_faces = 0;
    int ny_faces = 0;

    double* mass = nullptr;
    double* mom_x = nullptr;
    double* mom_y = nullptr;
    double* energy = nullptr;

    HD __forceinline__ std::size_t index(int i, int j) const noexcept {
#ifndef __CUDA_ARCH__
        assert(i >= 0 && i < nx_faces);
        assert(j >= 0 && j < ny_faces);
#endif
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_faces)
             + static_cast<std::size_t>(i);
    }

    HD __forceinline__ void store(int i, int j, const Conserved& F) noexcept {
        const std::size_t k = index(i, j);
        mass[k] = F.rho;
        mom_x[k] = F.rhou;
        mom_y[k] = F.rhov;
        energy[k] = F.E;
    }

    HD bool valid() const noexcept {
        return nx_faces > 0 && ny_faces > 0 && mass && mom_x && mom_y && energy;
    }
};

class DeviceFluxGridStorage {
public:
    DeviceFluxGridStorage() = default;
    DeviceFluxGridStorage(int nx_faces, int ny_faces);
    ~DeviceFluxGridStorage();

    DeviceFluxGridStorage(const DeviceFluxGridStorage&) = delete;
    DeviceFluxGridStorage& operator=(const DeviceFluxGridStorage&) = delete;

    DeviceFluxGridStorage(DeviceFluxGridStorage&& other) noexcept;
    DeviceFluxGridStorage& operator=(DeviceFluxGridStorage&& other) noexcept;

    void allocate(int nx_faces, int ny_faces);
    void release() noexcept;
    void swap(DeviceFluxGridStorage& other) noexcept;

    DeviceFluxGridView view() const noexcept { return view_; }

private:
    DeviceFluxGridView view_{};
};

// The half-state view embeds its interior geometry (nx_int/i_begin/...), so the
// flux stage needs no separate base-grid argument -- matching MHD's
// compute_fluxes_*_gpu, whose half-state views likewise carry the geometry.
void compute_fluxes_x_gpu(const reconstruct_gpu::HalfPredictView& half_pred,
                          DeviceFluxGridView Fx,
                          const GasConstants& gas,
                          SolverType solver);

void compute_fluxes_y_gpu(const reconstruct_gpu::HalfPredictView& half_pred,
                          DeviceFluxGridView Fy,
                          const GasConstants& gas,
                          SolverType solver);

void update_gpu(DeviceGrid2D grid,
                DeviceGrid2D Unew,
                DeviceFluxGridView Fx,
                DeviceFluxGridView Fy,
                double dt);

}
