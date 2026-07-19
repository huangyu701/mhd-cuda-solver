#pragma once

#include <cassert>
#include <cstddef>
#include <cuda_runtime.h>
#include <utility>

#include "host_grid_euler.hpp"
#include "types_euler.hpp"

class DeviceGrid2D {
public:
    int nx_ = 0;
    int ny_ = 0;
    int ng_ = 0;

    double x_min_ = 0.0;
    double x_max_ = 1.0;
    double y_min_ = 0.0;
    double y_max_ = 1.0;
    double dx_ = 0.0;
    double dy_ = 0.0;

    double* rho_ = nullptr;
    double* rhou_ = nullptr;
    double* rhov_ = nullptr;
    double* E_ = nullptr;

    HD int nx() const noexcept { return nx_; }
    HD int ny() const noexcept { return ny_; }
    HD int ng() const noexcept { return ng_; }

    HD int total_nx() const noexcept { return nx_ + 2 * ng_; }
    HD int total_ny() const noexcept { return ny_ + 2 * ng_; }
    HD std::size_t num_cells_total() const noexcept {
        return static_cast<std::size_t>(total_nx()) * static_cast<std::size_t>(total_ny());
    }

    HD int i_begin() const noexcept { return ng_; }
    HD int i_end() const noexcept { return ng_ + nx_; }
    HD int j_begin() const noexcept { return ng_; }
    HD int j_end() const noexcept { return ng_ + ny_; }

    HD double x_min() const noexcept { return x_min_; }
    HD double x_max() const noexcept { return x_max_; }
    HD double y_min() const noexcept { return y_min_; }
    HD double y_max() const noexcept { return y_max_; }
    HD double dx() const noexcept { return dx_; }
    HD double dy() const noexcept { return dy_; }

    HD double x_center(int i) const noexcept {
        return x_min_ + (static_cast<double>(i - ng_) + 0.5) * dx_;
    }
    HD double y_center(int j) const noexcept {
        return y_min_ + (static_cast<double>(j - ng_) + 0.5) * dy_;
    }

    HD __forceinline__ std::size_t flat_index(int i, int j) const noexcept {
        const int nx_tot = total_nx();
        const int ny_tot = total_ny();
#ifndef __CUDA_ARCH__
        assert(i >= 0 && i < nx_tot);
        assert(j >= 0 && j < ny_tot);
#endif
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_tot)
             + static_cast<std::size_t>(i);
    }

    HD double& rho(int i, int j) noexcept { return rho_[flat_index(i, j)]; }
    HD double& rhou(int i, int j) noexcept { return rhou_[flat_index(i, j)]; }
    HD double& rhov(int i, int j) noexcept { return rhov_[flat_index(i, j)]; }
    HD double& E(int i, int j) noexcept { return E_[flat_index(i, j)]; }

    HD const double& rho(int i, int j) const noexcept { return rho_[flat_index(i, j)]; }
    HD const double& rhou(int i, int j) const noexcept { return rhou_[flat_index(i, j)]; }
    HD const double& rhov(int i, int j) const noexcept { return rhov_[flat_index(i, j)]; }
    HD const double& E(int i, int j) const noexcept { return E_[flat_index(i, j)]; }

    HD __forceinline__ Conserved load(int i, int j) const noexcept {
        const std::size_t k = flat_index(i, j);
        return Conserved{rho_[k], rhou_[k], rhov_[k], E_[k]};
    }

    HD __forceinline__ void store(int i, int j, const Conserved& U) noexcept {
        const std::size_t k = flat_index(i, j);
        rho_[k] = U.rho;
        rhou_[k] = U.rhou;
        rhov_[k] = U.rhov;
        E_[k] = U.E;
    }

    HD bool valid() const noexcept { return rho_ && rhou_ && rhov_ && E_; }
};

class DeviceGrid2DStorage {
public:
    DeviceGrid2DStorage() = default;
    explicit DeviceGrid2DStorage(const HostGrid2D& h);
    ~DeviceGrid2DStorage();

    DeviceGrid2DStorage(const DeviceGrid2DStorage&) = delete;
    DeviceGrid2DStorage& operator=(const DeviceGrid2DStorage&) = delete;

    DeviceGrid2DStorage(DeviceGrid2DStorage&& other) noexcept;
    DeviceGrid2DStorage& operator=(DeviceGrid2DStorage&& other) noexcept;

    void allocate(int nx, int ny, int ng,
                  double x_min, double x_max,
                  double y_min, double y_max);
    void allocate_like(const HostGrid2D& h);
    void release() noexcept;
    void swap(DeviceGrid2DStorage& other) noexcept;

    void copy_from_host(const HostGrid2D& h);
    void copy_to_host(HostGrid2D& h) const;

    DeviceGrid2D view() const noexcept { return grid_; }

private:
    DeviceGrid2D grid_{};
    std::size_t bytes_per_field_ = 0;

    void move_from(DeviceGrid2DStorage& other) noexcept;
};
