#pragma once

#include <cassert>
#include <cstddef>
#include <cuda_runtime.h>
#include <utility>

#include "host_grid_mhd.hpp"
#include "types_mhd.hpp"
#include "types.hpp"

class DeviceMHDGrid2D {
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
    double* mx_  = nullptr;
    double* my_  = nullptr;
    double* mz_  = nullptr;
    double* by_  = nullptr;
    double* bz_  = nullptr;
    double* E_   = nullptr;
    double* bx_  = nullptr;
    double* psi_ = nullptr;

    HD int nx() const noexcept { return nx_; }
    HD int ny() const noexcept { return ny_; }
    HD int ng() const noexcept { return ng_; }

    HD int total_nx() const noexcept { return nx_ + 2 * ng_; }
    HD int total_ny() const noexcept { return ny_ + 2 * ng_; }
    HD std::size_t num_cells_total() const noexcept {
        return static_cast<std::size_t>(total_nx())
             * static_cast<std::size_t>(total_ny());
    }

    HD int i_begin() const noexcept { return ng_; }
    HD int i_end()   const noexcept { return ng_ + nx_; }
    HD int j_begin() const noexcept { return ng_; }
    HD int j_end()   const noexcept { return ng_ + ny_; }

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
#ifndef __CUDA_ARCH__
        const int ny_tot = total_ny();
        assert(i >= 0 && i < nx_tot);
        assert(j >= 0 && j < ny_tot);
        (void)ny_tot;
#endif
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_tot)
             + static_cast<std::size_t>(i);
    }

    HD __forceinline__ MHDCons load(int i, int j) const noexcept {
        const std::size_t k = flat_index(i, j);
        return MHDCons{rho_[k], mx_[k], my_[k], mz_[k],
                       E_[k],   bx_[k], by_[k],
                       bz_[k],  psi_[k]};
    }
    HD __forceinline__ void store(int i, int j, const MHDCons& U) noexcept {
        const std::size_t k = flat_index(i, j);
        rho_[k] = U.rho; mx_[k] = U.mx; my_[k] = U.my; mz_[k] = U.mz;
        by_[k]  = U.by;  bz_[k] = U.bz; E_[k]  = U.E;
        bx_[k]  = U.bx;  psi_[k] = U.psi;
    }

    HD bool valid() const noexcept {
        return rho_ && mx_ && my_ && mz_ && by_ && bz_ && E_ && bx_ && psi_;
    }
};

class DeviceMHDGrid2DStorage {
public:
    DeviceMHDGrid2DStorage() = default;
    explicit DeviceMHDGrid2DStorage(const MHDGrid2D& h);
    ~DeviceMHDGrid2DStorage();

    DeviceMHDGrid2DStorage(const DeviceMHDGrid2DStorage&) = delete;
    DeviceMHDGrid2DStorage& operator=(const DeviceMHDGrid2DStorage&) = delete;

    DeviceMHDGrid2DStorage(DeviceMHDGrid2DStorage&& other) noexcept;
    DeviceMHDGrid2DStorage& operator=(DeviceMHDGrid2DStorage&& other) noexcept;

    void allocate(int nx, int ny, int ng,
                  double x_min, double x_max,
                  double y_min, double y_max);
    void allocate_like(const MHDGrid2D& h);
    void release() noexcept;
    void swap(DeviceMHDGrid2DStorage& other) noexcept;

    void copy_from_host(const MHDGrid2D& h);
    void copy_to_host(MHDGrid2D& h) const;

    DeviceMHDGrid2D view() const noexcept { return grid_; }

private:
    DeviceMHDGrid2D grid_{};
    std::size_t bytes_per_field_ = 0;

    void move_from(DeviceMHDGrid2DStorage& other) noexcept;
};
