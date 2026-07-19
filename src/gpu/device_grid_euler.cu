#include "device_grid_euler.hpp"

#include <stdexcept>
#include <utility>

#include "cuda_check.hpp"

DeviceGrid2DStorage::DeviceGrid2DStorage(const HostGrid2D& h) {
    allocate_like(h);
    copy_from_host(h);
}

DeviceGrid2DStorage::~DeviceGrid2DStorage() {
    release();
}

DeviceGrid2DStorage::DeviceGrid2DStorage(DeviceGrid2DStorage&& other) noexcept {
    move_from(other);
}

DeviceGrid2DStorage& DeviceGrid2DStorage::operator=(DeviceGrid2DStorage&& other) noexcept {
    if (this != &other) {
        release();
        move_from(other);
    }
    return *this;
}

void DeviceGrid2DStorage::allocate(int nx, int ny, int ng,
                                   double x_min, double x_max,
                                   double y_min, double y_max) {
    release();

    grid_.nx_ = nx;
    grid_.ny_ = ny;
    grid_.ng_ = ng;
    grid_.x_min_ = x_min;
    grid_.x_max_ = x_max;
    grid_.y_min_ = y_min;
    grid_.y_max_ = y_max;
    grid_.dx_ = (x_max - x_min) / static_cast<double>(nx);
    grid_.dy_ = (y_max - y_min) / static_cast<double>(ny);

    bytes_per_field_ = grid_.num_cells_total() * sizeof(double);

    try {
        check_cuda(cudaMalloc(&grid_.rho_,  bytes_per_field_), "cudaMalloc(rho)");
        check_cuda(cudaMalloc(&grid_.rhou_, bytes_per_field_), "cudaMalloc(rhou)");
        check_cuda(cudaMalloc(&grid_.rhov_, bytes_per_field_), "cudaMalloc(rhov)");
        check_cuda(cudaMalloc(&grid_.E_,    bytes_per_field_), "cudaMalloc(E)");
    } catch (...) {
        release();
        throw;
    }
}

void DeviceGrid2DStorage::allocate_like(const HostGrid2D& h) {
    allocate(h.nx(), h.ny(), h.ng(), h.x_min(), h.x_max(), h.y_min(), h.y_max());
}

void DeviceGrid2DStorage::release() noexcept {
    if (grid_.rho_)  cudaFree(grid_.rho_);
    if (grid_.rhou_) cudaFree(grid_.rhou_);
    if (grid_.rhov_) cudaFree(grid_.rhov_);
    if (grid_.E_)    cudaFree(grid_.E_);
    grid_.rho_ = grid_.rhou_ = grid_.rhov_ = grid_.E_ = nullptr;
    bytes_per_field_ = 0;
}

void DeviceGrid2DStorage::swap(DeviceGrid2DStorage& other) noexcept {
    using std::swap;
    swap(grid_, other.grid_);
    swap(bytes_per_field_, other.bytes_per_field_);
}

void DeviceGrid2DStorage::copy_from_host(const HostGrid2D& h) {
    const std::size_t bytes = h.num_cells_total() * sizeof(double);
    check_cuda(cudaMemcpy(grid_.rho_,  h.rho_data ().data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D rho");
    check_cuda(cudaMemcpy(grid_.rhou_, h.rhou_data().data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D rhou");
    check_cuda(cudaMemcpy(grid_.rhov_, h.rhov_data().data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D rhov");
    check_cuda(cudaMemcpy(grid_.E_,    h.E_data   ().data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D E");
}

void DeviceGrid2DStorage::copy_to_host(HostGrid2D& h) const {
    const std::size_t bytes = h.num_cells_total() * sizeof(double);
    check_cuda(cudaMemcpy(h.rho_data ().data(), grid_.rho_,  bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H rho");
    check_cuda(cudaMemcpy(h.rhou_data().data(), grid_.rhou_, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H rhou");
    check_cuda(cudaMemcpy(h.rhov_data().data(), grid_.rhov_, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H rhov");
    check_cuda(cudaMemcpy(h.E_data   ().data(), grid_.E_,    bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H E");
}

void DeviceGrid2DStorage::move_from(DeviceGrid2DStorage& other) noexcept {
    grid_ = other.grid_;
    bytes_per_field_ = other.bytes_per_field_;

    other.grid_ = DeviceGrid2D{};
    other.bytes_per_field_ = 0;
}
