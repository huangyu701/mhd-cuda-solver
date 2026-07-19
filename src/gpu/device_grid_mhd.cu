#include "device_grid_mhd.hpp"

#include <stdexcept>
#include <utility>

#include "cuda_check.hpp"

DeviceMHDGrid2DStorage::DeviceMHDGrid2DStorage(const MHDGrid2D& h) {
    allocate_like(h);
    copy_from_host(h);
}

DeviceMHDGrid2DStorage::~DeviceMHDGrid2DStorage() { release(); }

DeviceMHDGrid2DStorage::DeviceMHDGrid2DStorage(DeviceMHDGrid2DStorage&& other) noexcept {
    move_from(other);
}

DeviceMHDGrid2DStorage& DeviceMHDGrid2DStorage::operator=(DeviceMHDGrid2DStorage&& other) noexcept {
    if (this != &other) {
        release();
        move_from(other);
    }
    return *this;
}

void DeviceMHDGrid2DStorage::allocate(int nx, int ny, int ng,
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
        check_cuda(cudaMalloc(&grid_.rho_, bytes_per_field_), "cudaMalloc(rho)");
        check_cuda(cudaMalloc(&grid_.mx_,  bytes_per_field_), "cudaMalloc(mx)");
        check_cuda(cudaMalloc(&grid_.my_,  bytes_per_field_), "cudaMalloc(my)");
        check_cuda(cudaMalloc(&grid_.mz_,  bytes_per_field_), "cudaMalloc(mz)");
        check_cuda(cudaMalloc(&grid_.by_,  bytes_per_field_), "cudaMalloc(by)");
        check_cuda(cudaMalloc(&grid_.bz_,  bytes_per_field_), "cudaMalloc(bz)");
        check_cuda(cudaMalloc(&grid_.E_,   bytes_per_field_), "cudaMalloc(E)");
        check_cuda(cudaMalloc(&grid_.bx_,  bytes_per_field_), "cudaMalloc(bx)");
        check_cuda(cudaMalloc(&grid_.psi_, bytes_per_field_), "cudaMalloc(psi)");
    } catch (...) {
        release();
        throw;
    }
}

void DeviceMHDGrid2DStorage::allocate_like(const MHDGrid2D& h) {
    allocate(h.nx(), h.ny(), h.ng(), h.x_min(), h.x_max(), h.y_min(), h.y_max());
}

void DeviceMHDGrid2DStorage::release() noexcept {
    if (grid_.rho_) cudaFree(grid_.rho_);
    if (grid_.mx_ ) cudaFree(grid_.mx_ );
    if (grid_.my_ ) cudaFree(grid_.my_ );
    if (grid_.mz_ ) cudaFree(grid_.mz_ );
    if (grid_.by_ ) cudaFree(grid_.by_ );
    if (grid_.bz_ ) cudaFree(grid_.bz_ );
    if (grid_.E_  ) cudaFree(grid_.E_  );
    if (grid_.bx_ ) cudaFree(grid_.bx_ );
    if (grid_.psi_) cudaFree(grid_.psi_);
    grid_.rho_ = grid_.mx_ = grid_.my_ = grid_.mz_ = nullptr;
    grid_.by_  = grid_.bz_ = grid_.E_  = grid_.bx_ = grid_.psi_ = nullptr;
    bytes_per_field_ = 0;
}

void DeviceMHDGrid2DStorage::swap(DeviceMHDGrid2DStorage& other) noexcept {
    using std::swap;
    swap(grid_, other.grid_);
    swap(bytes_per_field_, other.bytes_per_field_);
}

void DeviceMHDGrid2DStorage::copy_from_host(const MHDGrid2D& h) {
    const std::size_t bytes = grid_.num_cells_total() * sizeof(double);
    check_cuda(cudaMemcpy(grid_.rho_, h.rho_data().data(), bytes, cudaMemcpyHostToDevice), "H2D rho");
    check_cuda(cudaMemcpy(grid_.mx_,  h.mx_data ().data(), bytes, cudaMemcpyHostToDevice), "H2D mx");
    check_cuda(cudaMemcpy(grid_.my_,  h.my_data ().data(), bytes, cudaMemcpyHostToDevice), "H2D my");
    check_cuda(cudaMemcpy(grid_.mz_,  h.mz_data ().data(), bytes, cudaMemcpyHostToDevice), "H2D mz");
    check_cuda(cudaMemcpy(grid_.by_,  h.by_data ().data(), bytes, cudaMemcpyHostToDevice), "H2D by");
    check_cuda(cudaMemcpy(grid_.bz_,  h.bz_data ().data(), bytes, cudaMemcpyHostToDevice), "H2D bz");
    check_cuda(cudaMemcpy(grid_.E_,   h.E_data  ().data(), bytes, cudaMemcpyHostToDevice), "H2D E");
    check_cuda(cudaMemcpy(grid_.bx_,  h.bx_data ().data(), bytes, cudaMemcpyHostToDevice), "H2D bx");
    check_cuda(cudaMemcpy(grid_.psi_, h.psi_data().data(), bytes, cudaMemcpyHostToDevice), "H2D psi");
}

void DeviceMHDGrid2DStorage::copy_to_host(MHDGrid2D& h) const {
    const std::size_t bytes = grid_.num_cells_total() * sizeof(double);
    check_cuda(cudaMemcpy(h.rho_data().data(), grid_.rho_, bytes, cudaMemcpyDeviceToHost), "D2H rho");
    check_cuda(cudaMemcpy(h.mx_data ().data(), grid_.mx_,  bytes, cudaMemcpyDeviceToHost), "D2H mx");
    check_cuda(cudaMemcpy(h.my_data ().data(), grid_.my_,  bytes, cudaMemcpyDeviceToHost), "D2H my");
    check_cuda(cudaMemcpy(h.mz_data ().data(), grid_.mz_,  bytes, cudaMemcpyDeviceToHost), "D2H mz");
    check_cuda(cudaMemcpy(h.by_data ().data(), grid_.by_,  bytes, cudaMemcpyDeviceToHost), "D2H by");
    check_cuda(cudaMemcpy(h.bz_data ().data(), grid_.bz_,  bytes, cudaMemcpyDeviceToHost), "D2H bz");
    check_cuda(cudaMemcpy(h.E_data  ().data(), grid_.E_,   bytes, cudaMemcpyDeviceToHost), "D2H E");
    check_cuda(cudaMemcpy(h.bx_data ().data(), grid_.bx_,  bytes, cudaMemcpyDeviceToHost), "D2H bx");
    check_cuda(cudaMemcpy(h.psi_data().data(), grid_.psi_, bytes, cudaMemcpyDeviceToHost), "D2H psi");
}

void DeviceMHDGrid2DStorage::move_from(DeviceMHDGrid2DStorage& other) noexcept {
    grid_ = other.grid_;
    bytes_per_field_ = other.bytes_per_field_;
    other.grid_ = DeviceMHDGrid2D{};
    other.bytes_per_field_ = 0;
}
