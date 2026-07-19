#pragma once

#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "types_euler.hpp"

class HostGrid2D {
public:
    HostGrid2D() = default;

    HostGrid2D(int nx, int ny, int ng,
               double x_min, double x_max,
               double y_min, double y_max)
        : nx_(nx), ny_(ny), ng_(ng),
          x_min_(x_min), x_max_(x_max), y_min_(y_min), y_max_(y_max),
          dx_((x_max - x_min) / static_cast<double>(nx)),
          dy_((y_max - y_min) / static_cast<double>(ny)) {
        allocate_storage();
    }

    static HostGrid2D from_spacing(int nx, int ny, int ng,
                                   double x_min, double y_min,
                                   double dx, double dy) {
        return HostGrid2D(nx, ny, ng, x_min, x_min + nx * dx, y_min, y_min + ny * dy);
    }

    // Verbatim-spacing factory (mirrors MHDGrid2D's WithSpacing constructor):
    // stores dx/dy exactly as passed instead of re-deriving them from the box
    // extents like from_spacing does. The MPI solvers use this to give every
    // rank the serial grid's spacing bit-for-bit -- the box round trip can land
    // one ulp away when x_min/y_min carry a rank offset.
    static HostGrid2D with_exact_spacing(int nx, int ny, int ng,
                                         double x_min, double y_min,
                                         double dx, double dy) {
        HostGrid2D g(nx, ny, ng, x_min, x_min + nx * dx, y_min, y_min + ny * dy);
        g.dx_ = dx;
        g.dy_ = dy;
        return g;
    }

    void swap(HostGrid2D& other) noexcept {
        using std::swap;

        swap(nx_, other.nx_);
        swap(ny_, other.ny_);
        swap(ng_, other.ng_);

        swap(x_min_, other.x_min_);
        swap(x_max_, other.x_max_);
        swap(y_min_, other.y_min_);
        swap(y_max_, other.y_max_);

        swap(dx_, other.dx_);
        swap(dy_, other.dy_);

        swap(rho_,  other.rho_);
        swap(rhou_, other.rhou_);
        swap(rhov_, other.rhov_);
        swap(E_,    other.E_);
    }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int ng() const { return ng_; }

    int total_nx() const { return nx_ + 2 * ng_; }
    int total_ny() const { return ny_ + 2 * ng_; }

    std::size_t num_cells_total() const {
        return static_cast<std::size_t>(total_nx()) *
               static_cast<std::size_t>(total_ny());
    }

    int i_begin() const { return ng_; }
    int i_end()   const { return ng_ + nx_; }
    int j_begin() const { return ng_; }
    int j_end()   const { return ng_ + ny_; }

    double x_min() const { return x_min_; }
    double x_max() const { return x_max_; }
    double y_min() const { return y_min_; }
    double y_max() const { return y_max_; }

    double dx() const { return dx_; }
    double dy() const { return dy_; }

    double x_center(int i) const {
        return x_min_ + (static_cast<double>(i - ng_) + 0.5) * dx_;
    }

    double y_center(int j) const {
        return y_min_ + (static_cast<double>(j - ng_) + 0.5) * dy_;
    }

    std::size_t flat_index(int i, int j) const {
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(total_nx())
             + static_cast<std::size_t>(i);
    }

    double&       rho (int i, int j)       { return rho_ [flat_index(i, j)]; }
    double&       rhou(int i, int j)       { return rhou_[flat_index(i, j)]; }
    double&       rhov(int i, int j)       { return rhov_[flat_index(i, j)]; }
    double&       E   (int i, int j)       { return E_   [flat_index(i, j)]; }
    const double& rho (int i, int j) const { return rho_ [flat_index(i, j)]; }
    const double& rhou(int i, int j) const { return rhou_[flat_index(i, j)]; }
    const double& rhov(int i, int j) const { return rhov_[flat_index(i, j)]; }
    const double& E   (int i, int j) const { return E_   [flat_index(i, j)]; }

    Conserved load(int i, int j) const {
        const std::size_t k = flat_index(i, j);
        return Conserved{rho_[k], rhou_[k], rhov_[k], E_[k]};
    }

    void store(int i, int j, const Conserved& U) {
        const std::size_t k = flat_index(i, j);
        rho_[k]  = U.rho;
        rhou_[k] = U.rhou;
        rhov_[k] = U.rhov;
        E_[k]    = U.E;
    }

    std::vector<double>&       rho_data ()       { return rho_;  }
    std::vector<double>&       rhou_data()       { return rhou_; }
    std::vector<double>&       rhov_data()       { return rhov_; }
    std::vector<double>&       E_data   ()       { return E_;    }
    const std::vector<double>& rho_data () const { return rho_;  }
    const std::vector<double>& rhou_data() const { return rhou_; }
    const std::vector<double>& rhov_data() const { return rhov_; }
    const std::vector<double>& E_data   () const { return E_;    }

private:
    void allocate_storage() {
        if (nx_ <= 0 || ny_ <= 0 || ng_ < 0) {
            throw std::runtime_error("HostGrid2D geometry is invalid.");
        }
        const std::size_t n = num_cells_total();
        rho_ .assign(n, 0.0);
        rhou_.assign(n, 0.0);
        rhov_.assign(n, 0.0);
        E_   .assign(n, 0.0);
    }

    int nx_ = 0;
    int ny_ = 0;
    int ng_ = 0;

    double x_min_ = 0.0;
    double x_max_ = 1.0;
    double y_min_ = 0.0;
    double y_max_ = 1.0;

    double dx_ = 0.0;
    double dy_ = 0.0;

    std::vector<double> rho_;
    std::vector<double> rhou_;
    std::vector<double> rhov_;
    std::vector<double> E_;
};
