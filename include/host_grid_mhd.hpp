#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "types_mhd.hpp"

class MHDGrid2D {
public:
    MHDGrid2D(int nx, int ny, int ng,
              double x_min, double x_max,
              double y_min, double y_max)
        : nx_(nx), ny_(ny), ng_(ng),
          x_min_(x_min), x_max_(x_max),
          y_min_(y_min), y_max_(y_max),
          dx_((x_max - x_min) / nx),
          dy_((y_max - y_min) / ny),
          stride_x_(nx + 2*ng),
          total_(static_cast<std::size_t>(nx + 2*ng) * (ny + 2*ng)),
          rho_(total_, 0.0),  mx_(total_, 0.0),  my_(total_, 0.0),
          mz_(total_, 0.0),   E_(total_, 0.0),   bx_(total_, 0.0),
          by_(total_, 0.0),   bz_(total_, 0.0),  psi_(total_, 0.0) {}

    // Tag for the explicit-spacing constructor below.
    struct WithSpacing {};

    // Construct with caller-provided cell spacing instead of deriving it from
    // the box extents. The MPI solver uses this so every rank's local grid
    // carries the *global* dx/dy bit-for-bit: recomputing (x_max-x_min)/nx_local
    // per rank can round differently from the global 1/nx (by up to a couple of
    // ULP, depending on offset and block size), which perturbs dt and dt/dx and
    // breaks serial/MPI bit-reproducibility at flux-divergence-nonzero cells.
    MHDGrid2D(int nx, int ny, int ng,
              double x_min, double y_min,
              double dx, double dy, WithSpacing)
        : nx_(nx), ny_(ny), ng_(ng),
          x_min_(x_min), x_max_(x_min + nx * dx),
          y_min_(y_min), y_max_(y_min + ny * dy),
          dx_(dx), dy_(dy),
          stride_x_(nx + 2*ng),
          total_(static_cast<std::size_t>(nx + 2*ng) * (ny + 2*ng)),
          rho_(total_, 0.0),  mx_(total_, 0.0),  my_(total_, 0.0),
          mz_(total_, 0.0),   E_(total_, 0.0),   bx_(total_, 0.0),
          by_(total_, 0.0),   bz_(total_, 0.0),  psi_(total_, 0.0) {}

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int ng() const { return ng_; }
    int i_begin() const { return ng_; }
    int i_end()   const { return ng_ + nx_; }
    int j_begin() const { return ng_; }
    int j_end()   const { return ng_ + ny_; }
    int stride_x() const { return stride_x_; }
    int total_nx() const { return stride_x_; }
    int total_ny() const { return ny_ + 2*ng_; }
    double dx() const { return dx_; }
    double dy() const { return dy_; }
    double x_min() const { return x_min_; }
    double x_max() const { return x_max_; }
    double y_min() const { return y_min_; }
    double y_max() const { return y_max_; }
    double x_center(int i) const { return x_min_ + (i - ng_ + 0.5) * dx_; }
    double y_center(int j) const { return y_min_ + (j - ng_ + 0.5) * dy_; }

    std::size_t flat_index(int i, int j) const {
        return static_cast<std::size_t>(j) * stride_x_ + i;
    }

    std::vector<double>& rho_data() { return rho_; }
    std::vector<double>& mx_data()  { return mx_;  }
    std::vector<double>& my_data()  { return my_;  }
    std::vector<double>& mz_data()  { return mz_;  }
    std::vector<double>& by_data()  { return by_;  }
    std::vector<double>& bz_data()  { return bz_;  }
    std::vector<double>& E_data()   { return E_;   }
    std::vector<double>& bx_data()  { return bx_;  }
    std::vector<double>& psi_data() { return psi_; }
    const std::vector<double>& rho_data() const { return rho_; }
    const std::vector<double>& mx_data()  const { return mx_;  }
    const std::vector<double>& my_data()  const { return my_;  }
    const std::vector<double>& mz_data()  const { return mz_;  }
    const std::vector<double>& by_data()  const { return by_;  }
    const std::vector<double>& bz_data()  const { return bz_;  }
    const std::vector<double>& E_data()   const { return E_;   }
    const std::vector<double>& bx_data()  const { return bx_;  }
    const std::vector<double>& psi_data() const { return psi_; }

    void swap(MHDGrid2D& other) noexcept {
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
        swap(stride_x_, other.stride_x_);
        swap(total_, other.total_);

        rho_.swap(other.rho_); mx_.swap(other.mx_); my_.swap(other.my_);
        mz_.swap(other.mz_);   by_.swap(other.by_); bz_.swap(other.bz_);
        E_.swap(other.E_);     bx_.swap(other.bx_); psi_.swap(other.psi_);
    }

private:
    int nx_, ny_, ng_;
    double x_min_, x_max_, y_min_, y_max_;
    double dx_, dy_;
    int stride_x_;
    std::size_t total_;
    std::vector<double> rho_, mx_, my_, mz_, E_, bx_, by_, bz_, psi_;
};
