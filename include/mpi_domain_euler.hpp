#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

#include "config_euler.hpp"
#include "domain_euler.hpp"

struct MpiDomain2D {
    int rank = 0;
    int size = 1;
    int px = 1, py = 1;
    int rank_x = 0, rank_y = 0;
    int west  = MPI_PROC_NULL;
    int east  = MPI_PROC_NULL;
    int south = MPI_PROC_NULL;
    int north = MPI_PROC_NULL;
    Subdomain2D subdomain;
    MPI_Comm cart_comm = MPI_COMM_NULL;

    std::vector<int> all_nx_local;
    std::vector<int> all_ny_local;
    std::vector<int> all_i_offset;
    std::vector<int> all_j_offset;
};

inline MpiDomain2D make_mpi_domain_2d(const Config& cfg, int rank, int size,
                                       MPI_Comm comm) {
    MpiDomain2D dom;
    dom.rank = rank;
    dom.size = size;

    if (cfg.mpi_px <= 0 || cfg.mpi_py <= 0) {
        throw std::runtime_error(
            "MPI decomposition must be specified explicitly: pass --mpi-px and --mpi-py (both > 0).");
    }
    if (cfg.mpi_px * cfg.mpi_py != size) {
        throw std::runtime_error(
            "MPI decomposition mismatch: --mpi-px * --mpi-py = " +
            std::to_string(cfg.mpi_px * cfg.mpi_py) + " but communicator size = " +
            std::to_string(size));
    }
    int dims[2] = {cfg.mpi_py, cfg.mpi_px};
    dom.py = dims[0];
    dom.px = dims[1];

    int periods[2] = {0, 0};
    MPI_Cart_create(comm, 2, dims, periods, 0, &dom.cart_comm);

    int coords[2];
    MPI_Cart_coords(dom.cart_comm, rank, 2, coords);
    dom.rank_y = coords[0];
    dom.rank_x = coords[1];

    MPI_Cart_shift(dom.cart_comm, 0, 1, &dom.south, &dom.north);
    MPI_Cart_shift(dom.cart_comm, 1, 1, &dom.west,  &dom.east);

    auto lsize = [](int n, int p, int r) { return n / p + (r < n % p ? 1 : 0); };
    auto loff  = [](int n, int p, int r) { return r * (n / p) + std::min(r, n % p); };

    const int nx_local = lsize(cfg.nx, dom.px, dom.rank_x);
    const int ny_local = lsize(cfg.ny, dom.py, dom.rank_y);
    const int i_offset = loff(cfg.nx, dom.px, dom.rank_x);
    const int j_offset = loff(cfg.ny, dom.py, dom.rank_y);

    Subdomain2D& sub = dom.subdomain;
    sub.nx_global = cfg.nx;
    sub.ny_global = cfg.ny;
    sub.nx_local  = nx_local;
    sub.ny_local  = ny_local;
    sub.ng        = cfg.ng;
    sub.i_offset  = i_offset;
    sub.j_offset  = j_offset;
    sub.owns_xmin_boundary = (dom.rank_x == 0);
    sub.owns_xmax_boundary = (dom.rank_x == dom.px - 1);
    sub.owns_ymin_boundary = (dom.rank_y == 0);
    sub.owns_ymax_boundary = (dom.rank_y == dom.py - 1);
    sub.dx    = (cfg.x_max - cfg.x_min) / static_cast<double>(cfg.nx);
    sub.dy    = (cfg.y_max - cfg.y_min) / static_cast<double>(cfg.ny);
    sub.x_min = cfg.x_min + static_cast<double>(i_offset) * sub.dx;
    sub.x_max = sub.x_min + static_cast<double>(nx_local) * sub.dx;
    sub.y_min = cfg.y_min + static_cast<double>(j_offset) * sub.dy;
    sub.y_max = sub.y_min + static_cast<double>(ny_local) * sub.dy;

    // Serial-exact grid spacing, carried on the subdomain (mirrors the
    // PATTERN of mpi_domain_mhd.hpp: sub carries the spacing verbatim, the
    // solver constructs with it as-is; MHD needs no round-trip because
    // MHDGrid2D's WithSpacing ctor never re-derives spacing).
    // HostGrid2D::from_spacing re-derives dx/dy from the
    // box extents, so the serial grid's effective spacing is this one-time
    // round-trip of the nominal dx/dy through the GLOBAL geometry. A rank-local
    // re-derivation can land one ulp away (measured: shockbubble 128x64 at
    // --mpi-py 4, rank 3's dy), shifting dt on that rank alone and breaking
    // serial parity. Storing the round-tripped value here lets both MPI solvers
    // build their grids verbatim via with_exact_spacing. The subdomain box
    // extents above keep the nominal spacing (identical to the serial
    // make_serial_subdomain values); only dx/dy carry the round-trip.
    sub.dx = ((cfg.x_min + cfg.nx * sub.dx) - cfg.x_min) / static_cast<double>(cfg.nx);
    sub.dy = ((cfg.y_min + cfg.ny * sub.dy) - cfg.y_min) / static_cast<double>(cfg.ny);

    dom.all_nx_local.resize(size);
    dom.all_ny_local.resize(size);
    dom.all_i_offset.resize(size);
    dom.all_j_offset.resize(size);
    int local_info[4] = {nx_local, ny_local, i_offset, j_offset};
    std::vector<int> all_info(static_cast<std::size_t>(size) * 4);
    MPI_Allgather(local_info, 4, MPI_INT, all_info.data(), 4, MPI_INT, dom.cart_comm);
    for (int r = 0; r < size; ++r) {
        dom.all_nx_local[r] = all_info[r * 4 + 0];
        dom.all_ny_local[r] = all_info[r * 4 + 1];
        dom.all_i_offset[r] = all_info[r * 4 + 2];
        dom.all_j_offset[r] = all_info[r * 4 + 3];
    }

    return dom;
}
