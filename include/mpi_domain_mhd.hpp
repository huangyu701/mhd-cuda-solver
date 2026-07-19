#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

#include "config_mhd.hpp"
#include "domain_mhd.hpp"

// MHD Cartesian-topology decomposition. Pairs with Euler's mpi_domain_euler.hpp
// (MpiDomain2D); the local extents nest in a SubdomainMHD2D so the serial and MPI
// paths share the same subdomain plumbing. The one MHD-specific bit is the
// per-case periodicity: periodic cases put the periodicity in the Cart topology,
// while Brio-Wu is non-periodic (outflow) in x so its x ghosts come from the BC.
struct MpiDomainMHD2D {
    int rank = 0;
    int size = 1;
    int px = 1, py = 1;
    int rank_x = 0, rank_y = 0;
    int west  = MPI_PROC_NULL;
    int east  = MPI_PROC_NULL;
    int south = MPI_PROC_NULL;
    int north = MPI_PROC_NULL;
    SubdomainMHD2D subdomain;
    MPI_Comm cart_comm = MPI_COMM_NULL;

    std::vector<int> all_nx_local;
    std::vector<int> all_ny_local;
    std::vector<int> all_i_offset;
    std::vector<int> all_j_offset;
};

inline MpiDomainMHD2D make_mpi_domain_2d(const ConfigMHD& cfg, int rank, int size,
                                         MPI_Comm comm) {
    MpiDomainMHD2D dom;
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

    // periods[0] = y, periods[1] = x. Brio-Wu is outflow (non-periodic) in x; a
    // non-periodic Cart dimension makes MPI_Cart_shift return MPI_PROC_NULL at the
    // physical x boundary so those ghosts are filled by the outflow BC instead of
    // a halo exchange. (Euler always uses periods={0,0} + physical BC; the MHD
    // cases are periodic so the periodicity lives in the topology.)
    const int periodic_x = (cfg.case_type == MHDCaseType::BrioWu) ? 0 : 1;
    int periods[2] = {1, periodic_x};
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

    SubdomainMHD2D& sub = dom.subdomain;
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
    // Use the global dx/dy verbatim (not recomputed from local extents) so every
    // rank's grid spacing matches serial bit-for-bit -> reproducible dt.
    sub.dx    = (cfg.x_max - cfg.x_min) / static_cast<double>(cfg.nx);
    sub.dy    = (cfg.y_max - cfg.y_min) / static_cast<double>(cfg.ny);
    sub.x_min = cfg.x_min + static_cast<double>(i_offset) * sub.dx;
    sub.x_max = sub.x_min + static_cast<double>(nx_local) * sub.dx;
    sub.y_min = cfg.y_min + static_cast<double>(j_offset) * sub.dy;
    sub.y_max = sub.y_min + static_cast<double>(ny_local) * sub.dy;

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
