#include "advance_gpu_euler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "cuda_check.hpp"
#include "euler.hpp"
#include "limiters_euler.hpp"
#include "reconstruct_gpu_euler.hpp"
#include "riemann_euler.hpp"

namespace advance_gpu {
namespace {

constexpr int kWarpSize = 32;
constexpr int kBx = 32;
constexpr int kBy = 10;
constexpr int kThreadsPerBlock = kBx * kBy;
constexpr int kHaloX = 2;
constexpr int kHaloY = 2;
constexpr int kSmX = kBx + 2 * kHaloX + 1;
constexpr int kSmY = kBy + 2 * kHaloY;
constexpr int kFyRows = kBy + 2;
constexpr int kFyCols = kBx;

constexpr std::size_t kCacheDynSmemBytes =
    static_cast<std::size_t>(8) * kFyRows * kFyCols * sizeof(double);

__device__ inline double atomicMaxDouble(double* addr, double value) {
    auto* addr_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *addr_as_ull;
    unsigned long long int assumed;

    while (true) {
        assumed = old;
        const double old_val = __longlong_as_double(static_cast<long long>(assumed));
        if (old_val >= value) break;
        old = atomicCAS(
            addr_as_ull,
            assumed,
            static_cast<unsigned long long int>(__double_as_longlong(value)));
        if (old == assumed) break;
    }

    return __longlong_as_double(static_cast<long long>(old));
}

__device__ __forceinline__ double warp_reduce_max(double val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ Conserved shfl_up_conserved(const Conserved& U, int delta) {
    return Conserved{
        __shfl_up_sync(0xffffffffu, U.rho, delta),
        __shfl_up_sync(0xffffffffu, U.rhou, delta),
        __shfl_up_sync(0xffffffffu, U.rhov, delta),
        __shfl_up_sync(0xffffffffu, U.E, delta)
    };
}

__device__ __forceinline__ Conserved shfl_down_conserved(const Conserved& U, int delta) {
    return Conserved{
        __shfl_down_sync(0xffffffffu, U.rho, delta),
        __shfl_down_sync(0xffffffffu, U.rhou, delta),
        __shfl_down_sync(0xffffffffu, U.rhov, delta),
        __shfl_down_sync(0xffffffffu, U.E, delta)
    };
}

__device__ __forceinline__ Primitive shfl_up_primitive(const Primitive& W, int delta) {
    return Primitive{
        __shfl_up_sync(0xffffffffu, W.rho, delta),
        __shfl_up_sync(0xffffffffu, W.u,   delta),
        __shfl_up_sync(0xffffffffu, W.v,   delta),
        __shfl_up_sync(0xffffffffu, W.p,   delta)
    };
}

__device__ __forceinline__ Conserved load_shared(
    const double s_rho[kSmY][kSmX],
    const double s_rhou[kSmY][kSmX],
    const double s_rhov[kSmY][kSmX],
    const double s_E[kSmY][kSmX],
    int sy,
    int sx) {
    return Conserved{s_rho[sy][sx], s_rhou[sy][sx], s_rhov[sy][sx], s_E[sy][sx]};
}

__device__ __forceinline__ Conserved load_face(
    const double s_rho[kFyRows][kFyCols],
    const double s_rhou[kFyRows][kFyCols],
    const double s_rhov[kFyRows][kFyCols],
    const double s_E[kFyRows][kFyCols],
    int row,
    int col) {
    return Conserved{s_rho[row][col], s_rhou[row][col], s_rhov[row][col], s_E[row][col]};
}

__device__ __forceinline__ void store_face(
    double s_rho[kFyRows][kFyCols],
    double s_rhou[kFyRows][kFyCols],
    double s_rhov[kFyRows][kFyCols],
    double s_E[kFyRows][kFyCols],
    int row,
    int col,
    const Conserved& U) {
    s_rho[row][col] = U.rho;
    s_rhou[row][col] = U.rhou;
    s_rhov[row][col] = U.rhov;
    s_E[row][col] = U.E;
}

__device__ __forceinline__ Primitive load_face_W(
    const double s_rho[kFyRows][kFyCols],
    const double s_u  [kFyRows][kFyCols],
    const double s_v  [kFyRows][kFyCols],
    const double s_p  [kFyRows][kFyCols],
    int row,
    int col) {
    return Primitive{s_rho[row][col], s_u[row][col], s_v[row][col], s_p[row][col]};
}

__device__ __forceinline__ void store_face_W(
    double s_rho[kFyRows][kFyCols],
    double s_u  [kFyRows][kFyCols],
    double s_v  [kFyRows][kFyCols],
    double s_p  [kFyRows][kFyCols],
    int row,
    int col,
    const Primitive& W) {
    s_rho[row][col] = W.rho;
    s_u  [row][col] = W.u;
    s_v  [row][col] = W.v;
    s_p  [row][col] = W.p;
}

__device__ __forceinline__ Primitive fast_cons_to_prim(const Conserved& U, const GasConstants& gas) {
    const double inv_rho = 1.0 / U.rho;
    const double u = U.rhou * inv_rho;
    const double v = U.rhov * inv_rho;
    const double kinetic = 0.5 * U.rho * (u * u + v * v);
    const double p = gas.gm1 * (U.E - kinetic);
    return Primitive(U.rho, u, v, p);
}

__device__ __forceinline__ double local_signal_speed_from_conserved(const Conserved& U,
                                                                    const GasConstants& gas) {
    // Delegates to the ONE shared per-cell expression (euler::maxSignalSpeed)
    // so fused and separate compute bit-identical amax -> identical dt across
    // modes (verify_euler_gpu_bitexact.sh). The old local form used specific
    // kinetic energy + a 1e-12 p/rho floor: mathematically equal, FP-different
    // (1-ulp dt drift), and the floor never fired in any shipped case.
    return euler::maxSignalSpeed(U, gas);
}

template <SolverType kSolver>
__device__ __forceinline__ Conserved riemann_flux_x_gpu(
    const Primitive& WL,
    const Conserved& UL,
    const Primitive& WR,
    const Conserved& UR,
    const GasConstants& gas) {
    if constexpr (kSolver == SolverType::HLL) {
        return riemann::hllFluxX(WL, UL, WR, UR, gas);
    } else if constexpr (kSolver == SolverType::HLLC) {
        return riemann::hllcFluxX(WL, UL, WR, UR, gas);
    } else {
        return riemann::exactFluxX(WL, UL, WR, UR, gas);
    }
    return Conserved{};
}

template <SolverType kSolver>
__device__ __forceinline__ Conserved riemann_flux_y_gpu(
    const Primitive& WL,
    const Conserved& UL,
    const Primitive& WR,
    const Conserved& UR,
    const GasConstants& gas) {
    if constexpr (kSolver == SolverType::HLL) {
        return riemann::hllFluxY(WL, UL, WR, UR, gas);
    } else if constexpr (kSolver == SolverType::HLLC) {
        return riemann::hllcFluxY(WL, UL, WR, UR, gas);
    } else {
        return riemann::exactFluxY(WL, UL, WR, UR, gas);
    }
    return Conserved{};
}

struct ReconStencil {
    Conserved UxL;
    Conserved UxR;
    Conserved UyD;
    Conserved UyU;
};

__device__ __forceinline__ ReconStencil reconstruct_shared(
    const double s_rho[kSmY][kSmX],
    const double s_rhou[kSmY][kSmX],
    const double s_rhov[kSmY][kSmX],
    const double s_E[kSmY][kSmX],
    int sx,
    int sy,
    double rx_half,
    double ry_half,
    const GasConstants& gas) {
    const Conserved Uij  = load_shared(s_rho, s_rhou, s_rhov, s_E, sy,     sx);
    const Conserved UxLn = load_shared(s_rho, s_rhou, s_rhov, s_E, sy,     sx - 1);
    const Conserved UxRn = load_shared(s_rho, s_rhou, s_rhov, s_E, sy,     sx + 1);
    const Conserved UyDn = load_shared(s_rho, s_rhou, s_rhov, s_E, sy - 1, sx);
    const Conserved UyUn = load_shared(s_rho, s_rhou, s_rhov, s_E, sy + 1, sx);

    const Conserved dx_slope = limiter::slope_vanleer(UxLn, Uij, UxRn);
    const Conserved dy_slope = limiter::slope_vanleer(UyDn, Uij, UyUn);

    const Conserved UxL = Uij - 0.5 * dx_slope;
    const Conserved UxR = Uij + 0.5 * dx_slope;
    const Conserved UyD = Uij - 0.5 * dy_slope;
    const Conserved UyU = Uij + 0.5 * dy_slope;

    const Conserved FL = euler::flux_x(UxL, gas);
    const Conserved FR = euler::flux_x(UxR, gas);
    const Conserved GD = euler::flux_y(UyD, gas);
    const Conserved GU = euler::flux_y(UyU, gas);

    const Conserved dU = rx_half * (FL - FR) + ry_half * (GD - GU);

    // Build states base-first ((Uij + dU) +/- 0.5*slope), the same FP
    // association as the MHD GPU family (see reconstruct_gpu_mhd.cu
    // ReconCompact). 0.5*slope is exact, so only the association with dU
    // changes. Keep in sync with halfPredictCell (reconstruct_gpu_euler.hpp);
    // the two cons-to-prim variants (fast_cons_to_prim here, safeConsToPrim
    // there) are expression-identical -- the safe form only adds never-firing
    // floors -- so with the shared euler::maxSignalSpeed dt expression the
    // modes are byte-identical under FMAD=false, guarded by
    // scripts/verify_euler_gpu_bitexact.sh (the Euler analog of mhd_verify).
    const Conserved base = Uij + dU;
    const Conserved sxh = 0.5 * dx_slope;
    const Conserved syh = 0.5 * dy_slope;
    return ReconStencil{base - sxh, base + sxh, base - syh, base + syh};
}

template <SolverType kSolver>
__global__ __launch_bounds__(kThreadsPerBlock)
void advance_kernel_no_lt(DeviceGrid2D grid, DeviceGrid2D Unew, double dt, GasConstants gas, double* amax_out) {
    __shared__ double s_rho[kSmY][kSmX];
    __shared__ double s_rhou[kSmY][kSmX];
    __shared__ double s_rhov[kSmY][kSmX];
    __shared__ double s_E[kSmY][kSmX];

    __shared__ double s_face_u_rho[kFyRows][kFyCols];
    __shared__ double s_face_u_rhou[kFyRows][kFyCols];
    __shared__ double s_face_u_rhov[kFyRows][kFyCols];
    __shared__ double s_face_u_E[kFyRows][kFyCols];

    __shared__ double s_face_d_rho[kFyRows][kFyCols];
    __shared__ double s_face_d_rhou[kFyRows][kFyCols];
    __shared__ double s_face_d_rhov[kFyRows][kFyCols];
    __shared__ double s_face_d_E[kFyRows][kFyCols];

    __shared__ double s_warp_max[kThreadsPerBlock / kWarpSize];

    __shared__ double s_x_halo_L_rho [kBy];
    __shared__ double s_x_halo_L_rhou[kBy];
    __shared__ double s_x_halo_L_rhov[kBy];
    __shared__ double s_x_halo_L_E   [kBy];
    __shared__ double s_x_halo_R_rho [kBy];
    __shared__ double s_x_halo_R_rhou[kBy];
    __shared__ double s_x_halo_R_rhov[kBy];
    __shared__ double s_x_halo_R_E   [kBy];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int i_begin = grid.i_begin();
    const int i_end   = grid.i_end();
    const int j_begin = grid.j_begin();
    const int j_end   = grid.j_end();

    const int tile_start_i = blockIdx.x * kBx + i_begin - kHaloX;
    const int tile_start_j = blockIdx.y * kBy + j_begin - kHaloY;

    for (int linear = tid; linear < kSmX * kSmY; linear += kThreadsPerBlock) {
        const int sy = linear / kSmX;
        const int sx = linear % kSmX;
        const int gi = max(i_begin, min(tile_start_i + sx, i_end - 1));
        const int gj = max(j_begin, min(tile_start_j + sy, j_end - 1));
        const std::size_t k = grid.flat_index(gi, gj);
        s_rho [sy][sx] = grid.rho_ [k];
        s_rhou[sy][sx] = grid.rhou_[k];
        s_rhov[sy][sx] = grid.rhov_[k];
        s_E   [sy][sx] = grid.E_   [k];
    }
    __syncthreads();

    const double rx      = dt / grid.dx();
    const double ry      = dt / grid.dy();
    const double rx_half = 0.5 * rx;
    const double ry_half = 0.5 * ry;

    const int sx = tx + kHaloX;
    const int sy = ty + kHaloY;

    const Conserved Uc = load_shared(s_rho, s_rhou, s_rhov, s_E, sy, sx);

    const auto r_C = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy, rx_half, ry_half, gas);
    const Conserved UxL_C = r_C.UxL;
    const Conserved UxR_C = r_C.UxR;
    const Conserved UyD_C = r_C.UyD;
    const Conserved UyU_C = r_C.UyU;

    const int face_row = ty + 1;
    store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, face_row, tx, UyU_C);
    store_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, face_row, tx, UyD_C);

    if (ty == 0) {
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy - 1, rx_half, ry_half, gas);
        store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, 0, tx, r_h.UyU);
        store_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, 0, tx, r_h.UyD);
    }
    if (ty == kBy - 1) {
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy + 1, rx_half, ry_half, gas);
        store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kFyRows - 1, tx, r_h.UyU);
        store_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, kFyRows - 1, tx, r_h.UyD);
    }
    if (ty == 1 && tx < kBy) {
        const int row = tx;
        const int bsy = row + kHaloY;
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX - 1, bsy, rx_half, ry_half, gas);
        s_x_halo_L_rho [row] = r_h.UxR.rho;
        s_x_halo_L_rhou[row] = r_h.UxR.rhou;
        s_x_halo_L_rhov[row] = r_h.UxR.rhov;
        s_x_halo_L_E   [row] = r_h.UxR.E;
    }
    if (ty == 2 && tx < kBy) {
        const int row = tx;
        const int bsy = row + kHaloY;
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX + kBx, bsy, rx_half, ry_half, gas);
        s_x_halo_R_rho [row] = r_h.UxL.rho;
        s_x_halo_R_rhou[row] = r_h.UxL.rhou;
        s_x_halo_R_rhov[row] = r_h.UxL.rhov;
        s_x_halo_R_E   [row] = r_h.UxL.E;
    }

    __syncthreads();

    Conserved left_UxR = shfl_up_conserved(UxR_C, 1);
    if (tx == 0) {
        left_UxR = Conserved{
            s_x_halo_L_rho [ty], s_x_halo_L_rhou[ty],
            s_x_halo_L_rhov[ty], s_x_halo_L_E   [ty]};
    }
    const Primitive left_WxR = fast_cons_to_prim(left_UxR, gas);
    const Primitive W_UxL_C  = fast_cons_to_prim(UxL_C, gas);
    Conserved FluxX_L = riemann_flux_x_gpu<kSolver>(left_WxR, left_UxR, W_UxL_C, UxL_C, gas);
    Conserved FluxX_R = shfl_down_conserved(FluxX_L, 1);
    if (tx == kBx - 1) {
        const Conserved right_UxL{
            s_x_halo_R_rho [ty], s_x_halo_R_rhou[ty],
            s_x_halo_R_rhov[ty], s_x_halo_R_E   [ty]};
        const Primitive W_UxR_C   = fast_cons_to_prim(UxR_C, gas);
        const Primitive right_WxL = fast_cons_to_prim(right_UxL, gas);
        FluxX_R = riemann_flux_x_gpu<kSolver>(W_UxR_C, UxR_C, right_WxL, right_UxL, gas);
    }

    const Conserved U_above = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty,     tx);
    const Conserved U_below = load_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, ty + 1, tx);
    const Primitive W_above = fast_cons_to_prim(U_above, gas);
    const Primitive W_below = fast_cons_to_prim(U_below, gas);
    const Conserved Fy      = riemann_flux_y_gpu<kSolver>(W_above, U_above, W_below, U_below, gas);
    store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty, tx, Fy);
    if (ty == kBy - 1) {
        const Conserved U_top_above = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kBy,     tx);
        const Conserved U_top_below = load_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, kBy + 1, tx);
        const Primitive W_top_above = fast_cons_to_prim(U_top_above, gas);
        const Primitive W_top_below = fast_cons_to_prim(U_top_below, gas);
        const Conserved Fy_top      = riemann_flux_y_gpu<kSolver>(W_top_above, U_top_above, W_top_below, U_top_below, gas);
        store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kBy, tx, Fy_top);
    }

    __syncthreads();

    const Conserved FluxY_D = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty,     tx);
    const Conserved FluxY_U = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty + 1, tx);

    const int gi = blockIdx.x * kBx + i_begin + tx;
    const int gj = blockIdx.y * kBy + j_begin + ty;

    double local_max = 0.0;
    if (gi < i_end && gj < j_end) {
        const Conserved Uupd = Uc - rx * (FluxX_R - FluxX_L) - ry * (FluxY_U - FluxY_D);
        const std::size_t k = grid.flat_index(gi, gj);
        Unew.rho_ [k] = Uupd.rho;
        Unew.rhou_[k] = Uupd.rhou;
        Unew.rhov_[k] = Uupd.rhov;
        Unew.E_   [k] = Uupd.E;
        local_max = local_signal_speed_from_conserved(Uupd, gas);
    }

    local_max = warp_reduce_max(local_max);
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double block_max = (lane < (kThreadsPerBlock / kWarpSize)) ? s_warp_max[lane] : 0.0;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) atomicMaxDouble(amax_out, block_max);
    }
}

template <SolverType kSolver>
__global__ __launch_bounds__(kThreadsPerBlock)
void advance_kernel_lt(DeviceGrid2D grid, DeviceGrid2D Unew, double dt, GasConstants gas, double* amax_out) {
    __shared__ double s_rho[kSmY][kSmX];
    __shared__ double s_rhou[kSmY][kSmX];
    __shared__ double s_rhov[kSmY][kSmX];
    __shared__ double s_E[kSmY][kSmX];

    __shared__ double s_face_u_rho[kFyRows][kFyCols];
    __shared__ double s_face_u_rhou[kFyRows][kFyCols];
    __shared__ double s_face_u_rhov[kFyRows][kFyCols];
    __shared__ double s_face_u_E[kFyRows][kFyCols];

    __shared__ double s_face_d_rho[kFyRows][kFyCols];
    __shared__ double s_face_d_rhou[kFyRows][kFyCols];
    __shared__ double s_face_d_rhov[kFyRows][kFyCols];
    __shared__ double s_face_d_E[kFyRows][kFyCols];

    __shared__ double s_warp_max[kThreadsPerBlock / kWarpSize];

    __shared__ double s_x_halo_L_rho [kBy];
    __shared__ double s_x_halo_L_rhou[kBy];
    __shared__ double s_x_halo_L_rhov[kBy];
    __shared__ double s_x_halo_L_E   [kBy];
    __shared__ double s_x_halo_R_rho [kBy];
    __shared__ double s_x_halo_R_rhou[kBy];
    __shared__ double s_x_halo_R_rhov[kBy];
    __shared__ double s_x_halo_R_E   [kBy];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int i_begin = grid.i_begin();
    const int i_end   = grid.i_end();
    const int j_begin = grid.j_begin();
    const int j_end   = grid.j_end();

    const int tile_start_i = blockIdx.x * kBx + i_begin - kHaloX;
    const int tile_start_j = blockIdx.y * kBy + j_begin - kHaloY;

    for (int linear = tid; linear < kSmX * kSmY; linear += kThreadsPerBlock) {
        const int sy = linear / kSmX;
        const int sx = linear % kSmX;
        const int gi = max(i_begin, min(tile_start_i + sx, i_end - 1));
        const int gj = max(j_begin, min(tile_start_j + sy, j_end - 1));
        const std::size_t k = grid.flat_index(gi, gj);
        s_rho [sy][sx] = grid.rho_ [k];
        s_rhou[sy][sx] = grid.rhou_[k];
        s_rhov[sy][sx] = grid.rhov_[k];
        s_E   [sy][sx] = grid.E_   [k];
    }
    __syncthreads();

    const double rx      = dt / grid.dx();
    const double ry      = dt / grid.dy();
    const double rx_half = 0.5 * rx;
    const double ry_half = 0.5 * ry;

    const int sx = tx + kHaloX;
    const int sy = ty + kHaloY;

    Conserved FluxX_L, FluxX_R;

    {
        Conserved UxL_C, UxR_C;

        {
            const auto r_C = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy, rx_half, ry_half, gas);
            UxL_C = r_C.UxL;
            UxR_C = r_C.UxR;
            const Conserved UyD_C = r_C.UyD;
            const Conserved UyU_C = r_C.UyU;

            const int face_row = ty + 1;
            store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, face_row, tx, UyU_C);
            store_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, face_row, tx, UyD_C);
        }

        if (ty == 0) {
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy - 1, rx_half, ry_half, gas);
            store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, 0, tx, r_h.UyU);
            store_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, 0, tx, r_h.UyD);
        }
        if (ty == kBy - 1) {
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy + 1, rx_half, ry_half, gas);
            store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kFyRows - 1, tx, r_h.UyU);
            store_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, kFyRows - 1, tx, r_h.UyD);
        }
        if (ty == 1 && tx < kBy) {
            const int row = tx;
            const int bsy = row + kHaloY;
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX - 1, bsy, rx_half, ry_half, gas);
            s_x_halo_L_rho [row] = r_h.UxR.rho;
            s_x_halo_L_rhou[row] = r_h.UxR.rhou;
            s_x_halo_L_rhov[row] = r_h.UxR.rhov;
            s_x_halo_L_E   [row] = r_h.UxR.E;
        }
        if (ty == 2 && tx < kBy) {
            const int row = tx;
            const int bsy = row + kHaloY;
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX + kBx, bsy, rx_half, ry_half, gas);
            s_x_halo_R_rho [row] = r_h.UxL.rho;
            s_x_halo_R_rhou[row] = r_h.UxL.rhou;
            s_x_halo_R_rhov[row] = r_h.UxL.rhov;
            s_x_halo_R_E   [row] = r_h.UxL.E;
        }

        __syncthreads();

        {
            Conserved left_UxR = shfl_up_conserved(UxR_C, 1);
            if (tx == 0) {
                left_UxR = Conserved{
                    s_x_halo_L_rho [ty], s_x_halo_L_rhou[ty],
                    s_x_halo_L_rhov[ty], s_x_halo_L_E   [ty]};
            }
            const Primitive left_WxR = fast_cons_to_prim(left_UxR, gas);
            const Primitive W_UxL_C  = fast_cons_to_prim(UxL_C, gas);
            FluxX_L = riemann_flux_x_gpu<kSolver>(left_WxR, left_UxR, W_UxL_C, UxL_C, gas);
            FluxX_R = shfl_down_conserved(FluxX_L, 1);
            if (tx == kBx - 1) {
                const Conserved right_UxL{
                    s_x_halo_R_rho [ty], s_x_halo_R_rhou[ty],
                    s_x_halo_R_rhov[ty], s_x_halo_R_E   [ty]};
                const Primitive W_UxR_C   = fast_cons_to_prim(UxR_C, gas);
                const Primitive right_WxL = fast_cons_to_prim(right_UxL, gas);
                FluxX_R = riemann_flux_x_gpu<kSolver>(W_UxR_C, UxR_C, right_WxL, right_UxL, gas);
            }
        }
    }

    {
        const Conserved U_above = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty,     tx);
        const Conserved U_below = load_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, ty + 1, tx);
        const Primitive W_above = fast_cons_to_prim(U_above, gas);
        const Primitive W_below = fast_cons_to_prim(U_below, gas);
        const Conserved Fy      = riemann_flux_y_gpu<kSolver>(W_above, U_above, W_below, U_below, gas);
        store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty, tx, Fy);
        if (ty == kBy - 1) {
            const Conserved U_top_above = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kBy,     tx);
            const Conserved U_top_below = load_face(s_face_d_rho, s_face_d_rhou, s_face_d_rhov, s_face_d_E, kBy + 1, tx);
            const Primitive W_top_above = fast_cons_to_prim(U_top_above, gas);
            const Primitive W_top_below = fast_cons_to_prim(U_top_below, gas);
            const Conserved Fy_top      = riemann_flux_y_gpu<kSolver>(W_top_above, U_top_above, W_top_below, U_top_below, gas);
            store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kBy, tx, Fy_top);
        }
    }

    __syncthreads();

    const Conserved Uc = load_shared(s_rho, s_rhou, s_rhov, s_E, sy, sx);

    const Conserved FluxY_D = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty,     tx);
    const Conserved FluxY_U = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty + 1, tx);

    const int gi = blockIdx.x * kBx + i_begin + tx;
    const int gj = blockIdx.y * kBy + j_begin + ty;

    double local_max = 0.0;
    if (gi < i_end && gj < j_end) {
        const Conserved Uupd = Uc - rx * (FluxX_R - FluxX_L) - ry * (FluxY_U - FluxY_D);
        const std::size_t k = grid.flat_index(gi, gj);
        Unew.rho_ [k] = Uupd.rho;
        Unew.rhou_[k] = Uupd.rhou;
        Unew.rhov_[k] = Uupd.rhov;
        Unew.E_   [k] = Uupd.E;
        local_max = local_signal_speed_from_conserved(Uupd, gas);
    }

    local_max = warp_reduce_max(local_max);
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double block_max = (lane < (kThreadsPerBlock / kWarpSize)) ? s_warp_max[lane] : 0.0;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) atomicMaxDouble(amax_out, block_max);
    }
}

template <SolverType kSolver>
__global__ __launch_bounds__(kThreadsPerBlock)
void advance_kernel_no_lt_cache(DeviceGrid2D grid, DeviceGrid2D Unew, double dt, GasConstants gas, double* amax_out) {
    __shared__ double s_rho[kSmY][kSmX];
    __shared__ double s_rhou[kSmY][kSmX];
    __shared__ double s_rhov[kSmY][kSmX];
    __shared__ double s_E[kSmY][kSmX];

    __shared__ double s_face_u_rho[kFyRows][kFyCols];
    __shared__ double s_face_u_rhou[kFyRows][kFyCols];
    __shared__ double s_face_u_rhov[kFyRows][kFyCols];
    __shared__ double s_face_u_E[kFyRows][kFyCols];

    __shared__ double s_face_d_rho[kFyRows][kFyCols];
    __shared__ double s_face_d_rhou[kFyRows][kFyCols];
    __shared__ double s_face_d_rhov[kFyRows][kFyCols];
    __shared__ double s_face_d_E[kFyRows][kFyCols];

    __shared__ double s_warp_max[kThreadsPerBlock / kWarpSize];

    __shared__ double s_x_halo_L_rho [kBy];
    __shared__ double s_x_halo_L_rhou[kBy];
    __shared__ double s_x_halo_L_rhov[kBy];
    __shared__ double s_x_halo_L_E   [kBy];
    __shared__ double s_x_halo_R_rho [kBy];
    __shared__ double s_x_halo_R_rhou[kBy];
    __shared__ double s_x_halo_R_rhov[kBy];
    __shared__ double s_x_halo_R_E   [kBy];

    __shared__ double s_x_halo_L_W_rho [kBy];
    __shared__ double s_x_halo_L_W_u   [kBy];
    __shared__ double s_x_halo_L_W_v   [kBy];
    __shared__ double s_x_halo_L_W_p   [kBy];
    __shared__ double s_x_halo_R_W_rho[kBy];
    __shared__ double s_x_halo_R_W_u  [kBy];
    __shared__ double s_x_halo_R_W_v  [kBy];
    __shared__ double s_x_halo_R_W_p  [kBy];

    extern __shared__ double dyn_smem[];
    constexpr int kFaceWN = kFyRows * kFyCols;
    auto s_face_u_W_rho = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 0 * kFaceWN);
    auto s_face_u_W_u   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 1 * kFaceWN);
    auto s_face_u_W_v   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 2 * kFaceWN);
    auto s_face_u_W_p   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 3 * kFaceWN);
    auto s_face_d_W_rho = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 4 * kFaceWN);
    auto s_face_d_W_u   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 5 * kFaceWN);
    auto s_face_d_W_v   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 6 * kFaceWN);
    auto s_face_d_W_p   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 7 * kFaceWN);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int i_begin = grid.i_begin();
    const int i_end   = grid.i_end();
    const int j_begin = grid.j_begin();
    const int j_end   = grid.j_end();

    const int tile_start_i = blockIdx.x * kBx + i_begin - kHaloX;
    const int tile_start_j = blockIdx.y * kBy + j_begin - kHaloY;

    for (int linear = tid; linear < kSmX * kSmY; linear += kThreadsPerBlock) {
        const int sy = linear / kSmX;
        const int sx = linear % kSmX;
        const int gi = max(i_begin, min(tile_start_i + sx, i_end - 1));
        const int gj = max(j_begin, min(tile_start_j + sy, j_end - 1));
        const std::size_t k = grid.flat_index(gi, gj);
        s_rho [sy][sx] = grid.rho_ [k];
        s_rhou[sy][sx] = grid.rhou_[k];
        s_rhov[sy][sx] = grid.rhov_[k];
        s_E   [sy][sx] = grid.E_   [k];
    }
    __syncthreads();

    const double rx      = dt / grid.dx();
    const double ry      = dt / grid.dy();
    const double rx_half = 0.5 * rx;
    const double ry_half = 0.5 * ry;

    const int sx = tx + kHaloX;
    const int sy = ty + kHaloY;

    const Conserved Uc = load_shared(s_rho, s_rhou, s_rhov, s_E, sy, sx);

    const auto r_C = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy, rx_half, ry_half, gas);
    const Conserved UxL_C = r_C.UxL;
    const Conserved UxR_C = r_C.UxR;
    const Conserved UyD_C = r_C.UyD;
    const Conserved UyU_C = r_C.UyU;
    const Primitive WxL_C = fast_cons_to_prim(UxL_C, gas);
    const Primitive WxR_C = fast_cons_to_prim(UxR_C, gas);
    const Primitive WyD_C = fast_cons_to_prim(UyD_C, gas);
    const Primitive WyU_C = fast_cons_to_prim(UyU_C, gas);

    const int face_row = ty + 1;
    store_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   face_row, tx, UyU_C);
    store_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   face_row, tx, UyD_C);
    store_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, face_row, tx, WyU_C);
    store_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, face_row, tx, WyD_C);

    if (ty == 0) {
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy - 1, rx_half, ry_half, gas);
        const Primitive WyU_h = fast_cons_to_prim(r_h.UyU, gas);
        const Primitive WyD_h = fast_cons_to_prim(r_h.UyD, gas);
        store_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   0, tx, r_h.UyU);
        store_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   0, tx, r_h.UyD);
        store_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, 0, tx, WyU_h);
        store_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, 0, tx, WyD_h);
    }
    if (ty == kBy - 1) {
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy + 1, rx_half, ry_half, gas);
        const Primitive WyU_h = fast_cons_to_prim(r_h.UyU, gas);
        const Primitive WyD_h = fast_cons_to_prim(r_h.UyD, gas);
        store_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   kFyRows - 1, tx, r_h.UyU);
        store_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   kFyRows - 1, tx, r_h.UyD);
        store_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, kFyRows - 1, tx, WyU_h);
        store_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, kFyRows - 1, tx, WyD_h);
    }
    if (ty == 1 && tx < kBy) {
        const int row = tx;
        const int bsy = row + kHaloY;
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX - 1, bsy, rx_half, ry_half, gas);
        const Primitive WxR_h = fast_cons_to_prim(r_h.UxR, gas);
        s_x_halo_L_rho [row] = r_h.UxR.rho;
        s_x_halo_L_rhou[row] = r_h.UxR.rhou;
        s_x_halo_L_rhov[row] = r_h.UxR.rhov;
        s_x_halo_L_E   [row] = r_h.UxR.E;
        s_x_halo_L_W_rho[row] = WxR_h.rho;
        s_x_halo_L_W_u  [row] = WxR_h.u;
        s_x_halo_L_W_v  [row] = WxR_h.v;
        s_x_halo_L_W_p  [row] = WxR_h.p;
    }
    if (ty == 2 && tx < kBy) {
        const int row = tx;
        const int bsy = row + kHaloY;
        const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX + kBx, bsy, rx_half, ry_half, gas);
        const Primitive WxL_h = fast_cons_to_prim(r_h.UxL, gas);
        s_x_halo_R_rho [row] = r_h.UxL.rho;
        s_x_halo_R_rhou[row] = r_h.UxL.rhou;
        s_x_halo_R_rhov[row] = r_h.UxL.rhov;
        s_x_halo_R_E   [row] = r_h.UxL.E;
        s_x_halo_R_W_rho[row] = WxL_h.rho;
        s_x_halo_R_W_u  [row] = WxL_h.u;
        s_x_halo_R_W_v  [row] = WxL_h.v;
        s_x_halo_R_W_p  [row] = WxL_h.p;
    }

    __syncthreads();

    Conserved left_UxR = shfl_up_conserved(UxR_C, 1);
    Primitive left_WxR = shfl_up_primitive(WxR_C, 1);
    if (tx == 0) {
        left_UxR = Conserved{
            s_x_halo_L_rho [ty], s_x_halo_L_rhou[ty],
            s_x_halo_L_rhov[ty], s_x_halo_L_E   [ty]};
        left_WxR = Primitive{
            s_x_halo_L_W_rho[ty], s_x_halo_L_W_u[ty],
            s_x_halo_L_W_v  [ty], s_x_halo_L_W_p[ty]};
    }
    Conserved FluxX_L = riemann_flux_x_gpu<kSolver>(left_WxR, left_UxR, WxL_C, UxL_C, gas);
    Conserved FluxX_R = shfl_down_conserved(FluxX_L, 1);
    if (tx == kBx - 1) {
        const Conserved right_UxL{
            s_x_halo_R_rho [ty], s_x_halo_R_rhou[ty],
            s_x_halo_R_rhov[ty], s_x_halo_R_E   [ty]};
        const Primitive right_WxL{
            s_x_halo_R_W_rho[ty], s_x_halo_R_W_u[ty],
            s_x_halo_R_W_v  [ty], s_x_halo_R_W_p[ty]};
        FluxX_R = riemann_flux_x_gpu<kSolver>(WxR_C, UxR_C, right_WxL, right_UxL, gas);
    }

    const Conserved U_above = load_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   ty,     tx);
    const Conserved U_below = load_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   ty + 1, tx);
    const Primitive W_above = load_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, ty,     tx);
    const Primitive W_below = load_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, ty + 1, tx);
    const Conserved Fy = riemann_flux_y_gpu<kSolver>(W_above, U_above, W_below, U_below, gas);
    store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty, tx, Fy);
    if (ty == kBy - 1) {
        const Conserved U_top_above = load_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   kBy,     tx);
        const Conserved U_top_below = load_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   kBy + 1, tx);
        const Primitive W_top_above = load_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, kBy,     tx);
        const Primitive W_top_below = load_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, kBy + 1, tx);
        const Conserved Fy_top = riemann_flux_y_gpu<kSolver>(W_top_above, U_top_above, W_top_below, U_top_below, gas);
        store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kBy, tx, Fy_top);
    }

    __syncthreads();

    const Conserved FluxY_D = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty,     tx);
    const Conserved FluxY_U = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty + 1, tx);

    const int gi = blockIdx.x * kBx + i_begin + tx;
    const int gj = blockIdx.y * kBy + j_begin + ty;

    double local_max = 0.0;
    if (gi < i_end && gj < j_end) {
        const Conserved Uupd = Uc - rx * (FluxX_R - FluxX_L) - ry * (FluxY_U - FluxY_D);
        const std::size_t k = grid.flat_index(gi, gj);
        Unew.rho_ [k] = Uupd.rho;
        Unew.rhou_[k] = Uupd.rhou;
        Unew.rhov_[k] = Uupd.rhov;
        Unew.E_   [k] = Uupd.E;
        local_max = local_signal_speed_from_conserved(Uupd, gas);
    }

    local_max = warp_reduce_max(local_max);
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double block_max = (lane < (kThreadsPerBlock / kWarpSize)) ? s_warp_max[lane] : 0.0;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) atomicMaxDouble(amax_out, block_max);
    }
}

template <SolverType kSolver>
__global__ __launch_bounds__(kThreadsPerBlock)
void advance_kernel_lt_cache(DeviceGrid2D grid, DeviceGrid2D Unew, double dt, GasConstants gas, double* amax_out) {
    __shared__ double s_rho[kSmY][kSmX];
    __shared__ double s_rhou[kSmY][kSmX];
    __shared__ double s_rhov[kSmY][kSmX];
    __shared__ double s_E[kSmY][kSmX];

    __shared__ double s_face_u_rho[kFyRows][kFyCols];
    __shared__ double s_face_u_rhou[kFyRows][kFyCols];
    __shared__ double s_face_u_rhov[kFyRows][kFyCols];
    __shared__ double s_face_u_E[kFyRows][kFyCols];

    __shared__ double s_face_d_rho[kFyRows][kFyCols];
    __shared__ double s_face_d_rhou[kFyRows][kFyCols];
    __shared__ double s_face_d_rhov[kFyRows][kFyCols];
    __shared__ double s_face_d_E[kFyRows][kFyCols];

    __shared__ double s_warp_max[kThreadsPerBlock / kWarpSize];

    __shared__ double s_x_halo_L_rho [kBy];
    __shared__ double s_x_halo_L_rhou[kBy];
    __shared__ double s_x_halo_L_rhov[kBy];
    __shared__ double s_x_halo_L_E   [kBy];
    __shared__ double s_x_halo_R_rho [kBy];
    __shared__ double s_x_halo_R_rhou[kBy];
    __shared__ double s_x_halo_R_rhov[kBy];
    __shared__ double s_x_halo_R_E   [kBy];

    __shared__ double s_x_halo_L_W_rho [kBy];
    __shared__ double s_x_halo_L_W_u   [kBy];
    __shared__ double s_x_halo_L_W_v   [kBy];
    __shared__ double s_x_halo_L_W_p   [kBy];
    __shared__ double s_x_halo_R_W_rho[kBy];
    __shared__ double s_x_halo_R_W_u  [kBy];
    __shared__ double s_x_halo_R_W_v  [kBy];
    __shared__ double s_x_halo_R_W_p  [kBy];

    extern __shared__ double dyn_smem[];
    constexpr int kFaceWN = kFyRows * kFyCols;
    auto s_face_u_W_rho = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 0 * kFaceWN);
    auto s_face_u_W_u   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 1 * kFaceWN);
    auto s_face_u_W_v   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 2 * kFaceWN);
    auto s_face_u_W_p   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 3 * kFaceWN);
    auto s_face_d_W_rho = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 4 * kFaceWN);
    auto s_face_d_W_u   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 5 * kFaceWN);
    auto s_face_d_W_v   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 6 * kFaceWN);
    auto s_face_d_W_p   = reinterpret_cast<double(*)[kFyCols]>(dyn_smem + 7 * kFaceWN);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int i_begin = grid.i_begin();
    const int i_end   = grid.i_end();
    const int j_begin = grid.j_begin();
    const int j_end   = grid.j_end();

    const int tile_start_i = blockIdx.x * kBx + i_begin - kHaloX;
    const int tile_start_j = blockIdx.y * kBy + j_begin - kHaloY;

    for (int linear = tid; linear < kSmX * kSmY; linear += kThreadsPerBlock) {
        const int sy = linear / kSmX;
        const int sx = linear % kSmX;
        const int gi = max(i_begin, min(tile_start_i + sx, i_end - 1));
        const int gj = max(j_begin, min(tile_start_j + sy, j_end - 1));
        const std::size_t k = grid.flat_index(gi, gj);
        s_rho [sy][sx] = grid.rho_ [k];
        s_rhou[sy][sx] = grid.rhou_[k];
        s_rhov[sy][sx] = grid.rhov_[k];
        s_E   [sy][sx] = grid.E_   [k];
    }
    __syncthreads();

    const double rx      = dt / grid.dx();
    const double ry      = dt / grid.dy();
    const double rx_half = 0.5 * rx;
    const double ry_half = 0.5 * ry;

    const int sx = tx + kHaloX;
    const int sy = ty + kHaloY;

    Conserved FluxX_L, FluxX_R;

    {
        Conserved UxL_C, UxR_C;
        Primitive WxL_C, WxR_C;

        {
            const auto r_C = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy, rx_half, ry_half, gas);
            UxL_C = r_C.UxL;
            UxR_C = r_C.UxR;
            const Conserved UyD_C = r_C.UyD;
            const Conserved UyU_C = r_C.UyU;
            WxL_C = fast_cons_to_prim(UxL_C, gas);
            WxR_C = fast_cons_to_prim(UxR_C, gas);
            const Primitive WyD_C = fast_cons_to_prim(UyD_C, gas);
            const Primitive WyU_C = fast_cons_to_prim(UyU_C, gas);

            const int face_row = ty + 1;
            store_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   face_row, tx, UyU_C);
            store_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   face_row, tx, UyD_C);
            store_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, face_row, tx, WyU_C);
            store_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, face_row, tx, WyD_C);
        }

        if (ty == 0) {
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy - 1, rx_half, ry_half, gas);
            const Primitive WyU_h = fast_cons_to_prim(r_h.UyU, gas);
            const Primitive WyD_h = fast_cons_to_prim(r_h.UyD, gas);
            store_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   0, tx, r_h.UyU);
            store_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   0, tx, r_h.UyD);
            store_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, 0, tx, WyU_h);
            store_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, 0, tx, WyD_h);
        }
        if (ty == kBy - 1) {
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, sx, sy + 1, rx_half, ry_half, gas);
            const Primitive WyU_h = fast_cons_to_prim(r_h.UyU, gas);
            const Primitive WyD_h = fast_cons_to_prim(r_h.UyD, gas);
            store_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   kFyRows - 1, tx, r_h.UyU);
            store_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   kFyRows - 1, tx, r_h.UyD);
            store_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, kFyRows - 1, tx, WyU_h);
            store_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, kFyRows - 1, tx, WyD_h);
        }
        if (ty == 1 && tx < kBy) {
            const int row = tx;
            const int bsy = row + kHaloY;
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX - 1, bsy, rx_half, ry_half, gas);
            const Primitive WxR_h = fast_cons_to_prim(r_h.UxR, gas);
            s_x_halo_L_rho [row] = r_h.UxR.rho;
            s_x_halo_L_rhou[row] = r_h.UxR.rhou;
            s_x_halo_L_rhov[row] = r_h.UxR.rhov;
            s_x_halo_L_E   [row] = r_h.UxR.E;
            s_x_halo_L_W_rho[row] = WxR_h.rho;
            s_x_halo_L_W_u  [row] = WxR_h.u;
            s_x_halo_L_W_v  [row] = WxR_h.v;
            s_x_halo_L_W_p  [row] = WxR_h.p;
        }
        if (ty == 2 && tx < kBy) {
            const int row = tx;
            const int bsy = row + kHaloY;
            const auto r_h = reconstruct_shared(s_rho, s_rhou, s_rhov, s_E, kHaloX + kBx, bsy, rx_half, ry_half, gas);
            const Primitive WxL_h = fast_cons_to_prim(r_h.UxL, gas);
            s_x_halo_R_rho [row] = r_h.UxL.rho;
            s_x_halo_R_rhou[row] = r_h.UxL.rhou;
            s_x_halo_R_rhov[row] = r_h.UxL.rhov;
            s_x_halo_R_E   [row] = r_h.UxL.E;
            s_x_halo_R_W_rho[row] = WxL_h.rho;
            s_x_halo_R_W_u  [row] = WxL_h.u;
            s_x_halo_R_W_v  [row] = WxL_h.v;
            s_x_halo_R_W_p  [row] = WxL_h.p;
        }

        __syncthreads();

        {
            Conserved left_UxR = shfl_up_conserved(UxR_C, 1);
            Primitive left_WxR = shfl_up_primitive(WxR_C, 1);
            if (tx == 0) {
                left_UxR = Conserved{
                    s_x_halo_L_rho [ty], s_x_halo_L_rhou[ty],
                    s_x_halo_L_rhov[ty], s_x_halo_L_E   [ty]};
                left_WxR = Primitive{
                    s_x_halo_L_W_rho[ty], s_x_halo_L_W_u[ty],
                    s_x_halo_L_W_v  [ty], s_x_halo_L_W_p[ty]};
            }
            FluxX_L = riemann_flux_x_gpu<kSolver>(left_WxR, left_UxR, WxL_C, UxL_C, gas);
            FluxX_R = shfl_down_conserved(FluxX_L, 1);
            if (tx == kBx - 1) {
                const Conserved right_UxL{
                    s_x_halo_R_rho [ty], s_x_halo_R_rhou[ty],
                    s_x_halo_R_rhov[ty], s_x_halo_R_E   [ty]};
                const Primitive right_WxL{
                    s_x_halo_R_W_rho[ty], s_x_halo_R_W_u[ty],
                    s_x_halo_R_W_v  [ty], s_x_halo_R_W_p[ty]};
                FluxX_R = riemann_flux_x_gpu<kSolver>(WxR_C, UxR_C, right_WxL, right_UxL, gas);
            }
        }
    }

    {
        const Conserved U_above = load_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   ty,     tx);
        const Conserved U_below = load_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   ty + 1, tx);
        const Primitive W_above = load_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, ty,     tx);
        const Primitive W_below = load_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, ty + 1, tx);
        const Conserved Fy = riemann_flux_y_gpu<kSolver>(W_above, U_above, W_below, U_below, gas);
        store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty, tx, Fy);
        if (ty == kBy - 1) {
            const Conserved U_top_above = load_face  (s_face_u_rho,   s_face_u_rhou, s_face_u_rhov, s_face_u_E,   kBy,     tx);
            const Conserved U_top_below = load_face  (s_face_d_rho,   s_face_d_rhou, s_face_d_rhov, s_face_d_E,   kBy + 1, tx);
            const Primitive W_top_above = load_face_W(s_face_u_W_rho, s_face_u_W_u,  s_face_u_W_v,  s_face_u_W_p, kBy,     tx);
            const Primitive W_top_below = load_face_W(s_face_d_W_rho, s_face_d_W_u,  s_face_d_W_v,  s_face_d_W_p, kBy + 1, tx);
            const Conserved Fy_top = riemann_flux_y_gpu<kSolver>(W_top_above, U_top_above, W_top_below, U_top_below, gas);
            store_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, kBy, tx, Fy_top);
        }
    }

    __syncthreads();

    const Conserved Uc = load_shared(s_rho, s_rhou, s_rhov, s_E, sy, sx);

    const Conserved FluxY_D = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty,     tx);
    const Conserved FluxY_U = load_face(s_face_u_rho, s_face_u_rhou, s_face_u_rhov, s_face_u_E, ty + 1, tx);

    const int gi = blockIdx.x * kBx + i_begin + tx;
    const int gj = blockIdx.y * kBy + j_begin + ty;

    double local_max = 0.0;
    if (gi < i_end && gj < j_end) {
        const Conserved Uupd = Uc - rx * (FluxX_R - FluxX_L) - ry * (FluxY_U - FluxY_D);
        const std::size_t k = grid.flat_index(gi, gj);
        Unew.rho_ [k] = Uupd.rho;
        Unew.rhou_[k] = Uupd.rhou;
        Unew.rhov_[k] = Uupd.rhov;
        Unew.E_   [k] = Uupd.E;
        local_max = local_signal_speed_from_conserved(Uupd, gas);
    }

    local_max = warp_reduce_max(local_max);
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double block_max = (lane < (kThreadsPerBlock / kWarpSize)) ? s_warp_max[lane] : 0.0;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) atomicMaxDouble(amax_out, block_max);
    }
}

struct AmaxBuffer {
    double* d_amax = nullptr;
    double* h_amax = nullptr;
};

AmaxBuffer& get_amax_buffers() {
    static AmaxBuffer buf;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&buf.d_amax), sizeof(double)),
                   "cudaMalloc advance amax buffer");
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&buf.h_amax), sizeof(double)),
                   "cudaMallocHost advance amax pinned");
        *buf.h_amax = 0.0;
    });
    return buf;
}

inline void enable_max_shared_for_cache_kernels() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        const auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
        const int  bytes = static_cast<int>(kCacheDynSmemBytes);
        check_cuda(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(advance_kernel_no_lt_cache<SolverType::HLL>),  attr, bytes),
            "cudaFuncSetAttribute no_lt_cache HLL");
        check_cuda(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(advance_kernel_no_lt_cache<SolverType::HLLC>), attr, bytes),
            "cudaFuncSetAttribute no_lt_cache HLLC");
        check_cuda(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(advance_kernel_no_lt_cache<SolverType::Exact>),attr, bytes),
            "cudaFuncSetAttribute no_lt_cache Exact");
        check_cuda(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(advance_kernel_lt_cache<SolverType::HLL>),    attr, bytes),
            "cudaFuncSetAttribute lt_cache HLL");
        check_cuda(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(advance_kernel_lt_cache<SolverType::HLLC>),   attr, bytes),
            "cudaFuncSetAttribute lt_cache HLLC");
        check_cuda(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(advance_kernel_lt_cache<SolverType::Exact>),  attr, bytes),
            "cudaFuncSetAttribute lt_cache Exact");
    });
}

inline void launch_kernel(DeviceGrid2D grid, DeviceGrid2D Unew,
                          double dt, const Config& cfg, const GasConstants& gas,
                          double* d_amax,
                          KernelVariant variant,
                          PrimitiveStrategy strategy) {
    const int nx_int = grid.i_end() - grid.i_begin();
    const int ny_int = grid.j_end() - grid.j_begin();
    const dim3 block(kBx, kBy);
    const dim3 grid_dim(
        static_cast<unsigned>((nx_int + kBx - 1) / kBx),
        static_cast<unsigned>((ny_int + kBy - 1) / kBy));

    if (strategy == PrimitiveStrategy::Cache) {
        enable_max_shared_for_cache_kernels();
        const std::size_t dyn = kCacheDynSmemBytes;
        if (variant == KernelVariant::LifetimeOpt) {
            switch (cfg.solver) {
                case SolverType::HLL:   advance_kernel_lt_cache<SolverType::HLL>  <<<grid_dim,block,dyn,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::HLLC:  advance_kernel_lt_cache<SolverType::HLLC> <<<grid_dim,block,dyn,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::Exact: advance_kernel_lt_cache<SolverType::Exact><<<grid_dim,block,dyn,0>>>(grid,Unew,dt,gas,d_amax); break;
            }
        } else {
            switch (cfg.solver) {
                case SolverType::HLL:   advance_kernel_no_lt_cache<SolverType::HLL>  <<<grid_dim,block,dyn,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::HLLC:  advance_kernel_no_lt_cache<SolverType::HLLC> <<<grid_dim,block,dyn,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::Exact: advance_kernel_no_lt_cache<SolverType::Exact><<<grid_dim,block,dyn,0>>>(grid,Unew,dt,gas,d_amax); break;
            }
        }
    } else {
        if (variant == KernelVariant::LifetimeOpt) {
            switch (cfg.solver) {
                case SolverType::HLL:   advance_kernel_lt<SolverType::HLL>  <<<grid_dim,block,0,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::HLLC:  advance_kernel_lt<SolverType::HLLC> <<<grid_dim,block,0,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::Exact: advance_kernel_lt<SolverType::Exact><<<grid_dim,block,0,0>>>(grid,Unew,dt,gas,d_amax); break;
            }
        } else {
            switch (cfg.solver) {
                case SolverType::HLL:   advance_kernel_no_lt<SolverType::HLL>  <<<grid_dim,block,0,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::HLLC:  advance_kernel_no_lt<SolverType::HLLC> <<<grid_dim,block,0,0>>>(grid,Unew,dt,gas,d_amax); break;
                case SolverType::Exact: advance_kernel_no_lt<SolverType::Exact><<<grid_dim,block,0,0>>>(grid,Unew,dt,gas,d_amax); break;
            }
        }
    }
    check_cuda(cudaGetLastError(), "advance_kernel launch");
}

}

double advance_gpu_step(DeviceGrid2D grid,
                        DeviceGrid2D Unew,
                        double dt,
                        const Config& cfg,
                        const GasConstants& gas,
                        KernelVariant variant,
                        PrimitiveStrategy strategy) {
    if (!grid.valid() || !Unew.valid())
        throw std::invalid_argument("advance_gpu_step: invalid DeviceGrid2D");
    if (dt <= 0.0) return std::numeric_limits<double>::max();

    AmaxBuffer& buf = get_amax_buffers();
    check_cuda(cudaMemsetAsync(buf.d_amax, 0, sizeof(double), 0),
               "cudaMemsetAsync advance amax");
    launch_kernel(grid, Unew, dt, cfg, gas, buf.d_amax, variant, strategy);
    check_cuda(cudaMemcpyAsync(buf.h_amax, buf.d_amax, sizeof(double),
                               cudaMemcpyDeviceToHost, 0),
               "cudaMemcpyAsync D2H advance amax");
    check_cuda(cudaStreamSynchronize(0), "cudaStreamSynchronize advance amax");

    const double amax = *buf.h_amax;
    // Same guard expression as compute_dt_gpu (timestep_gpu_euler.cu) so the
    // two modes' host-side dt paths are identical too.
    if (amax <= std::numeric_limits<double>::epsilon())
        return std::numeric_limits<double>::max();
    return cfg.cfl * std::min(grid.dx(), grid.dy()) / amax;
}

}
