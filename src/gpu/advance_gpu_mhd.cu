#include "advance_gpu_mhd.hpp"

#include "cuda_check.hpp"
#include "limiters_mhd.hpp"
#include "mhd.hpp"
#include "riemann_mhd.hpp"
#include "types_mhd.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace advance_gpu_mhd {

namespace {

constexpr int kWarpSize = 32;
constexpr int kBx = 16;
constexpr int kBy = 4;
constexpr int kThreads = kBx * kBy;
constexpr int kHalo = 2;
constexpr int kSmX = kBx + 2 * kHalo;
constexpr int kSmY = kBy + 2 * kHalo;

__device__ inline double atomicMaxDouble(double* addr, double value) {
    auto* p = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *p, assumed;
    while (true) {
        assumed = old;
        const double ov = __longlong_as_double(static_cast<long long>(assumed));
        if (ov >= value) break;
        old = atomicCAS(p, assumed,
                        static_cast<unsigned long long>(__double_as_longlong(value)));
        if (old == assumed) break;
    }
    return __longlong_as_double(static_cast<long long>(old));
}

__device__ __forceinline__ double warp_reduce_max(double v) {
    for (int off = kWarpSize / 2; off > 0; off >>= 1)
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

template <MHDSolverType S>
__device__ __forceinline__ MHDCons riemann_x_dispatch(const MHDCons& L, const MHDCons& R,
                                                       const MHDGasConstants& gas, double ch) {
    if constexpr (S == MHDSolverType::HLLD) return mhd::hlld_flux_x(L, R, gas, ch);
    else                              return mhd::hll_flux_x (L, R, gas, ch);
}

template <MHDSolverType S>
__device__ __forceinline__ MHDCons riemann_y_swap(const MHDCons& UD, const MHDCons& UU,
                                                   const MHDGasConstants& gas, double ch) {
    const MHDCons UD_sw = mhd::swapXY(UD);
    const MHDCons UU_sw = mhd::swapXY(UU);
    const MHDCons F_sw  = riemann_x_dispatch<S>(UD_sw, UU_sw, gas, ch);
    return mhd::swapXY(F_sw);
}

struct SmemTile {
    double rho[kSmY][kSmX], mx[kSmY][kSmX], my[kSmY][kSmX], mz[kSmY][kSmX];
    double E  [kSmY][kSmX], bx[kSmY][kSmX], by [kSmY][kSmX];
    double bz [kSmY][kSmX], psi[kSmY][kSmX];
};

__device__ __forceinline__ MHDCons load_smem(const SmemTile& s, int sx, int sy) {
    return MHDCons(s.rho[sy][sx], s.mx[sy][sx], s.my[sy][sx], s.mz[sy][sx],
                   s.E [sy][sx], s.bx[sy][sx], s.by [sy][sx],
                   s.bz [sy][sx], s.psi[sy][sx]);
}

enum class Side { UxL, UxR, UyD, UyU, All };
__device__ __forceinline__ bool positive_state(const MHDCons& U) {
    const double msq = U.mx*U.mx + U.my*U.my + U.mz*U.mz;
    const double mag = 0.5 * (U.bx*U.bx + U.by*U.by + U.bz*U.bz);
    const double lhs = U.rho * (U.E - mag) - 0.5 * msq;
    return (U.rho > 0.0) && (lhs > 0.0);
}

struct HalfStates { MHDCons UxL, UxR, UyD, UyU; };

__device__ __forceinline__ bool positive_half_states(const HalfStates& h) {
    return positive_state(h.UxL) && positive_state(h.UxR) &&
           positive_state(h.UyD) && positive_state(h.UyU);
}

template <Side W>
__device__ __forceinline__ auto reconstruct_at(const SmemTile& s, int sx, int sy,
                                                double rx_half, double ry_half,
                                                const MHDGasConstants& gas, double ch) {
    const MHDCons Uc = load_smem(s, sx, sy);
    const MHDCons Uxl_n = load_smem(s, sx - 1, sy);
    const MHDCons Uxr_n = load_smem(s, sx + 1, sy);
    const MHDCons Uyd_n = load_smem(s, sx,     sy - 1);
    const MHDCons Uyu_n = load_smem(s, sx,     sy + 1);
    const MHDCons sx_slope = limiter_mhd::slope_vanleer_cell(Uxl_n, Uc, Uxr_n);
    const MHDCons sy_slope = limiter_mhd::slope_vanleer_cell(Uyd_n, Uc, Uyu_n);
    const MHDCons UxL = Uc - 0.5 * sx_slope;
    const MHDCons UxR = Uc + 0.5 * sx_slope;
    const MHDCons UyD = Uc - 0.5 * sy_slope;
    const MHDCons UyU = Uc + 0.5 * sy_slope;
    const MHDCons FL  = mhd::flux_x(UxL, gas, ch);
    const MHDCons FR  = mhd::flux_x(UxR, gas, ch);
    const MHDCons GD  = mhd::flux_y(UyD, gas, ch);
    const MHDCons GU  = mhd::flux_y(UyU, gas, ch);
    const MHDCons dU  = rx_half * (FL - FR) + ry_half * (GD - GU);
    const MHDCons base = Uc + dU;
    const MHDCons sxh  = 0.5 * sx_slope;
    const MHDCons syh  = 0.5 * sy_slope;
    HalfStates h{base - sxh, base + sxh, base - syh, base + syh};
    if (!positive_half_states(h)) h = HalfStates{Uc, Uc, Uc, Uc};
    if constexpr (W == Side::UxL) return h.UxL;
    else if constexpr (W == Side::UxR) return h.UxR;
    else if constexpr (W == Side::UyD) return h.UyD;
    else if constexpr (W == Side::UyU) return h.UyU;
    else return h;
}

constexpr int kFxR = kBy;
constexpr int kFxC = kBx + 2;
constexpr int kFyR = kBy + 2;
constexpr int kFyC = kBx;

struct FaceXTile {
    double rho[kFxR][kFxC], mx[kFxR][kFxC], my[kFxR][kFxC], mz[kFxR][kFxC];
    double E  [kFxR][kFxC], bx[kFxR][kFxC], by [kFxR][kFxC];
    double bz [kFxR][kFxC], psi[kFxR][kFxC];
};
struct FaceYTile {
    double rho[kFyR][kFyC], mx[kFyR][kFyC], my[kFyR][kFyC], mz[kFyR][kFyC];
    double E  [kFyR][kFyC], bx[kFyR][kFyC], by [kFyR][kFyC];
    double bz [kFyR][kFyC], psi[kFyR][kFyC];
};

__device__ __forceinline__ void store_x(FaceXTile& f, int r, int c, const MHDCons& U) {
    f.rho[r][c]=U.rho; f.mx[r][c]=U.mx; f.my[r][c]=U.my; f.mz[r][c]=U.mz;
    f.by [r][c]=U.by;  f.bz[r][c]=U.bz; f.E [r][c]=U.E;
    f.bx [r][c]=U.bx;  f.psi[r][c]=U.psi;
}
__device__ __forceinline__ MHDCons load_x(const FaceXTile& f, int r, int c) {
    return MHDCons(f.rho[r][c], f.mx[r][c], f.my[r][c], f.mz[r][c],
                   f.E [r][c], f.bx[r][c], f.by [r][c],
                   f.bz [r][c], f.psi[r][c]);
}
__device__ __forceinline__ void store_y(FaceYTile& f, int r, int c, const MHDCons& U) {
    f.rho[r][c]=U.rho; f.mx[r][c]=U.mx; f.my[r][c]=U.my; f.mz[r][c]=U.mz;
    f.by [r][c]=U.by;  f.bz[r][c]=U.bz; f.E [r][c]=U.E;
    f.bx [r][c]=U.bx;  f.psi[r][c]=U.psi;
}
__device__ __forceinline__ MHDCons load_y(const FaceYTile& f, int r, int c) {
    return MHDCons(f.rho[r][c], f.mx[r][c], f.my[r][c], f.mz[r][c],
                   f.E [r][c], f.bx[r][c], f.by [r][c],
                   f.bz [r][c], f.psi[r][c]);
}

template <MHDSolverType S>
__device__ __forceinline__
void advance_body_no_lt(DeviceMHDGrid2D grid, DeviceMHDGrid2D Unew,
                        double dt, const MHDGasConstants& gas, double ch, double* smax_out) {
    __shared__ SmemTile s;
    __shared__ FaceXTile s_xL, s_xR;
    __shared__ FaceYTile s_yD, s_yU;
    __shared__ double s_warp_max[kThreads / kWarpSize];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;

    const int ib = grid.i_begin(), ie = grid.i_end();
    const int jb = grid.j_begin(), je = grid.j_end();
    const int tile_i = blockIdx.x * kBx + ib - kHalo;
    const int tile_j = blockIdx.y * kBy + jb - kHalo;

    for (int lin = tid; lin < kSmX * kSmY; lin += kThreads) {
        const int sy = lin / kSmX;
        const int sx = lin % kSmX;
        const int gi = max(0, min(tile_i + sx, grid.total_nx() - 1));
        const int gj = max(0, min(tile_j + sy, grid.total_ny() - 1));
        const std::size_t k = grid.flat_index(gi, gj);
        s.rho[sy][sx] = grid.rho_[k]; s.mx[sy][sx] = grid.mx_[k];
        s.my [sy][sx] = grid.my_ [k]; s.mz[sy][sx] = grid.mz_[k];
        s.by [sy][sx] = grid.by_ [k]; s.bz[sy][sx] = grid.bz_[k];
        s.E  [sy][sx] = grid.E_  [k]; s.bx[sy][sx] = grid.bx_[k];
        s.psi[sy][sx] = grid.psi_[k];
    }
    __syncthreads();

    const double rx      = dt / grid.dx();
    const double ry      = dt / grid.dy();
    const double rx_half = 0.5 * rx;
    const double ry_half = 0.5 * ry;

    const int sx = tx + kHalo;
    const int sy = ty + kHalo;
    const int fx = tx + 1;
    const int fy = ty + 1;

    const HalfStates hC = reconstruct_at<Side::All>(s, sx, sy, rx_half, ry_half, gas, ch);
    store_x(s_xL, ty, fx, hC.UxL);
    store_x(s_xR, ty, fx, hC.UxR);
    store_y(s_yD, fy, tx, hC.UyD);
    store_y(s_yU, fy, tx, hC.UyU);

    if (tx == 0) {
        const MHDCons west_UxR = reconstruct_at<Side::UxR>(s, sx - 1, sy, rx_half, ry_half, gas, ch);
        store_x(s_xR, ty, 0, west_UxR);
    }
    if (tx == kBx - 1) {
        const MHDCons east_UxL = reconstruct_at<Side::UxL>(s, sx + 1, sy, rx_half, ry_half, gas, ch);
        store_x(s_xL, ty, kBx + 1, east_UxL);
    }
    if (ty == 0) {
        const MHDCons south_UyU = reconstruct_at<Side::UyU>(s, sx, sy - 1, rx_half, ry_half, gas, ch);
        store_y(s_yU, 0, tx, south_UyU);
    }
    if (ty == kBy - 1) {
        const MHDCons north_UyD = reconstruct_at<Side::UyD>(s, sx, sy + 1, rx_half, ry_half, gas, ch);
        store_y(s_yD, kBy + 1, tx, north_UyD);
    }
    __syncthreads();

    const MHDCons FxW = riemann_x_dispatch<S>(load_x(s_xR, ty, tx),     load_x(s_xL, ty, tx + 1), gas, ch);
    const MHDCons FxE = riemann_x_dispatch<S>(load_x(s_xR, ty, tx + 1), load_x(s_xL, ty, tx + 2), gas, ch);
    const MHDCons GyS = riemann_y_swap   <S>(load_y(s_yU, ty,     tx),  load_y(s_yD, ty + 1, tx), gas, ch);
    const MHDCons GyN = riemann_y_swap   <S>(load_y(s_yU, ty + 1, tx),  load_y(s_yD, ty + 2, tx), gas, ch);

    const int gi = blockIdx.x * kBx + ib + tx;
    const int gj = blockIdx.y * kBy + jb + ty;
    double local_max = 0.0;
    if (gi < ie && gj < je) {
        const MHDCons Uc = load_smem(s, sx, sy);
        const MHDCons Uupd = Uc - rx * (FxE - FxW) - ry * (GyN - GyS);
        Unew.store(gi, gj, Uupd);
        local_max = mhd::maxSignalSpeed(Uupd, gas);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (kThreads / kWarpSize)) ? s_warp_max[lane] : 0.0;
        v = warp_reduce_max(v);
        if (lane == 0) atomicMaxDouble(smax_out, v);
    }
}

template <MHDSolverType S>
__global__ __launch_bounds__(kThreads)
void advance_kernel_no_lt(DeviceMHDGrid2D grid, DeviceMHDGrid2D Unew,
                          double dt, MHDGasConstants gas, double ch, double* smax_out) {
    advance_body_no_lt<S>(grid, Unew, dt, gas, ch, smax_out);
}

}

// Pinned host staging slot for the signal-speed readback. Mirrors Euler's
// AmaxBuffer (advance_gpu_euler.cu): a page-locked double lets the D2H copy run
// as a fast async DMA instead of a blocking cudaMemcpy. Allocated once, shared
// by the fused and separate paths.
static double* get_pinned_smax_host() {
    static double* h = nullptr;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&h), sizeof(double)),
                   "cudaMallocHost mhd smax pinned");
        *h = 0.0;
    });
    return h;
}

double advance_gpu_step(DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                    double dt, const MHDGasConstants& gas, double ch,
                    MHDSolverType solver, double* d_smax_scratch) {
    if (!g.valid() || !Unew.valid())
        throw std::invalid_argument("advance_gpu_step: invalid grid view(s)");
    check_cuda(cudaMemsetAsync(d_smax_scratch, 0, sizeof(double), 0),
               "reset d_smax");

    const dim3 block(kBx, kBy);
    const dim3 launch_grid((g.nx() + kBx - 1) / kBx,
                           (g.ny() + kBy - 1) / kBy);

    if (solver == MHDSolverType::HLLD)
        advance_kernel_no_lt<MHDSolverType::HLLD><<<launch_grid, block>>>(g, Unew, dt, gas, ch, d_smax_scratch);
    else
        advance_kernel_no_lt<MHDSolverType::HLL >  <<<launch_grid, block>>>(g, Unew, dt, gas, ch, d_smax_scratch);
    check_cuda(cudaGetLastError(), "launch advance_kernel_no_lt");

    double* h_smax = get_pinned_smax_host();
    check_cuda(cudaMemcpyAsync(h_smax, d_smax_scratch, sizeof(double),
                               cudaMemcpyDeviceToHost, 0),
               "copy smax to host");
    check_cuda(cudaStreamSynchronize(0), "sync smax readback");
    return *h_smax;
}

// Separate path: the reconstruct -> flux_x -> flux_y -> update kernels are
// orchestrated inline in solver_gpu_mhd.cu, mirroring Euler's separate path
// (which is likewise inlined in solver_gpu_euler.cu). No wrapper lives here.

// Opt path: keep MHD's faster non-Euler-aligned choices together.
double advance_gpu_step_opt(DeviceMHDGrid2D g, DeviceMHDGrid2D Unew,
                            double dt, const MHDGasConstants& gas, double ch,
                            MHDSolverType solver,
                            bool periodic_x, bool periodic_y,
                            bool lifetime_opt, bool prim_cache,
                            HalfPredictCompactStorage& half,
                            double* d_smax_scratch) {
    if (!g.valid() || !Unew.valid())
        throw std::invalid_argument("advance_gpu_step_opt: invalid grid view(s)");

    // No cudaMemsetAsync here: the reconstruct kernel zeroes d_smax_scratch
    // in-kernel (stream order puts it before the folded reduction).
    reconstruct_gpu_mhd::build_half_pred_opt_gpu(g, dt, gas, ch,
                                                 periodic_x, periodic_y, half, prim_cache,
                                                 d_smax_scratch);
    constexpr double cr = 0.18;
    const double psi_damp = std::exp(-ch * dt / cr);
    flux_gpu_mhd::flux_update_fused_gpu(half.view(), g, Unew, dt, gas, ch,
                                        solver, lifetime_opt, prim_cache, psi_damp, d_smax_scratch);

    double* h_smax = get_pinned_smax_host();
    check_cuda(cudaMemcpyAsync(h_smax, d_smax_scratch, sizeof(double),
                               cudaMemcpyDeviceToHost, 0),
               "copy smax to host");
    check_cuda(cudaStreamSynchronize(0), "sync smax readback");
    return *h_smax;
}

}
