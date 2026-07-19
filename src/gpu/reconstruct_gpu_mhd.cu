#include "reconstruct_gpu_mhd.hpp"

#include "cuda_check.hpp"
#include "limiters_mhd.hpp"
#include "mhd.hpp"
#include "types_mhd.hpp"

#include <cuda_runtime.h>
#include <type_traits>

#include <cuda_pipeline.h>

namespace reconstruct_gpu_mhd {

namespace {

// Frozen production launches: M3 reconstruction uses 32x4; M1 retains 16x8
// so the M3 configuration does not alter the organisation reference.
constexpr int kHalo = 2;
constexpr int kSepBx = 16;
constexpr int kSepBy = 8;
constexpr int kSepThreads = kSepBx * kSepBy;
constexpr int kOptBx = 32;
constexpr int kOptBy = 4;
constexpr int kOptThreads = kOptBx * kOptBy;

struct HalfStates { MHDCons UxL, UxR, UyD, UyU; };

template <int BX, int BY>
struct SmemTile {
    static constexpr int kSmX = BX + 2 * kHalo;
    static constexpr int kSmY = BY + 2 * kHalo;
    double rho[kSmY][kSmX], mx [kSmY][kSmX];
    double my [kSmY][kSmX], mz [kSmY][kSmX];
    double E  [kSmY][kSmX], bx [kSmY][kSmX];
    double by [kSmY][kSmX], bz [kSmY][kSmX];
    double psi[kSmY][kSmX];
};

using SepSmemTile = SmemTile<kSepBx, kSepBy>;
using OptSmemTile = SmemTile<kOptBx, kOptBy>;

template <int BX, int BY>
__device__ __forceinline__ MHDCons load_smem(const SmemTile<BX, BY>& s,
                                             int sx, int sy) {
    return MHDCons(s.rho[sy][sx], s.mx[sy][sx], s.my[sy][sx], s.mz[sy][sx],
                   s.E [sy][sx], s.bx[sy][sx], s.by [sy][sx],
                   s.bz [sy][sx], s.psi[sy][sx]);
}

__device__ __forceinline__ bool positive_state(const MHDCons& U) {
    const double msq = U.mx*U.mx + U.my*U.my + U.mz*U.mz;
    const double mag = 0.5 * (U.bx*U.bx + U.by*U.by + U.bz*U.bz);
    const double lhs = U.rho * (U.E - mag) - 0.5 * msq;
    return (U.rho > 0.0) && (lhs > 0.0);
}

__device__ __forceinline__ bool positive_half_states(const HalfStates& h) {
    return positive_state(h.UxL) && positive_state(h.UxR) &&
           positive_state(h.UyD) && positive_state(h.UyU);
}

// Compact half-state form: base = Uc + transverse predictor, plus the two
// half-slopes. The four half states are base +/- sx (x faces) and base +/- sy (y
// faces). Building the states base-first (vs the older (Uc +/- s) + dU) is what
// lets the opt path store {base,sx,sy} and rebuild base +/- s BYTE-IDENTICALLY to
// the separate/fused 4-state form -- FP add is non-associative, so the order must
// match across modes. reconstruct_at() derives the 4 states from this.
struct ReconCompact { MHDCons base, sx, sy; };

template <int BX, int BY>
__device__ __forceinline__ ReconCompact reconstruct_compact_at(
    const SmemTile<BX, BY>& s, int sx, int sy,
    double rx_half, double ry_half, const MHDGasConstants& gas, double ch) {
    const MHDCons Uc    = load_smem(s, sx,     sy);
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
    if (!positive_half_states(h)) {
        const MHDCons z = 0.0 * sx_slope;   // zero predictor -> all states = Uc
        return ReconCompact{Uc, z, z};
    }
    return ReconCompact{base, sxh, syh};
}

template <int BX, int BY>
__device__ __forceinline__ HalfStates reconstruct_at(
    const SmemTile<BX, BY>& s, int sx, int sy,
    double rx_half, double ry_half, const MHDGasConstants& gas, double ch) {
    const ReconCompact c = reconstruct_compact_at(s, sx, sy, rx_half, ry_half, gas, ch);
    return HalfStates{c.base - c.sx, c.base + c.sx, c.base - c.sy, c.base + c.sy};
}

__global__ __launch_bounds__(kSepThreads)
void build_half_pred_kernel(DeviceMHDGrid2D grid,
                            DeviceMHDGrid2D UxL_out, DeviceMHDGrid2D UxR_out,
                            DeviceMHDGrid2D UyD_out, DeviceMHDGrid2D UyU_out,
                            double dt, MHDGasConstants gas, double ch) {
    __shared__ SepSmemTile s;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int ib = grid.i_begin(), ie = grid.i_end();
    const int jb = grid.j_begin(), je = grid.j_end();
    // One thread per OUTPUT cell, interior plus one ghost ring -- Euler's
    // build_half_pred_kernel mechanism (reconstruct_gpu_euler.cu): the launch
    // grid covers (nx+2)x(ny+2) cells starting at (ib-1, jb-1) and each
    // thread reconstructs only its own cell, so the domain-edge ghost
    // half-states fall out of the ring with no edge-thread special cases.
    // (The previous edge-conditional form re-reconstructed the ghost ring
    // from boundary threads; identical inputs -> identical values, but the
    // thread-index variant of that pattern is where the partial-block ghost
    // bug once lived. Corner-ghost cells are additionally computed here;
    // their slots are never read by the flux kernels. M1 deliberately keeps
    // its fixed 16x8 shared-memory tile; only M3 uses the frozen 32x4.
    const int cell_i0 = blockIdx.x * kSepBx + ib - 1;
    const int cell_j0 = blockIdx.y * kSepBy + jb - 1;
    const int tile_i = cell_i0 - kHalo;
    const int tile_j = cell_j0 - kHalo;

    for (int lin = tid; lin < SepSmemTile::kSmX * SepSmemTile::kSmY; lin += kSepThreads) {
        const int sy = lin / SepSmemTile::kSmX;
        const int sx = lin % SepSmemTile::kSmX;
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

    const double rx_half = 0.5 * dt / grid.dx();
    const double ry_half = 0.5 * dt / grid.dy();

    const int gi = cell_i0 + tx;
    const int gj = cell_j0 + ty;
    if (gi > ie || gj > je) return;   // ring-inclusive extent, like Euler

    const HalfStates h = reconstruct_at(s, tx + kHalo, ty + kHalo,
                                        rx_half, ry_half, gas, ch);
    UxL_out.store(gi, gj, h.UxL);
    UxR_out.store(gi, gj, h.UxR);
    UyD_out.store(gi, gj, h.UyD);
    UyU_out.store(gi, gj, h.UyU);
}

// Map a (possibly ghost) global index back to its source interior cell under the
// boundary condition: periodic wrap, or zero-gradient (outflow) clamp. Used by the
// opt reconstruct to gather a BC-correct halo straight from the interior, so the
// opt path needs no separate per-step ghost-fill kernel. halo (kHalo=2) <= n always
// holds here, so a single +/- n wrap suffices.
template <bool Periodic>
__device__ __forceinline__ int map_bc_index(int g, int begin, int n) {
    const int end = begin + n;
    if constexpr (Periodic) {
        if (g < begin) return g + n;
        if (g >= end)  return g - n;
        return g;
    } else {
        return max(begin, min(g, end - 1));   // zero-gradient / outflow
    }
}

// Opt-path private reconstruct kernel. Same __device__ reconstruct_at numerics as
// build_half_pred_kernel, but a separate __global__ entry point so the opt path's
// launch config can be tuned independently AND the boundary condition is folded
// into the shared-memory halo gather (templated on periodic-x / periodic-y). This
// removes the opt path's per-step apply_periodic launches: the halo is read
// directly from the wrapped/clamped interior instead of pre-filled ghost cells.
// The production reconstruction kernel has no launch-bound residency cap.
template <bool PX, bool PY, bool PrimCache>
__global__
__launch_bounds__(kOptThreads)
void build_half_pred_opt_kernel(DeviceMHDGrid2D grid,
                                DeviceMHDGrid2D base_out, DeviceMHDGrid2D sx_out,
                                DeviceMHDGrid2D sy_out,
                                PrimCacheView pc,
                                double dt, MHDGasConstants gas, double ch,
                                double* smax_reset) {
    __shared__ OptSmemTile s;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    // Zero the signal-speed scratch for this step's downstream atomicMax
    // reduction (flux_update_fused_kernel). Doing it here saves the opt path a
    // per-step cudaMemsetAsync launch: this kernel precedes the reduction in
    // stream order, and only this one thread touches the scalar.
    if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) *smax_reset = 0.0;

    const int ib = grid.i_begin(), ie = grid.i_end();
    const int jb = grid.j_begin(), je = grid.j_end();
    const int tile_i = blockIdx.x * kOptBx + ib - kHalo;
    const int tile_j = blockIdx.y * kOptBy + jb - kHalo;

    for (int lin = tid; lin < OptSmemTile::kSmX * OptSmemTile::kSmY; lin += kOptThreads) {
        const int sy = lin / OptSmemTile::kSmX;
        const int sx = lin % OptSmemTile::kSmX;
        const int gi = map_bc_index<PX>(tile_i + sx, ib, grid.nx());
        const int gj = map_bc_index<PY>(tile_j + sy, jb, grid.ny());
        const std::size_t k = grid.flat_index(gi, gj);
        // Part of the M3 organisation (like the BC fold above): the halo gather
        // is staged through cp.async, which bypasses the register file for the
        // copy. Pure 8-byte copies -- output is byte-identical to plain staging
        // under both math modes (mhd_verify + guard md5).
        __pipeline_memcpy_async(&s.rho[sy][sx], &grid.rho_[k], sizeof(double));
        __pipeline_memcpy_async(&s.mx [sy][sx], &grid.mx_ [k], sizeof(double));
        __pipeline_memcpy_async(&s.my [sy][sx], &grid.my_ [k], sizeof(double));
        __pipeline_memcpy_async(&s.mz [sy][sx], &grid.mz_ [k], sizeof(double));
        __pipeline_memcpy_async(&s.by [sy][sx], &grid.by_ [k], sizeof(double));
        __pipeline_memcpy_async(&s.bz [sy][sx], &grid.bz_ [k], sizeof(double));
        __pipeline_memcpy_async(&s.E  [sy][sx], &grid.E_  [k], sizeof(double));
        __pipeline_memcpy_async(&s.bx [sy][sx], &grid.bx_ [k], sizeof(double));
        __pipeline_memcpy_async(&s.psi[sy][sx], &grid.psi_[k], sizeof(double));
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    const double rx_half = 0.5 * dt / grid.dx();
    const double ry_half = 0.5 * dt / grid.dy();

    const int sx = tx + kHalo;
    const int sy = ty + kHalo;
    // Store the EXACT compact form {base, sx_half, sy_half} that reconstruct used
    // (not derived by averaging the final states). The opt flux kernel rebuilds
    // base +/- s, byte-identical to the separate/fused 4-state form.
    auto store_at = [&](int gi, int gj, const ReconCompact& c) {
        base_out.store(gi, gj, c.base);
        sx_out.store  (gi, gj, c.sx);
        sy_out.store  (gi, gj, c.sy);
        if constexpr (PrimCache) {
        // Velocities of the four REBUILT half states (base +/- s, the exact
        // recombination the fused flux kernel performs), computed with
        // consToPrim's operations (inv_rho then component multiplies) so the
        // cached values are bit-for-bit what the flux stage would derive.
        const std::size_t k = grid.flat_index(gi, gj);
        auto put = [&](const MHDCons& U, double* pu, double* pv, double* pw) {
            const double inv_rho = 1.0 / U.rho;
            pu[k] = U.mx * inv_rho;
            pv[k] = U.my * inv_rho;
            pw[k] = U.mz * inv_rho;
        };
        put(c.base - c.sx, pc.xLu, pc.xLv, pc.xLw);
        put(c.base + c.sx, pc.xRu, pc.xRv, pc.xRw);
        put(c.base - c.sy, pc.yDu, pc.yDv, pc.yDw);
        put(c.base + c.sy, pc.yUu, pc.yUv, pc.yUw);
        }
    };

    const int gi = blockIdx.x * kOptBx + ib + tx;
    const int gj = blockIdx.y * kOptBy + jb + ty;
    if (gi < ie && gj < je) {
        store_at(gi, gj, reconstruct_compact_at(s, sx, sy, rx_half, ry_half, gas, ch));
    }
    if (gi == ib && gj < je) {            // west ghost (ib-1)
        store_at(ib - 1, gj, reconstruct_compact_at(s, sx - 1, sy, rx_half, ry_half, gas, ch));
    }
    if (gi == ie - 1 && gj < je) {        // east ghost (ie)
        store_at(ie, gj, reconstruct_compact_at(s, sx + 1, sy, rx_half, ry_half, gas, ch));
    }
    if (gj == jb && gi < ie) {            // south ghost (jb-1)
        store_at(gi, jb - 1, reconstruct_compact_at(s, sx, sy - 1, rx_half, ry_half, gas, ch));
    }
    if (gj == je - 1 && gi < ie) {        // north ghost (je)
        store_at(gi, je, reconstruct_compact_at(s, sx, sy + 1, rx_half, ry_half, gas, ch));
    }
}

}

HalfPredictStorage::~HalfPredictStorage() { release(); }

void HalfPredictStorage::allocate_like(const DeviceMHDGrid2D& g) {
    release();
    const std::size_t cells = g.num_cells_total();
    const std::size_t bytes_per_side = 9 * cells * sizeof(double);
    alloc_bytes_ = 4 * bytes_per_side;
    check_cuda(cudaMalloc(&alloc_block_, alloc_bytes_), "alloc HalfPredictStorage");
    auto* base = static_cast<double*>(alloc_block_);
    auto wire = [&](DeviceMHDGrid2D& v, double* p) {
        v = g;
        v.rho_ = p + 0*cells; v.mx_ = p + 1*cells; v.my_ = p + 2*cells;
        v.mz_  = p + 3*cells; v.by_ = p + 4*cells; v.bz_ = p + 5*cells;
        v.E_   = p + 6*cells; v.bx_ = p + 7*cells; v.psi_= p + 8*cells;
    };
    wire(UxL, base + 0 * 9 * cells);
    wire(UxR, base + 1 * 9 * cells);
    wire(UyD, base + 2 * 9 * cells);
    wire(UyU, base + 3 * 9 * cells);
}

void HalfPredictStorage::release() noexcept {
    if (alloc_block_) { cudaFree(alloc_block_); alloc_block_ = nullptr; }
    alloc_bytes_ = 0;
    UxL = UxR = UyD = UyU = DeviceMHDGrid2D{};
}

HalfPredictCompactStorage::~HalfPredictCompactStorage() { release(); }

void HalfPredictCompactStorage::allocate_like(const DeviceMHDGrid2D& g, bool prim_cache) {
    release();
    const std::size_t cells = g.num_cells_total();
    const std::size_t bytes_per_side = 9 * cells * sizeof(double);
    alloc_bytes_ = 3 * bytes_per_side;   // base, sx_half, sy_half (vs 4 full states)
    if (prim_cache) alloc_bytes_ += 12 * cells * sizeof(double);   // u,v,w per rebuilt half state
    check_cuda(cudaMalloc(&alloc_block_, alloc_bytes_), "alloc HalfPredictCompactStorage");
    auto* blk = static_cast<double*>(alloc_block_);
    auto wire = [&](DeviceMHDGrid2D& v, double* p) {
        v = g;
        v.rho_ = p + 0*cells; v.mx_ = p + 1*cells; v.my_ = p + 2*cells;
        v.mz_  = p + 3*cells; v.by_ = p + 4*cells; v.bz_ = p + 5*cells;
        v.E_   = p + 6*cells; v.bx_ = p + 7*cells; v.psi_= p + 8*cells;
    };
    wire(base,    blk + 0 * 9 * cells);
    wire(sx_half, blk + 1 * 9 * cells);
    wire(sy_half, blk + 2 * 9 * cells);
    pc = PrimCacheView{};
    if (prim_cache) {
        double* p = blk + 3 * 9 * cells;
        double** slots[12] = {&pc.xLu, &pc.xLv, &pc.xLw, &pc.xRu, &pc.xRv, &pc.xRw,
                              &pc.yDu, &pc.yDv, &pc.yDw, &pc.yUu, &pc.yUv, &pc.yUw};
        for (int s = 0; s < 12; ++s) *slots[s] = p + static_cast<std::size_t>(s) * cells;
    }
}

void HalfPredictCompactStorage::release() noexcept {
    if (alloc_block_) { cudaFree(alloc_block_); alloc_block_ = nullptr; }
    alloc_bytes_ = 0;
    base = sx_half = sy_half = DeviceMHDGrid2D{};
    pc = PrimCacheView{};
}

void build_half_pred_gpu(DeviceMHDGrid2D g, double dt, const MHDGasConstants& gas, double ch,
                            HalfPredictStorage& half) {
    const dim3 block(kSepBx, kSepBy);
    // Ring-inclusive launch (nx+2)x(ny+2), mirroring Euler's build_half_pred_gpu.
    const dim3 grid_dim((g.nx() + 2 + kSepBx - 1) / kSepBx,
                        (g.ny() + 2 + kSepBy - 1) / kSepBy);
    build_half_pred_kernel<<<grid_dim, block>>>(
        g, half.UxL, half.UxR, half.UyD, half.UyU, dt, gas, ch);
    check_cuda(cudaGetLastError(), "launch build_half_pred_kernel");
}

// Opt-path private launcher. The boundary condition is folded into the halo
// gather (periodic_x / periodic_y select wrap vs outflow-clamp), so the opt path
// reconstructs a BC-correct halo without a separate per-step ghost-fill kernel.
void build_half_pred_opt_gpu(DeviceMHDGrid2D g, double dt, const MHDGasConstants& gas, double ch,
                             bool periodic_x, bool periodic_y,
                             HalfPredictCompactStorage& half, bool prim_cache, double* d_smax_reset) {
    const dim3 block(kOptBx, kOptBy);
    const dim3 grid_dim((g.nx() + kOptBx - 1) / kOptBx,
                        (g.ny() + kOptBy - 1) / kOptBy);
    auto launch_no_cache = [&](auto px, auto py) {
        build_half_pred_opt_kernel<decltype(px)::value, decltype(py)::value, false>
            <<<grid_dim, block>>>(
                g, half.base, half.sx_half, half.sy_half,
                half.pc,
                dt, gas, ch,
                d_smax_reset);
    };
    auto launch_cache = [&](auto px, auto py) {
        build_half_pred_opt_kernel<decltype(px)::value, decltype(py)::value, true>
            <<<grid_dim, block>>>(
                g, half.base, half.sx_half, half.sy_half,
                half.pc,
                dt, gas, ch,
                d_smax_reset);
    };
    using T = std::true_type;
    using F = std::false_type;
    if (prim_cache) {
        if (periodic_x && periodic_y)       launch_cache(T{}, T{});
        else if (periodic_x && !periodic_y) launch_cache(T{}, F{});
        else if (!periodic_x && periodic_y) launch_cache(F{}, T{});
        else                                launch_cache(F{}, F{});
    } else {
        if (periodic_x && periodic_y)       launch_no_cache(T{}, T{});
        else if (periodic_x && !periodic_y) launch_no_cache(T{}, F{});
        else if (!periodic_x && periodic_y) launch_no_cache(F{}, T{});
        else                                launch_no_cache(F{}, F{});
    }
    check_cuda(cudaGetLastError(), "launch build_half_pred_opt_kernel");
}

}
