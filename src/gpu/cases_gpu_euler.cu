#include "cases_euler.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "config_euler.hpp"
#include "constants_euler.hpp"
#include "cuda_check.hpp"
#include "device_grid_euler.hpp"
#include "euler.hpp"
#include "types_euler.hpp"

namespace cases {
namespace {

__global__ void init_shock_bubble_kernel(DeviceGrid2D grid,
                                               GasConstants gas,
                                               double shock_mach,
                                               double rho_air,
                                               double rho_he,
                                               double p_atm,
                                               double bubble_radius,
                                               double bubble_x,
                                               double bubble_y,
                                               double shock_x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= grid.total_nx() || j >= grid.total_ny()) {
        return;
    }

    const double gamma    = gas.gamma;
    const double gamma_m1 = gas.gm1;
    const double gamma_p1 = gas.gp1;

    const double c_air  = sqrt(gamma * p_atm / rho_air);
    const double M2     = shock_mach * shock_mach;
    const double rho_ps = rho_air * (gamma_p1 * M2) / (gamma_m1 * M2 + 2.0);
    const double p_ps   = p_atm * (1.0 + 2.0 * gamma / gamma_p1 * (M2 - 1.0));
    const double u_ps   = (2.0 * c_air / gamma_p1) * (shock_mach - 1.0 / shock_mach);

    const double x = grid.x_center(i);
    const double y = grid.y_center(j);

    double rho = (x < shock_x) ? rho_ps : rho_air;
    double u   = (x < shock_x) ? u_ps   : 0.0;
    double v   = 0.0;
    double p   = (x < shock_x) ? p_ps   : p_atm;

    const double dx = x - bubble_x;
    const double dy = y - bubble_y;
    const double r2 = dx * dx + dy * dy;

    if (r2 < bubble_radius * bubble_radius) {
        rho = rho_he;
    }

    const Primitive W(rho, u, v, p);
    grid.store(i, j, euler::primToCons(W, gas));
}

__global__ void init_riemann2d_kernel(DeviceGrid2D grid,
                                            GasConstants gas,
                                            double xm,
                                            double ym) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= grid.total_nx() || j >= grid.total_ny()) {
        return;
    }

    const double x = grid.x_center(i);
    const double y = grid.y_center(j);

    Primitive W;

    if (x >= xm && y >= ym) {
        W = Primitive(0.5313, 0.0,    0.0,    0.4);
    } else if (x < xm && y >= ym) {
        W = Primitive(1.0,    0.7276, 0.0,    1.0);
    } else if (x < xm && y < ym) {
        W = Primitive(0.8,    0.0,    0.0,    1.0);
    } else {
        W = Primitive(1.0,    0.0,    0.7276, 1.0);
    }

    grid.store(i, j, euler::primToCons(W, gas));
}

}

void initialize_gpu(DeviceGrid2D grid,
                    const Config& cfg,
                    const GasConstants& gas) {
    if (!grid.valid()) {
        throw std::runtime_error("cases::initialize_gpu received an invalid DeviceGrid2D view.");
    }

    constexpr int bx = 16;
    constexpr int by = 16;
    const dim3 block(bx, by);
    const dim3 launch_grid((grid.total_nx() + bx - 1) / bx,
                           (grid.total_ny() + by - 1) / by);

    switch (cfg.case_type) {
        case CaseType::ShockBubble:
            init_shock_bubble_kernel<<<launch_grid, block>>>(
                grid,
                gas,
                cfg.shock_mach,
                cfg.rho_air,
                cfg.rho_he,
                cfg.p_atm,
                cfg.bubble_radius,
                cfg.bubble_x,
                cfg.bubble_y,
                cfg.shock_x);
            break;

        case CaseType::Riemann2D: {
            const double xm = 0.5 * (cfg.x_min + cfg.x_max);
            const double ym = 0.5 * (cfg.y_min + cfg.y_max);
            init_riemann2d_kernel<<<launch_grid, block>>>(grid, gas, xm, ym);
            break;
        }

        default:
            throw std::runtime_error("Unsupported case type in cases::initialize_gpu.");
    }

    check_cuda(cudaGetLastError(), "cases::initialize_gpu kernel launch failed");
    check_cuda(cudaDeviceSynchronize(), "cases::initialize_gpu kernel execution failed");
}

}
