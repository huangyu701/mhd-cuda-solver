#pragma once

class HostGrid2D;
class DeviceGrid2D;
struct Config;
struct GasConstants;
struct Subdomain2D;

namespace cases {

void initialize_cpu(HostGrid2D& grid,
                    const Config& cfg,
                    const GasConstants& gas,
                    const Subdomain2D& subdomain);

void initialize_cpu(HostGrid2D& grid,
                    const Config& cfg,
                    const GasConstants& gas);

void initialize_gpu(DeviceGrid2D grid,
                    const Config& cfg,
                    const GasConstants& gas);

}
