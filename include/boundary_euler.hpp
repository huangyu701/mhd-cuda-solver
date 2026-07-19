#pragma once

class HostGrid2D;
class DeviceGrid2D;
struct Subdomain2D;

namespace boundary {

void apply_physical_boundary_x_cpu(HostGrid2D& grid,
                                   const Subdomain2D& subdomain);
void apply_physical_boundary_y_cpu(HostGrid2D& grid,
                                   const Subdomain2D& subdomain);
void apply_physical_boundary_cpu(HostGrid2D& grid,
                                 const Subdomain2D& subdomain);

void apply_boundary_gpu(DeviceGrid2D grid);

}
