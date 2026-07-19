#pragma once

#include <string>

class MHDGrid2D;
struct MHDGasConstants;

namespace io_mhd {

void write_csv(const MHDGrid2D& grid,
               const MHDGasConstants& gas,
               const std::string& filename);

}
