#pragma once

#include <string>

class HostGrid2D;
struct GasConstants;

namespace io {

// gas (not cfg) carries everything the CSV writer needs -- consToPrim takes gas.
void write_csv(const HostGrid2D& grid,
               const GasConstants& gas,
               const std::string& filename);

}
