#pragma once

// Shared base for both Euler and MHD: the host/device decoration macro.
// Physics-specific state types live in types_euler.hpp / types_mhd.hpp.
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
