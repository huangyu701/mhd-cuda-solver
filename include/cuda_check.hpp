#pragma once

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}
