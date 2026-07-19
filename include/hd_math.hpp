#pragma once

#include <cmath>

#include "types.hpp"

namespace hd {

HD inline double abs(double x) noexcept {
    return x < 0.0 ? -x : x;
}

HD inline double min(double a, double b) noexcept {
    return a < b ? a : b;
}

HD inline double max(double a, double b) noexcept {
    return a > b ? a : b;
}

HD inline double sqrt(double x) noexcept {
#ifdef __CUDA_ARCH__
    return ::sqrt(x);
#else
    using std::sqrt;
    return sqrt(x);
#endif
}

HD inline double pow(double x, double y) noexcept {
#ifdef __CUDA_ARCH__
    return ::pow(x, y);
#else
    using std::pow;
    return pow(x, y);
#endif
}

}
