#pragma once

#include <chrono>

class Timer {
public:
    using clock = std::chrono::steady_clock;

    Timer() : start_(clock::now()) {}

    double elapsed_seconds() const {
        return std::chrono::duration<double>(clock::now() - start_).count();
    }

private:
    clock::time_point start_;
};
