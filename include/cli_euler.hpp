#pragma once

#include <stdexcept>
#include <string>

#include "config_euler.hpp"
#include "types_euler.hpp"

namespace cli {

inline std::string need_value(int& i, int argc, char** argv, const std::string& name) {
    if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
    return argv[++i];
}

inline SolverType parse_solver(const std::string& s) {
    if (s == "hll")   return SolverType::HLL;
    if (s == "hllc")  return SolverType::HLLC;
    if (s == "exact") return SolverType::Exact;
    throw std::runtime_error("Invalid solver: " + s);
}

inline CaseType parse_case(const std::string& s) {
    if (s == "shockbubble") return CaseType::ShockBubble;
    if (s == "riemann2d")   return CaseType::Riemann2D;
    throw std::runtime_error("Invalid case: " + s);
}

inline bool parse_onoff(const std::string& v, const std::string& name) {
    if (v == "on")  return true;
    if (v == "off") return false;
    throw std::runtime_error("Expected on|off for " + name + ", got: " + v);
}

inline const char* case_name(CaseType c) {
    switch (c) {
        case CaseType::ShockBubble: return "shockbubble";
        case CaseType::Riemann2D:   return "riemann2d";
    }
    return "unknown";
}

inline const char* solver_name(SolverType s) {
    switch (s) {
        case SolverType::HLL:   return "HLL";
        case SolverType::HLLC:  return "HLLC";
        case SolverType::Exact: return "Exact";
    }
    return "Unknown";
}

inline const char* gpu_advance_name(GPUAdvanceMode m) {
    switch (m) {
        case GPUAdvanceMode::Separate: return "separate";
        case GPUAdvanceMode::Fused:    return "fused";
    }
    return "unknown";
}

}
