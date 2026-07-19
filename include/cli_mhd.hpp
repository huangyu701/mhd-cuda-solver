#pragma once

#include <stdexcept>
#include <string>

#include "config_mhd.hpp"

namespace cli_mhd {

inline std::string need_value(int& i, int argc, char** argv, const std::string& name) {
    if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
    return argv[++i];
}

inline MHDSolverType parse_solver(const std::string& s) {
    if (s == "hll")  return MHDSolverType::HLL;
    if (s == "hlld") return MHDSolverType::HLLD;
    throw std::runtime_error("Invalid MHD solver: " + s);
}

inline MHDCaseType parse_case(const std::string& s) {
    if (s == "orszagtang") return MHDCaseType::OrszagTang;
    if (s == "briowu")     return MHDCaseType::BrioWu;
    if (s == "rotor")      return MHDCaseType::Rotor;
    throw std::runtime_error("Invalid MHD case: " + s);
}

inline bool parse_onoff(const std::string& v, const std::string& name) {
    if (v == "on")  return true;
    if (v == "off") return false;
    throw std::runtime_error("Expected on|off for " + name + ", got: " + v);
}

inline const char* case_name(MHDCaseType c) {
    switch (c) {
        case MHDCaseType::OrszagTang: return "orszagtang";
        case MHDCaseType::BrioWu:     return "briowu";
        case MHDCaseType::Rotor:      return "rotor";
    }
    return "unknown";
}

inline const char* solver_name(MHDSolverType s) {
    switch (s) {
        case MHDSolverType::HLL:  return "HLL";
        case MHDSolverType::HLLD: return "HLLD";
    }
    return "Unknown";
}

inline const char* gpu_advance_name(MHDGPUAdvanceMode m) {
    switch (m) {
        case MHDGPUAdvanceMode::Separate: return "separate";
        case MHDGPUAdvanceMode::Fused:    return "fused";
        case MHDGPUAdvanceMode::Opt:      return "opt";
    }
    return "unknown";
}

}
