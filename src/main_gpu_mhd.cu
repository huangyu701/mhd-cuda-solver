#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cli_mhd.hpp"
#include "config_mhd.hpp"
#include "solver_mhd.hpp"

static void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << " --advance separate|fused|opt\n"
        << " --solver hll|hlld\n"
        << " --case orszagtang|briowu|rotor\n"
        << " --gpu-lifetime on|off    M3/opt lifetime reduction (default off)\n"
        << " --gpu-prim-cache on|off  M3/opt primitive cache (default off)\n"
        << " --io on|off\n"
        << " --outputs N\n"
        << " --nx N\n"
        << " --ny N\n"
        << " --max-steps N\n"
        << " --t-end T\n"
        << " --cfl C\n"
        << " --help\n";
}

static void parse_args(int argc, char** argv, ConfigMHD& cfg) {
    using namespace cli_mhd;

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--case")
            cfg.case_type = parse_case(need_value(i, argc, argv, "--case"));
    }
    apply_case_defaults(cfg);

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--advance") {
            const std::string v = need_value(i, argc, argv, a);
            if      (v == "separate") cfg.gpu_advance = MHDGPUAdvanceMode::Separate;
            else if (v == "fused")    cfg.gpu_advance = MHDGPUAdvanceMode::Fused;
            else if (v == "opt")      cfg.gpu_advance = MHDGPUAdvanceMode::Opt;
            else throw std::runtime_error("Invalid advance mode: " + v + " (use separate|fused|opt)");
        }
        else if (a == "--solver")     cfg.solver         = parse_solver(need_value(i, argc, argv, a));
        else if (a == "--case")       (void)need_value(i, argc, argv, a);
        else if (a == "--io")         cfg.enable_io      = parse_onoff(need_value(i, argc, argv, a), a);
        else if (a == "--gpu-lifetime") cfg.gpu_lifetime_opt = parse_onoff(need_value(i, argc, argv, a), a);
        else if (a == "--gpu-prim-cache") cfg.gpu_prim_cache = parse_onoff(need_value(i, argc, argv, a), a);
        else if (a == "--nx")         cfg.nx             = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--ny")         cfg.ny             = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--max-steps")  cfg.max_steps      = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--t-end")      cfg.t_end          = std::stod(need_value(i, argc, argv, a));
        else if (a == "--cfl")        cfg.cfl            = std::stod(need_value(i, argc, argv, a));
        else if (a == "--outputs") {
            cfg.num_outputs = std::stoi(need_value(i, argc, argv, a));
            if (cfg.num_outputs < 0) throw std::runtime_error("--outputs must be >= 0");
        }
        else if (a == "--backend")    (void)need_value(i, argc, argv, a);
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else throw std::runtime_error("Unknown argument: " + a);
    }
    cfg.backend = MHDBackend::GPU;
    if ((cfg.gpu_lifetime_opt || cfg.gpu_prim_cache) && cfg.gpu_advance != MHDGPUAdvanceMode::Opt) {
        throw std::runtime_error("--gpu-lifetime and --gpu-prim-cache are M3/opt-only MHD probes; use --advance opt");
    }
    if ((cfg.gpu_lifetime_opt || cfg.gpu_prim_cache) && cfg.solver != MHDSolverType::HLLD) {
        throw std::runtime_error("--gpu-lifetime and --gpu-prim-cache exist only for the HLLD kernel; the HLL path would silently ignore them and mislabel the run");
    }
}

static const char* gpu_variant_label(const ConfigMHD& cfg) {
    if (cfg.gpu_advance == MHDGPUAdvanceMode::Separate) return "M1";
    if (cfg.gpu_advance == MHDGPUAdvanceMode::Fused) return "M2";
    if (!cfg.gpu_lifetime_opt && !cfg.gpu_prim_cache) return "M3";
    if ( cfg.gpu_lifetime_opt && !cfg.gpu_prim_cache) return "M3-1";
    if (!cfg.gpu_lifetime_opt &&  cfg.gpu_prim_cache) return "M3-cache";
    return "M3-1-cache";
}

int main(int argc, char** argv) {
    try {
        ConfigMHD cfg;
        parse_args(argc, argv, cfg);

        std::cout << "Starting GPU simulation...\n";
        std::cout << "equation = MHD\n";
        std::cout << "backend = GPU\n";
        std::cout << "case = " << cli_mhd::case_name(cfg.case_type) << "\n";
        std::cout << "advance = " << cli_mhd::gpu_advance_name(cfg.gpu_advance) << "\n";
        std::cout << "gpu_lifetime_opt = " << (cfg.gpu_lifetime_opt ? "on" : "off") << "\n";
        std::cout << "gpu_prim_cache = " << (cfg.gpu_prim_cache ? "on" : "off") << "\n";
        std::cout << "gpu_variant = " << gpu_variant_label(cfg) << "\n";
        std::cout << "solver = " << cli_mhd::solver_name(cfg.solver) << "\n";
        std::cout << "io = " << (cfg.enable_io ? "on" : "off") << "\n";
        std::cout << "outputs = " << (cfg.enable_io ? cfg.num_outputs : 0) << "\n";
        std::cout << "nx = " << cfg.nx << ", ny = " << cfg.ny << ", ng = " << cfg.ng << "\n";
        std::cout << "t_end = " << cfg.t_end << ", CFL = " << cfg.cfl << "\n";

        const int status = solver_mhd::run_gpu(cfg);
        if (status != 0) {
            std::cerr << "GPU simulation failed.\n";
            return status;
        }

        std::cout << "GPU simulation finished.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
