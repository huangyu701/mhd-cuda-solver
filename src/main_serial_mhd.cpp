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
        << " --solver hll|hlld\n"
        << " --case orszagtang|briowu|rotor\n"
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
        if      (a == "--solver")  cfg.solver         = parse_solver(need_value(i, argc, argv, a));
        else if (a == "--case")    (void)need_value(i, argc, argv, a);
        else if (a == "--io")      cfg.enable_io      = parse_onoff(need_value(i, argc, argv, a), a);
        else if (a == "--nx")      cfg.nx             = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--ny")      cfg.ny             = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--max-steps") cfg.max_steps     = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--t-end")   cfg.t_end          = std::stod(need_value(i, argc, argv, a));
        else if (a == "--cfl")     cfg.cfl            = std::stod(need_value(i, argc, argv, a));
        else if (a == "--outputs") {
            cfg.num_outputs = std::stoi(need_value(i, argc, argv, a));
            if (cfg.num_outputs < 0) throw std::runtime_error("--outputs must be >= 0");
        }
        else if (a == "--backend" || a == "--advance") (void)need_value(i, argc, argv, a);
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else throw std::runtime_error("Unknown argument: " + a);
    }
    cfg.backend = MHDBackend::CPU;
}

int main(int argc, char** argv) {
    try {
        ConfigMHD cfg;
        parse_args(argc, argv, cfg);

        std::cout << "Starting serial simulation...\n";
        std::cout << "equation = MHD\n";
        std::cout << "backend = serial\n";
        std::cout << "case = " << cli_mhd::case_name(cfg.case_type) << "\n";
        std::cout << "solver = " << cli_mhd::solver_name(cfg.solver) << "\n";
        std::cout << "io = " << (cfg.enable_io ? "on" : "off") << "\n";
        std::cout << "outputs = " << (cfg.enable_io ? cfg.num_outputs : 0) << "\n";
        std::cout << "nx = " << cfg.nx << ", ny = " << cfg.ny << ", ng = " << cfg.ng << "\n";
        std::cout << "t_end = " << cfg.t_end << ", CFL = " << cfg.cfl << "\n";

        const int status = solver_mhd::run_cpu(cfg);
        if (status != 0) {
            std::cerr << "Serial simulation failed.\n";
            return status;
        }

        std::cout << "Serial simulation finished.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
