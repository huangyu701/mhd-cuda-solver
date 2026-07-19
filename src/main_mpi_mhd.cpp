#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include <mpi.h>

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
        << " --mpi-px N   (required, >0, px*py == MPI ranks)\n"
        << " --mpi-py N   (required, >0)\n"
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
        else if (a == "--mpi-px")  cfg.mpi_px         = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--mpi-py")  cfg.mpi_py         = std::stoi(need_value(i, argc, argv, a));
        else if (a == "--outputs") {
            cfg.num_outputs = std::stoi(need_value(i, argc, argv, a));
            if (cfg.num_outputs < 0) throw std::runtime_error("--outputs must be >= 0");
        }
        else if (a == "--backend") (void)need_value(i, argc, argv, a);
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else throw std::runtime_error("Unknown argument: " + a);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int exit_code = 0;
    try {
        ConfigMHD cfg;
        parse_args(argc, argv, cfg);

        if (rank == 0) {
            std::cout << "Starting MPI simulation...\n";
            std::cout << "equation = MHD\n";
            std::cout << "backend = MPI\n";
            std::cout << "MPI ranks = " << size << "\n";
            std::cout << "case = " << cli_mhd::case_name(cfg.case_type) << "\n";
            std::cout << "solver = " << cli_mhd::solver_name(cfg.solver) << "\n";
            std::cout << "io = " << (cfg.enable_io ? "on" : "off") << "\n";
            std::cout << "outputs = " << (cfg.enable_io ? cfg.num_outputs : 0) << "\n";
            std::cout << "nx = " << cfg.nx << ", ny = " << cfg.ny << ", ng = " << cfg.ng << "\n";
            std::cout << "mpi_px = " << cfg.mpi_px << ", mpi_py = " << cfg.mpi_py << "\n";
            std::cout << "t_end = " << cfg.t_end << ", CFL = " << cfg.cfl << "\n";
        }

        const int status = solver_mhd::run_mpi(cfg);
        if (status != 0) {
            if (rank == 0) std::cerr << "MPI simulation failed.\n";
            exit_code = status;
        } else if (rank == 0) {
            std::cout << "MPI simulation finished.\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "[rank " << rank << "] Error: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) MPI_Finalize();
    return exit_code;
}
