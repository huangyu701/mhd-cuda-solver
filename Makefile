CXX      := icpc
MPICXX   := mpicxx
NVCC     := nvcc

CXXSTD   := -std=c++17
OPT      := -O3 -DNDEBUG
WARN     := -Wall -Wextra
INC      := -Iinclude

CXXFLAGS := $(CXXSTD) $(OPT) $(WARN) $(INC) -march=native
MPIFLAGS := $(CXXSTD) $(OPT) $(WARN) $(INC) -march=native -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX


# OpenMP is opt-in for row-chunked CPU paths. The original Euler targets stay
# untouched; MHD and Euler _opt solvers default to one OpenMP thread unless
# OMP_NUM_THREADS is set explicitly, so pure-MPI runs do not oversubscribe.
mhd_serial: CXXFLAGS += -fopenmp
mhd_mpi:    MPIFLAGS += -fopenmp
euler_serial_opt: CXXFLAGS += -fopenmp
euler_mpi_opt:    MPIFLAGS += -fopenmp

CUDA_ARCH := sm_80
NVCCSTD   := -std=c++17

PTXASINFO := -Xptxas=-v

NVCCFLAGS := $(NVCCSTD) $(OPT) $(INC) \
             -arch=$(CUDA_ARCH) \
             --use_fast_math \
             $(PTXASINFO) \
             -Xcompiler="-O3 -DNDEBUG -march=native"

# Opt-in cross-check build: `make mhd_gpu FMAD=false` disables FMA contraction
# (overriding --use_fast_math's fmad=true), which makes the three GPU advance
# modes (fused/separate/opt) byte-identical -- handy for MD5-comparing them.
# Production builds keep the default fast-math contraction; verification may override it.
ifeq ($(FMAD),false)
NVCCFLAGS += --fmad=false
endif

EULER_KERNEL_CPP := \
    src/cpu/boundary_cpu_euler.cpp \
    src/cpu/cases_cpu_euler.cpp \
    src/cpu/timestep_cpu_euler.cpp \
    src/cpu/io_euler.cpp

SERIAL_CPP := \
    src/main_serial_euler.cpp \
    src/cpu/solver_cpu_euler.cpp \
    $(EULER_KERNEL_CPP)

MPI_CPP := \
    src/main_mpi_euler.cpp \
    src/cpu/solver_mpi_euler.cpp \
    $(EULER_KERNEL_CPP)

# Optimisation-parity Euler variants for the Report-2 old-vs-new comparison
# (see solver_*_euler_opt.cpp): the ORIGINAL Euler sources and targets above
# are untouched, these link the _opt copies that carry the common CPU
# optimisations (amax fold, OpenMP row chunking, persistent halo,
# and Iallreduce). The original MPI path is byte-identical to serial; the opt
# paths pass the declared floating-point tolerance. Both MPI solvers store the
# serial grid spacing verbatim via with_exact_spacing, avoiding rank-offset
# spacing round-off.
SERIAL_OPT_CPP := \
    src/main_serial_euler.cpp \
    src/cpu/solver_cpu_euler_opt.cpp \
    $(EULER_KERNEL_CPP)

MPI_OPT_CPP := \
    src/main_mpi_euler.cpp \
    src/cpu/solver_mpi_euler_opt.cpp \
    $(EULER_KERNEL_CPP)

GPU_CU := \
    src/main_gpu_euler.cu \
    $(EULER_KERNEL_CPP) \
    src/gpu/advance_gpu_euler.cu \
    src/gpu/boundary_gpu_euler.cu \
    src/gpu/cases_gpu_euler.cu \
    src/gpu/device_grid_euler.cu \
    src/gpu/flux_gpu_euler.cu \
    src/gpu/reconstruct_gpu_euler.cu \
    src/gpu/solver_gpu_euler.cu \
    src/gpu/timestep_gpu_euler.cu \
    src/gpu/update_gpu_euler.cu

MHD_KERNEL_CPP := \
    src/cpu/boundary_cpu_mhd.cpp \
    src/cpu/cases_cpu_mhd.cpp \
    src/cpu/timestep_cpu_mhd.cpp \
    src/cpu/io_mhd.cpp

MHD_CPP := \
    src/main_serial_mhd.cpp \
    src/cpu/solver_cpu_mhd.cpp \
    $(MHD_KERNEL_CPP)

MHD_MPI_CPP := \
    src/main_mpi_mhd.cpp \
    src/cpu/solver_mpi_mhd.cpp \
    $(MHD_KERNEL_CPP)

MHD_GPU_CU := \
    src/main_gpu_mhd.cu \
    src/gpu/solver_gpu_mhd.cu \
    src/gpu/advance_gpu_mhd.cu \
    src/gpu/reconstruct_gpu_mhd.cu \
    src/gpu/flux_gpu_mhd.cu \
    src/gpu/update_gpu_mhd.cu \
    src/gpu/cases_gpu_mhd.cu \
    src/gpu/boundary_gpu_mhd.cu \
    src/gpu/timestep_gpu_mhd.cu \
    src/gpu/device_grid_mhd.cu \
    $(MHD_KERNEL_CPP)

.PHONY: all clean mhd mhd_mpi mhd_gpu mhd_verify mhd_cpu_verify euler_verify euler_gpu_verify

all: euler_serial euler_mpi euler_gpu mhd_serial mhd_mpi mhd_gpu

mhd: mhd_serial mhd_mpi mhd_gpu

# Guard for the three GPU advance modes: rebuilds mhd_gpu with FMA contraction
# off and checks fused/separate/opt are byte-identical (Orszag-Tang + Brio-Wu).
# This is the backstop that catches any per-cell math drifting between modes
# (signal speed, reconstruct, flux, ...). Run after touching any GPU kernel.
mhd_verify:
	scripts/verify_gpu_mode_bitexact.sh


# Guard for the MHD CPU family: serial/OpenMP and MPI/hybrid runs must produce
# byte-identical snapshots for the shipped cases and both Riemann solvers.
mhd_cpu_verify:
	scripts/verify_mhd_cpu_bitexact.sh

# Guard for the Euler CPU family: builds all four Euler binaries and checks
# serial / MPI (orig + opt, several decompositions incl. non-pow2 grids) /
# OpenMP / hybrid all write byte-identical CSVs. Run after touching any Euler
# CPU source or a shared header (host grid, cases, boundary, timestep).
euler_verify:
	scripts/verify_euler_bitexact.sh

# Guard for the Euler GPU advance modes (the Euler analog of mhd_verify):
# rebuilds euler_gpu with FMA contraction off and checks separate/fused (plus
# the fused lifetime/prim-cache variants) write byte-identical CSVs
# (shockbubble x hll/hllc/exact + riemann2d x hll/hllc). Made possible by the
# shared euler::maxSignalSpeed dt expression (2026-07-10). Run after touching
# any Euler GPU kernel or a shared header.
euler_gpu_verify:
	scripts/verify_euler_gpu_bitexact.sh

mhd_serial: $(MHD_CPP)
	$(CXX) $(CXXFLAGS) -o $@ $^

mhd_mpi: $(MHD_MPI_CPP)
	$(MPICXX) $(MPIFLAGS) -o $@ $^

mhd_gpu: $(MHD_GPU_CU)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

euler_serial: $(SERIAL_CPP)
	$(CXX) $(CXXFLAGS) -o $@ $^

euler_mpi: $(MPI_CPP)
	$(MPICXX) $(MPIFLAGS) -o $@ $^

euler_serial_opt: $(SERIAL_OPT_CPP)
	$(CXX) $(CXXFLAGS) -o $@ $^

euler_mpi_opt: $(MPI_OPT_CPP)
	$(MPICXX) $(MPIFLAGS) -o $@ $^

euler_gpu: $(GPU_CU)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

clean:
	rm -f euler_serial euler_mpi euler_gpu euler_serial_opt euler_mpi_opt mhd_serial mhd_mpi mhd_gpu
