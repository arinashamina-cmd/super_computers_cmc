CXX = g++
MPICXX = mpicxx
NVCC = nvcc
ARCH = sm_60
HOST_COMP = mpicc
FLAGS = -O3 -std=c++11 -Wall -Wextra
MPI_FLAGS = $(filter -I% -L% -l%,$(shell $(MPICXX) --showme:compile) $(shell $(MPICXX) --showme:link)) -Xcompiler -pthread

all: serial openmp mpi hybrid gpu

serial: cpu.cpp
	$(CXX) $(FLAGS) $< -o $@

openmp: cpu.cpp
	$(CXX) $(FLAGS) -fopenmp $< -o $@

mpi: mpi.cpp grid.hpp
	$(MPICXX) $(FLAGS) $< -o $@

hybrid: mpi.cpp grid.hpp
	$(MPICXX) $(FLAGS) -fopenmp $< -o $@

gpu: gpu.cu grid.hpp
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) $(MPI_FLAGS) $< -o $@ -lstdc++ -lm

clean:
	rm -f serial openmp mpi hybrid gpu
