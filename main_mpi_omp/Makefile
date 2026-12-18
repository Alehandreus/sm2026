HOST_COMP ?= mpicc
STARLING_MPI ?= /usr/lib/a3net/mpich

.PHONY: local starling clean
local:
	$(HOST_COMP) -std=c99 -O3 -fopenmp main_mpi_omp.c -lm -o main_mpi_omp

starling: HOST_COMP = $(STARLING_MPI)/bin/mpicc
starling: local

clean:
	rm -f main_mpi_omp
