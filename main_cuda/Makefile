ARCH ?= sm_75
HOST_COMP ?= mpicc
NVCC ?= nvcc
CUDA_HOME ?= /opt/cuda
MPI_CPPFLAGS = $(shell $(HOST_COMP) --showme:compile)
MPI_LIBS =
CUDA_LIBDIR = $(CUDA_HOME)/lib64

.PHONY: local polus clean
local: build

polus: ARCH = sm_60
polus: CUDA_HOME = /usr/local/cuda-10.2
polus: NVCC = $(CUDA_HOME)/bin/nvcc
polus: MPI_CPPFLAGS = $(filter -I%,$(shell $(HOST_COMP) -show))
polus: MPI_LIBS = -L/opt/ibm/spectrum_mpi/lib -lmpi_ibm -lmpiprofilesupport
polus: build

.PHONY: build
build:
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) $(MPI_CPPFLAGS) -c main_cuda.cu -o main_cuda.o
	$(HOST_COMP) main_cuda.o $(MPI_LIBS) -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcudart -lstdc++ -lm -o main_cuda

clean:
	rm -f main_cuda main_cuda.o
