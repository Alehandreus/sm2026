HOST_COMP ?= gcc

.PHONY: local starling clean
local:
	$(HOST_COMP) -std=c99 -O3 -fopenmp -DCOMPUTE_ERROR main_omp.c -lm -o main_omp

.PHONY: polus
starling polus: local

clean:
	rm -f main_omp
