HOST_COMP ?= gcc

.PHONY: local starling clean
local:
	$(HOST_COMP) -std=c99 -O3 -DCOMPUTE_ERROR main_seq.c -lm -o main_seq

.PHONY: polus
starling polus: local

clean:
	rm -f main_seq
