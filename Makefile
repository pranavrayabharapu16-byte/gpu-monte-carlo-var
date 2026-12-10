# Makefile for the Monte Carlo Value-at-Risk project.
#
# The .RECIPEPREFIX line lets recipes start with ">" instead of a tab,
# so this file works when edited in a browser.
#
# GPU architectures: sm_75 and newer (CUDA 13 dropped sm_70 / Volta).
.RECIPEPREFIX = >

NVCC ?= nvcc
CXX ?= g++
NVCCFLAGS ?= -O3 -std=c++17 \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89
CXXFLAGS ?= -O3 -std=c++17
SRC = src/monte_carlo_var.cu

all: monte_carlo_var

# GPU build (needs the CUDA Toolkit).
monte_carlo_var: $(SRC)
> $(NVCC) $(NVCCFLAGS) $(SRC) -o monte_carlo_var -lcurand

# CPU-only build with g++ (no CUDA Toolkit needed).
cpu: monte_carlo_var_cpu

monte_carlo_var_cpu: $(SRC)
> $(CXX) $(CXXFLAGS) -x c++ $(SRC) -o monte_carlo_var_cpu

run: monte_carlo_var
> ./monte_carlo_var

verify: monte_carlo_var
> ./monte_carlo_var 200000 --verify

clean:
> rm -f monte_carlo_var monte_carlo_var_cpu

.PHONY: all cpu run verify clean
