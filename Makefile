NVCC ?= nvcc
ARCH ?= sm_80
TARGET = layernorm_bench

SRC = main.cu LayerNorm_kernel.cu

all:
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET) *.o
