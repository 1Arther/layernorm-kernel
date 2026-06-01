# CUDA LayerNorm Kernel

本项目从零实现并测试了多个 CUDA LayerNorm kernel，用于练习 Transformer 中常见归一化算子的 CUDA 实现、优化和性能分析。

## Features

- Naive LayerNorm: shared memory reduction baseline
- Warp Reduce LayerNorm: 使用 `__shfl_down_sync` 降低 reduction 同步开销
- Float4 Vectorized LayerNorm: 使用 `float4` 提升访存效率
- Add + LayerNorm Separate Baseline
- Add + LayerNorm Fused Kernel: 融合 residual add 与 LayerNorm，减少中间张量读写和 kernel launch

## Formula

输入为二维矩阵 `input[M, N]`，每一行独立做 LayerNorm：

```text
mean = sum(x) / N
var  = sum(x^2) / N - mean^2
y    = (x - mean) / sqrt(var + eps) * gamma + beta

其中：

M: batch size 或 token 数
N: hidden size
gamma 和 beta 的 shape 为 [N]
每个 CUDA block 负责一行数据
Build

默认使用 sm_80：

make
./layernorm_bench

如果需要指定 GPU 架构：

make ARCH=sm_89
./layernorm_bench

手动编译：

nvcc -O3 -std=c++17 -arch=sm_80 main.cu LayerNorm_kernel.cu -o layernorm_bench

清理：

make clean
Kernels
1. Naive LayerNorm

使用 shared memory 做 block-level reduction：

1. 每个线程累加自己负责的 x 和 x^2
2. shared memory reduction 得到 sum 和 sum2
3. 计算 mean / variance / inv_std
4. 再遍历一遍输入，完成 normalize + gamma + beta
2. Warp Reduce LayerNorm

使用 warp-level shuffle reduction：

1. 每个 warp 内部用 __shfl_down_sync 完成求和
2. 每个 warp 的 lane 0 写入 shared memory
3. 第一个 warp 汇总所有 warp 的 partial sum

相比 naive 版本，它减少了 shared memory 访问和 block-level synchronization。

3. Float4 Vectorized LayerNorm

使用 float4 向量化读写：

float4 v = row_input4[i];

该版本要求：

N % 4 == 0

常见 hidden size，例如 512 / 1024 / 2048 / 4096 / 8192，可以直接使用。

4. Add + LayerNorm Fused

Separate baseline:

tmp = input + residual
output = LayerNorm(tmp, gamma, beta)

Fused kernel:

output = LayerNorm(input + residual, gamma, beta)

融合后的优势：

1. 减少一次 kernel launch
2. 避免中间张量 tmp 的 global memory 写入
3. 避免 LayerNorm 再次从 global memory 读取 tmp
Benchmark Results

测试 GPU 的 SM 数量为 84。

LayerNorm
M	N	naive_ms	warp_ms	vec4_ms	vec4 speedup	vec4 GB/s	max error
128	512	0.0040	0.0037	0.0035	1.166x	379.82	9.54e-07
128	1024	0.0041	0.0037	0.0037	1.120x	715.08	1.31e-06
512	1024	0.0072	0.0053	0.0048	1.493x	2174.10	1.79e-06
1024	4096	0.0867	0.0864	0.0809	1.072x	1037.49	3.58e-06
256	50000	0.3290	0.3262	0.2872	1.146x	891.46	1.16e-05

说明：GB/s 为根据理论访存量估算的 effective bandwidth，不是 Nsight Compute 直接测得的 DRAM throughput。

Add + LayerNorm: Separate vs Fused
M	N	separate_ms	fused_ms	speedup	separate GB/s	fused GB/s	max error
128	512	0.0056	0.0035	1.597x	371.69	519.42	1.43e-06
128	1024	0.0062	0.0038	1.611x	678.15	955.73	2.15e-06
512	1024	0.0177	0.0072	2.473x	946.50	2048.00	2.38e-06
1024	1024	0.0348	0.0246	1.412x	965.18	1192.18	2.38e-06
1024	8192	0.3611	0.2928	1.234x	743.31	802.27	6.68e-06
256	50000	0.5808	0.4715	1.232x	705.22	760.14	1.81e-05
Conclusion

实验结果表明：

Warp-level reduction 能减少 shared memory reduction 的同步开销。
Float4 vectorized load/store 能提升访存效率。
单独 LayerNorm 的优化收益相对温和，因为它同时受到 reduction、同步和访存影响。
Add + LayerNorm fused 的收益更明显，因为它减少了中间张量 tmp 的 global memory 写回与再次读取，同时减少了一次 kernel launch。
所有 CUDA kernel 与 CPU reference 的最大绝对误差保持在 1e-6 ~ 1e-5 量级。
Interview Explanation

可以这样介绍这个项目：

我实现了 LayerNorm 的多个 CUDA 版本，包括 shared memory reduction baseline、
warp shuffle reduction 版本、float4 vectorized 版本，以及 Add + LayerNorm fused 版本。

LayerNorm 每个 block 处理一行 hidden states，先并行统计 sum 和 sum of squares，
然后计算 mean 和 variance，最后完成 normalize、scale、bias。

优化上，我先用 warp-level shuffle reduce 减少 shared memory 和同步开销，
再用 float4 提高 global memory load/store 的效率。

更明显的收益来自算子融合。Separate baseline 需要先把 input + residual 写成 tmp，
再由 LayerNorm kernel 读取 tmp；fused 版本不保存中间 tmp，
而是在一个 kernel 中重新计算 input + residual 并完成归一化。
这样减少了中间张量的读写和一次 kernel launch。
Future Work
支持 FP16 / half2
支持 N % 4 != 0 的 tail 处理
使用 Nsight Compute 分析实际 DRAM throughput、occupancy、warp stall 原因
实现 fused residual + bias + LayerNorm
对比 cuDNN / FasterTransformer / xFormers 等高性能实现
