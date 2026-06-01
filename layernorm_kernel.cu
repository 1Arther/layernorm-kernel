#include <cuda_runtime.h>
#include <math.h>
#include <cstdio>

// ============================================================
// warp reduce helper
// ============================================================

__inline__ __device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================
// 1. naive LayerNorm
// y = (x - mean) / sqrt(var + eps) * gamma + beta
// ============================================================

template <int BLOCK_SIZE>
__global__ void layernorm_naive_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int M,
    int N,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= M) return;

    const float* row_input = input + row * N;
    float* row_output = output + row * N;

    __shared__ float smem_sum[BLOCK_SIZE];
    __shared__ float smem_sum2[BLOCK_SIZE];

    float sum = 0.0f;
    float sum2 = 0.0f;

    for (int i = tid; i < N; i += BLOCK_SIZE) {
        float v = row_input[i];
        sum += v;
        sum2 += v * v;
    }

    smem_sum[tid] = sum;
    smem_sum2[tid] = sum2;
    __syncthreads();

    for (int offset = BLOCK_SIZE / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            smem_sum[tid] += smem_sum[tid + offset];
            smem_sum2[tid] += smem_sum2[tid + offset];
        }
        __syncthreads();
    }

    sum = smem_sum[0];
    sum2 = smem_sum2[0];

    float mean = sum / static_cast<float>(N);
    float var = sum2 / static_cast<float>(N) - mean * mean;
    var = fmaxf(var, 0.0f);

    float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < N; i += BLOCK_SIZE) {
        float v = row_input[i];
        row_output[i] = (v - mean) * inv_std * gamma[i] + beta[i];
    }
}

// ============================================================
// 2. warp reduce LayerNorm
// ============================================================

template <int BLOCK_SIZE>
__global__ void layernorm_warp_reduce_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int M,
    int N,
    float eps
) {
    static_assert(BLOCK_SIZE >= 32, "BLOCK_SIZE must be >= 32");
    static_assert(BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be multiple of 32");

    constexpr int WARP_SIZE = 32;
    constexpr int WARP_NUM = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    if (row >= M) return;

    int warpId = tid / WARP_SIZE;
    int laneId = tid % WARP_SIZE;

    const float* row_input = input + row * N;
    float* row_output = output + row * N;

    __shared__ float smem_sum[WARP_NUM];
    __shared__ float smem_sum2[WARP_NUM];

    float sum = 0.0f;
    float sum2 = 0.0f;

    for (int i = tid; i < N; i += BLOCK_SIZE) {
        float v = row_input[i];
        sum += v;
        sum2 += v * v;
    }

    sum = warp_reduce_sum(sum);
    sum2 = warp_reduce_sum(sum2);

    if (laneId == 0) {
        smem_sum[warpId] = sum;
        smem_sum2[warpId] = sum2;
    }

    __syncthreads();

    if (warpId == 0) {
        sum = laneId < WARP_NUM ? smem_sum[laneId] : 0.0f;
        sum2 = laneId < WARP_NUM ? smem_sum2[laneId] : 0.0f;

        sum = warp_reduce_sum(sum);
        sum2 = warp_reduce_sum(sum2);
    }

    if (tid == 0) {
        smem_sum[0] = sum;
        smem_sum2[0] = sum2;
    }

    __syncthreads();

    float block_sum = smem_sum[0];
    float block_sum2 = smem_sum2[0];

    float mean = block_sum / static_cast<float>(N);
    float var = block_sum2 / static_cast<float>(N) - mean * mean;
    var = fmaxf(var, 0.0f);

    float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < N; i += BLOCK_SIZE) {
        float v = row_input[i];
        row_output[i] = (v - mean) * inv_std * gamma[i] + beta[i];
    }
}

// ============================================================
// 3. warp reduce + float4 LayerNorm
// 要求 N % 4 == 0
// ============================================================

template <int BLOCK_SIZE>
__global__ void layernorm_warp_reduce_float4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int M,
    int N,
    float eps
) {
    static_assert(BLOCK_SIZE >= 32, "BLOCK_SIZE must be >= 32");
    static_assert(BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be multiple of 32");

    constexpr int WARP_SIZE = 32;
    constexpr int WARP_NUM = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    if (row >= M) return;

    int warpId = tid / WARP_SIZE;
    int laneId = tid % WARP_SIZE;

    const float* row_input = input + row * N;
    float* row_output = output + row * N;

    const float4* row_input4 = reinterpret_cast<const float4*>(row_input);
    const float4* row_gamma4 = reinterpret_cast<const float4*>(gamma);
    const float4* row_beta4 = reinterpret_cast<const float4*>(beta);
    float4* row_output4 = reinterpret_cast<float4*>(row_output);

    int N4 = N / 4;

    __shared__ float smem_sum[WARP_NUM];
    __shared__ float smem_sum2[WARP_NUM];

    float sum = 0.0f;
    float sum2 = 0.0f;

    for (int i = tid; i < N4; i += BLOCK_SIZE) {
        float4 v = row_input4[i];

        sum += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x
              + v.y * v.y
              + v.z * v.z
              + v.w * v.w;
    }

    sum = warp_reduce_sum(sum);
    sum2 = warp_reduce_sum(sum2);

    if (laneId == 0) {
        smem_sum[warpId] = sum;
        smem_sum2[warpId] = sum2;
    }

    __syncthreads();

    if (warpId == 0) {
        sum = laneId < WARP_NUM ? smem_sum[laneId] : 0.0f;
        sum2 = laneId < WARP_NUM ? smem_sum2[laneId] : 0.0f;

        sum = warp_reduce_sum(sum);
        sum2 = warp_reduce_sum(sum2);
    }

    if (tid == 0) {
        smem_sum[0] = sum;
        smem_sum2[0] = sum2;
    }

    __syncthreads();

    float block_sum = smem_sum[0];
    float block_sum2 = smem_sum2[0];

    float mean = block_sum / static_cast<float>(N);
    float var = block_sum2 / static_cast<float>(N) - mean * mean;
    var = fmaxf(var, 0.0f);

    float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < N4; i += BLOCK_SIZE) {
        float4 v = row_input4[i];
        float4 g = row_gamma4[i];
        float4 b = row_beta4[i];

        float4 out;

        out.x = (v.x - mean) * inv_std * g.x + b.x;
        out.y = (v.y - mean) * inv_std * g.y + b.y;
        out.z = (v.z - mean) * inv_std * g.z + b.z;
        out.w = (v.w - mean) * inv_std * g.w + b.w;

        row_output4[i] = out;
    }
}

// ============================================================
// 4. add kernel: tmp = input + residual
// separate baseline 用
// 要求 N % 4 == 0
// ============================================================

template <int BLOCK_SIZE>
__global__ void add_vec4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    float* __restrict__ tmp,
    int M,
    int N
) {
    int tid = threadIdx.x;
    int row = blockIdx.x;

    if (row >= M) return;

    const float* row_input = input + row * N;
    const float* row_residual = residual + row * N;
    float* row_tmp = tmp + row * N;

    const float4* row_input4 = reinterpret_cast<const float4*>(row_input);
    const float4* row_residual4 = reinterpret_cast<const float4*>(row_residual);
    float4* row_tmp4 = reinterpret_cast<float4*>(row_tmp);

    int N4 = N / 4;

    for (int i = tid; i < N4; i += BLOCK_SIZE) {
        float4 x = row_input4[i];
        float4 r = row_residual4[i];

        float4 out;
        out.x = x.x + r.x;
        out.y = x.y + r.y;
        out.z = x.z + r.z;
        out.w = x.w + r.w;

        row_tmp4[i] = out;
    }
}

// ============================================================
// 5. fused add + LayerNorm
// output = LayerNorm(input + residual, gamma, beta)
// 要求 N % 4 == 0
// ============================================================

template <int BLOCK_SIZE>
__global__ void add_layernorm_fusion_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ residual,
    float* __restrict__ output,
    int M,
    int N,
    float eps
) {
    static_assert(BLOCK_SIZE >= 32, "BLOCK_SIZE must be >= 32");
    static_assert(BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be multiple of 32");

    constexpr int WARP_SIZE = 32;
    constexpr int WARP_NUM = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    if (row >= M) return;

    int warpId = tid / WARP_SIZE;
    int laneId = tid % WARP_SIZE;

    const float* row_input = input + row * N;
    const float* row_residual = residual + row * N;
    float* row_output = output + row * N;

    const float4* row_input4 = reinterpret_cast<const float4*>(row_input);
    const float4* row_residual4 = reinterpret_cast<const float4*>(row_residual);
    const float4* row_gamma4 = reinterpret_cast<const float4*>(gamma);
    const float4* row_beta4 = reinterpret_cast<const float4*>(beta);
    float4* row_output4 = reinterpret_cast<float4*>(row_output);

    int N4 = N / 4;

    __shared__ float smem_sum[WARP_NUM];
    __shared__ float smem_sum2[WARP_NUM];

    float sum = 0.0f;
    float sum2 = 0.0f;

    // 第一遍：统计 z = input + residual 的 sum 和 sum2
    for (int i = tid; i < N4; i += BLOCK_SIZE) {
        float4 x = row_input4[i];
        float4 r = row_residual4[i];

        float4 v;
        v.x = x.x + r.x;
        v.y = x.y + r.y;
        v.z = x.z + r.z;
        v.w = x.w + r.w;

        sum += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x
              + v.y * v.y
              + v.z * v.z
              + v.w * v.w;
    }

    sum = warp_reduce_sum(sum);
    sum2 = warp_reduce_sum(sum2);

    if (laneId == 0) {
        smem_sum[warpId] = sum;
        smem_sum2[warpId] = sum2;
    }

    __syncthreads();

    if (warpId == 0) {
        sum = laneId < WARP_NUM ? smem_sum[laneId] : 0.0f;
        sum2 = laneId < WARP_NUM ? smem_sum2[laneId] : 0.0f;

        sum = warp_reduce_sum(sum);
        sum2 = warp_reduce_sum(sum2);
    }

    if (tid == 0) {
        smem_sum[0] = sum;
        smem_sum2[0] = sum2;
    }

    __syncthreads();

    float block_sum = smem_sum[0];
    float block_sum2 = smem_sum2[0];

    float mean = block_sum / static_cast<float>(N);
    float var = block_sum2 / static_cast<float>(N) - mean * mean;
    var = fmaxf(var, 0.0f);

    float inv_std = rsqrtf(var + eps);

    // 第二遍：重新计算 z = input + residual，然后 LayerNorm
    for (int i = tid; i < N4; i += BLOCK_SIZE) {
        float4 x = row_input4[i];
        float4 r = row_residual4[i];
        float4 g = row_gamma4[i];
        float4 b = row_beta4[i];

        float4 v;
        v.x = x.x + r.x;
        v.y = x.y + r.y;
        v.z = x.z + r.z;
        v.w = x.w + r.w;

        float4 out;

        out.x = (v.x - mean) * inv_std * g.x + b.x;
        out.y = (v.y - mean) * inv_std * g.y + b.y;
        out.z = (v.z - mean) * inv_std * g.z + b.z;
        out.w = (v.w - mean) * inv_std * g.w + b.w;

        row_output4[i] = out;
    }
}

// ============================================================
// wrappers
// ============================================================

extern "C" void launch_layernorm_naive(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    dim3 grid(M);

    if (block_size == 128) {
        layernorm_naive_kernel<128><<<grid, 128>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 256) {
        layernorm_naive_kernel<256><<<grid, 256>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 512) {
        layernorm_naive_kernel<512><<<grid, 512>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else {
        fprintf(stderr, "Unsupported block_size = %d\n", block_size);
    }
}

extern "C" void launch_layernorm_warp(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    dim3 grid(M);

    if (block_size == 128) {
        layernorm_warp_reduce_kernel<128><<<grid, 128>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 256) {
        layernorm_warp_reduce_kernel<256><<<grid, 256>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 512) {
        layernorm_warp_reduce_kernel<512><<<grid, 512>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else {
        fprintf(stderr, "Unsupported block_size = %d\n", block_size);
    }
}

extern "C" void launch_layernorm_vec4(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    if (N % 4 != 0) {
        launch_layernorm_warp(d_input, d_gamma, d_beta, d_output, M, N, eps, block_size);
        return;
    }

    dim3 grid(M);

    if (block_size == 128) {
        layernorm_warp_reduce_float4_kernel<128><<<grid, 128>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 256) {
        layernorm_warp_reduce_float4_kernel<256><<<grid, 256>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 512) {
        layernorm_warp_reduce_float4_kernel<512><<<grid, 512>>>(d_input, d_gamma, d_beta, d_output, M, N, eps);
    } else {
        fprintf(stderr, "Unsupported block_size = %d\n", block_size);
    }
}

extern "C" void launch_layernorm_dispatch(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    if (N % 4 == 0) {
        launch_layernorm_vec4(d_input, d_gamma, d_beta, d_output, M, N, eps, block_size);
    } else {
        launch_layernorm_warp(d_input, d_gamma, d_beta, d_output, M, N, eps, block_size);
    }
}

// ============================================================
// Add + LayerNorm separate
// tmp = input + residual
// output = LayerNorm(tmp, gamma, beta)
// ============================================================

extern "C" void launch_add_layernorm_separate(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    const float* d_residual,
    float* d_tmp,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    if (N % 4 != 0) {
        fprintf(stderr, "launch_add_layernorm_separate only supports N %% 4 == 0, got N = %d\n", N);
        return;
    }

    dim3 grid(M);

    if (block_size == 128) {
        add_vec4_kernel<128><<<grid, 128>>>(d_input, d_residual, d_tmp, M, N);
        layernorm_warp_reduce_float4_kernel<128><<<grid, 128>>>(d_tmp, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 256) {
        add_vec4_kernel<256><<<grid, 256>>>(d_input, d_residual, d_tmp, M, N);
        layernorm_warp_reduce_float4_kernel<256><<<grid, 256>>>(d_tmp, d_gamma, d_beta, d_output, M, N, eps);
    } else if (block_size == 512) {
        add_vec4_kernel<512><<<grid, 512>>>(d_input, d_residual, d_tmp, M, N);
        layernorm_warp_reduce_float4_kernel<512><<<grid, 512>>>(d_tmp, d_gamma, d_beta, d_output, M, N, eps);
    } else {
        fprintf(stderr, "Unsupported block_size = %d\n", block_size);
    }
}

// ============================================================
// Add + LayerNorm fused
// output = LayerNorm(input + residual, gamma, beta)
// ============================================================

extern "C" void launch_add_layernorm_fusion(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    const float* d_residual,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    if (N % 4 != 0) {
        fprintf(stderr, "launch_add_layernorm_fusion only supports N %% 4 == 0, got N = %d\n", N);
        return;
    }

    dim3 grid(M);

    if (block_size == 128) {
        add_layernorm_fusion_kernel<128><<<grid, 128>>>(d_input, d_gamma, d_beta, d_residual, d_output, M, N, eps);
    } else if (block_size == 256) {
        add_layernorm_fusion_kernel<256><<<grid, 256>>>(d_input, d_gamma, d_beta, d_residual, d_output, M, N, eps);
    } else if (block_size == 512) {
        add_layernorm_fusion_kernel<512><<<grid, 512>>>(d_input, d_gamma, d_beta, d_residual, d_output, M, N, eps);
    } else {
        fprintf(stderr, "Unsupported block_size = %d\n", block_size);
    }
}