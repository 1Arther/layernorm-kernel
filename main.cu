#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = call;                                                 \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)              \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// ============================================================
// LayerNorm_kernel.cu 里的 wrapper 声明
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
);

extern "C" void launch_layernorm_warp(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
);

extern "C" void launch_layernorm_vec4(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
);

extern "C" void launch_layernorm_dispatch(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
);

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
);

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
);

struct BenchConfig {
    int M;
    int N;
    int block_size;
    int warmup;
    int repeat;
};

using Launcher = void (*)(
    const float*,
    const float*,
    const float*,
    float*,
    int,
    int,
    float,
    int
);

// ============================================================
// common helpers
// ============================================================

float max_abs_error(
    const std::vector<float>& ref,
    const std::vector<float>& out
) {
    float err = 0.0f;

    for (size_t i = 0; i < ref.size(); ++i) {
        err = std::max(err, std::fabs(ref[i] - out[i]));
    }

    return err;
}

// ============================================================
// CPU reference
// ============================================================

void layernorm_cpu_reference(
    const std::vector<float>& input,
    const std::vector<float>& gamma,
    const std::vector<float>& beta,
    std::vector<float>& output,
    int M,
    int N,
    float eps
) {
    for (int r = 0; r < M; ++r) {
        const float* row_input = input.data() + r * N;
        float* row_output = output.data() + r * N;

        float sum = 0.0f;
        float sum2 = 0.0f;

        for (int c = 0; c < N; ++c) {
            float v = row_input[c];
            sum += v;
            sum2 += v * v;
        }

        float mean = sum / static_cast<float>(N);
        float var = sum2 / static_cast<float>(N) - mean * mean;
        var = std::max(var, 0.0f);

        float inv_std = 1.0f / std::sqrt(var + eps);

        for (int c = 0; c < N; ++c) {
            float v = row_input[c];
            row_output[c] = (v - mean) * inv_std * gamma[c] + beta[c];
        }
    }
}

void add_layernorm_cpu_reference(
    const std::vector<float>& input,
    const std::vector<float>& gamma,
    const std::vector<float>& beta,
    const std::vector<float>& residual,
    std::vector<float>& output,
    int M,
    int N,
    float eps
) {
    for (int r = 0; r < M; ++r) {
        const float* row_input = input.data() + r * N;
        const float* row_residual = residual.data() + r * N;
        float* row_output = output.data() + r * N;

        float sum = 0.0f;
        float sum2 = 0.0f;

        for (int c = 0; c < N; ++c) {
            float v = row_input[c] + row_residual[c];
            sum += v;
            sum2 += v * v;
        }

        float mean = sum / static_cast<float>(N);
        float var = sum2 / static_cast<float>(N) - mean * mean;
        var = std::max(var, 0.0f);

        float inv_std = 1.0f / std::sqrt(var + eps);

        for (int c = 0; c < N; ++c) {
            float v = row_input[c] + row_residual[c];
            row_output[c] = (v - mean) * inv_std * gamma[c] + beta[c];
        }
    }
}

// ============================================================
// correctness
// ============================================================

float check_correctness(
    Launcher launcher,
    const std::vector<float>& h_ref,
    std::vector<float>& h_out,
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size
) {
    size_t bytes = static_cast<size_t>(M) * N * sizeof(float);

    launcher(d_input, d_gamma, d_beta, d_output, M, N, eps, block_size);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        h_out.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    return max_abs_error(h_ref, h_out);
}

float check_add_layernorm_separate_correctness(
    const std::vector<float>& h_ref,
    std::vector<float>& h_out,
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
    size_t bytes = static_cast<size_t>(M) * N * sizeof(float);

    launch_add_layernorm_separate(
        d_input,
        d_gamma,
        d_beta,
        d_residual,
        d_tmp,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        h_out.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    return max_abs_error(h_ref, h_out);
}

float check_add_layernorm_fusion_correctness(
    const std::vector<float>& h_ref,
    std::vector<float>& h_out,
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
    size_t bytes = static_cast<size_t>(M) * N * sizeof(float);

    launch_add_layernorm_fusion(
        d_input,
        d_gamma,
        d_beta,
        d_residual,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        h_out.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    return max_abs_error(h_ref, h_out);
}

// ============================================================
// benchmark
// ============================================================

float benchmark_kernel(
    Launcher launcher,
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; ++i) {
        launcher(d_input, d_gamma, d_beta, d_output, M, N, eps, block_size);
    }

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        launcher(d_input, d_gamma, d_beta, d_output, M, N, eps, block_size);
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    return total_ms / static_cast<float>(repeat);
}

float benchmark_add_layernorm_separate(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    const float* d_residual,
    float* d_tmp,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; ++i) {
        launch_add_layernorm_separate(
            d_input,
            d_gamma,
            d_beta,
            d_residual,
            d_tmp,
            d_output,
            M,
            N,
            eps,
            block_size
        );
    }

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        launch_add_layernorm_separate(
            d_input,
            d_gamma,
            d_beta,
            d_residual,
            d_tmp,
            d_output,
            M,
            N,
            eps,
            block_size
        );
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    return total_ms / static_cast<float>(repeat);
}

float benchmark_add_layernorm_fusion(
    const float* d_input,
    const float* d_gamma,
    const float* d_beta,
    const float* d_residual,
    float* d_output,
    int M,
    int N,
    float eps,
    int block_size,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; ++i) {
        launch_add_layernorm_fusion(
            d_input,
            d_gamma,
            d_beta,
            d_residual,
            d_output,
            M,
            N,
            eps,
            block_size
        );
    }

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < repeat; ++i) {
        launch_add_layernorm_fusion(
            d_input,
            d_gamma,
            d_beta,
            d_residual,
            d_output,
            M,
            N,
            eps,
            block_size
        );
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    return total_ms / static_cast<float>(repeat);
}

// ============================================================
// LayerNorm benchmark
// ============================================================

void run_one_config(const BenchConfig& cfg) {
    int M = cfg.M;
    int N = cfg.N;
    int block_size = cfg.block_size;
    float eps = 1e-5f;

    size_t elems = static_cast<size_t>(M) * N;
    size_t input_bytes = elems * sizeof(float);
    size_t param_bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_input(elems);
    std::vector<float> h_gamma(N);
    std::vector<float> h_beta(N);
    std::vector<float> h_ref(elems);
    std::vector<float> h_out(elems);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : h_input) {
        x = dist(gen);
    }

    for (int i = 0; i < N; ++i) {
        h_gamma[i] = 1.0f + 0.01f * dist(gen);
        h_beta[i] = 0.01f * dist(gen);
    }

    layernorm_cpu_reference(h_input, h_gamma, h_beta, h_ref, M, N, eps);

    float* d_input = nullptr;
    float* d_gamma = nullptr;
    float* d_beta = nullptr;
    float* d_output = nullptr;

    CHECK_CUDA(cudaMalloc(&d_input, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_gamma, param_bytes));
    CHECK_CUDA(cudaMalloc(&d_beta, param_bytes));
    CHECK_CUDA(cudaMalloc(&d_output, input_bytes));

    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), input_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), param_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), param_bytes, cudaMemcpyHostToDevice));

    float naive_err = check_correctness(
        launch_layernorm_naive,
        h_ref,
        h_out,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    float warp_err = check_correctness(
        launch_layernorm_warp,
        h_ref,
        h_out,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    float vec4_err = check_correctness(
        launch_layernorm_vec4,
        h_ref,
        h_out,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    float auto_err = check_correctness(
        launch_layernorm_dispatch,
        h_ref,
        h_out,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    float naive_ms = benchmark_kernel(
        launch_layernorm_naive,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size,
        cfg.warmup,
        cfg.repeat
    );

    float warp_ms = benchmark_kernel(
        launch_layernorm_warp,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size,
        cfg.warmup,
        cfg.repeat
    );

    float vec4_ms = benchmark_kernel(
        launch_layernorm_vec4,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size,
        cfg.warmup,
        cfg.repeat
    );

    float auto_ms = benchmark_kernel(
        launch_layernorm_dispatch,
        d_input,
        d_gamma,
        d_beta,
        d_output,
        M,
        N,
        eps,
        block_size,
        cfg.warmup,
        cfg.repeat
    );

    // LayerNorm 近似流量：
    // 第一遍读 input: 4
    // 第二遍读 input/gamma/beta + 写 output: 4 + 4 + 4 + 4 = 16
    // total = 20 bytes / element
    double traffic_bytes = 20.0 * static_cast<double>(M) * N;

    double naive_gbs = traffic_bytes / (naive_ms / 1000.0) / 1e9;
    double warp_gbs = traffic_bytes / (warp_ms / 1000.0) / 1e9;
    double vec4_gbs = traffic_bytes / (vec4_ms / 1000.0) / 1e9;
    double auto_gbs = traffic_bytes / (auto_ms / 1000.0) / 1e9;

    std::cout << std::left
              << std::setw(8) << M
              << std::setw(8) << N
              << std::setw(8) << block_size

              << std::setw(12) << std::fixed << std::setprecision(4) << naive_ms
              << std::setw(12) << std::fixed << std::setprecision(4) << warp_ms
              << std::setw(12) << std::fixed << std::setprecision(4) << vec4_ms
              << std::setw(12) << std::fixed << std::setprecision(4) << auto_ms

              << std::setw(10) << std::fixed << std::setprecision(3) << naive_ms / warp_ms
              << std::setw(10) << std::fixed << std::setprecision(3) << naive_ms / vec4_ms
              << std::setw(10) << std::fixed << std::setprecision(3) << naive_ms / auto_ms

              << std::setw(12) << std::fixed << std::setprecision(2) << naive_gbs
              << std::setw(12) << std::fixed << std::setprecision(2) << warp_gbs
              << std::setw(12) << std::fixed << std::setprecision(2) << vec4_gbs
              << std::setw(12) << std::fixed << std::setprecision(2) << auto_gbs

              << std::setw(14) << std::scientific << std::setprecision(2) << naive_err
              << std::setw(14) << std::scientific << std::setprecision(2) << warp_err
              << std::setw(14) << std::scientific << std::setprecision(2) << vec4_err
              << std::setw(14) << std::scientific << std::setprecision(2) << auto_err
              << "\n";

    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_gamma));
    CHECK_CUDA(cudaFree(d_beta));
    CHECK_CUDA(cudaFree(d_output));
}

// ============================================================
// Add + LayerNorm benchmark
// ============================================================

void run_add_layernorm_config(const BenchConfig& cfg) {
    int M = cfg.M;
    int N = cfg.N;
    int block_size = cfg.block_size;
    float eps = 1e-5f;

    if (N % 4 != 0) {
        std::cout << "Skip Add+LayerNorm config M=" << M << ", N=" << N
                  << " because N % 4 != 0\n";
        return;
    }

    size_t elems = static_cast<size_t>(M) * N;
    size_t input_bytes = elems * sizeof(float);
    size_t param_bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_input(elems);
    std::vector<float> h_residual(elems);
    std::vector<float> h_gamma(N);
    std::vector<float> h_beta(N);
    std::vector<float> h_ref(elems);
    std::vector<float> h_out(elems);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : h_input) {
        x = dist(gen);
    }

    for (float& r : h_residual) {
        r = dist(gen);
    }

    for (int i = 0; i < N; ++i) {
        h_gamma[i] = 1.0f + 0.01f * dist(gen);
        h_beta[i] = 0.01f * dist(gen);
    }

    add_layernorm_cpu_reference(
        h_input,
        h_gamma,
        h_beta,
        h_residual,
        h_ref,
        M,
        N,
        eps
    );

    float* d_input = nullptr;
    float* d_residual = nullptr;
    float* d_gamma = nullptr;
    float* d_beta = nullptr;
    float* d_tmp = nullptr;
    float* d_output = nullptr;

    CHECK_CUDA(cudaMalloc(&d_input, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_residual, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_gamma, param_bytes));
    CHECK_CUDA(cudaMalloc(&d_beta, param_bytes));
    CHECK_CUDA(cudaMalloc(&d_tmp, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_output, input_bytes));

    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), input_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_residual, h_residual.data(), input_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), param_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), param_bytes, cudaMemcpyHostToDevice));

    float separate_err = check_add_layernorm_separate_correctness(
        h_ref,
        h_out,
        d_input,
        d_gamma,
        d_beta,
        d_residual,
        d_tmp,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    float fused_err = check_add_layernorm_fusion_correctness(
        h_ref,
        h_out,
        d_input,
        d_gamma,
        d_beta,
        d_residual,
        d_output,
        M,
        N,
        eps,
        block_size
    );

    float separate_ms = benchmark_add_layernorm_separate(
        d_input,
        d_gamma,
        d_beta,
        d_residual,
        d_tmp,
        d_output,
        M,
        N,
        eps,
        block_size,
        cfg.warmup,
        cfg.repeat
    );

    float fused_ms = benchmark_add_layernorm_fusion(
        d_input,
        d_gamma,
        d_beta,
        d_residual,
        d_output,
        M,
        N,
        eps,
        block_size,
        cfg.warmup,
        cfg.repeat
    );

    // separate:
    // add: read input/residual + write tmp = 8 + 4 = 12 bytes/elem
    // layernorm(tmp): read tmp twice + read gamma/beta + write output = 8 + 8 + 4 = 20 bytes/elem
    // total = 32 bytes/elem
    //
    // fused:
    // pass1: read input/residual = 8 bytes/elem
    // pass2: read input/residual/gamma/beta + write output = 8 + 8 + 4 = 20 bytes/elem
    // total = 28 bytes/elem
    double separate_bytes = 32.0 * static_cast<double>(M) * N;
    double fused_bytes = 28.0 * static_cast<double>(M) * N;

    double separate_gbs = separate_bytes / (separate_ms / 1000.0) / 1e9;
    double fused_gbs = fused_bytes / (fused_ms / 1000.0) / 1e9;

    std::cout << std::left
              << std::setw(8) << M
              << std::setw(8) << N
              << std::setw(8) << block_size

              << std::setw(14) << std::fixed << std::setprecision(4) << separate_ms
              << std::setw(14) << std::fixed << std::setprecision(4) << fused_ms
              << std::setw(12) << std::fixed << std::setprecision(3) << separate_ms / fused_ms

              << std::setw(16) << std::fixed << std::setprecision(2) << separate_gbs
              << std::setw(16) << std::fixed << std::setprecision(2) << fused_gbs

              << std::setw(16) << std::scientific << std::setprecision(2) << separate_err
              << std::setw(16) << std::scientific << std::setprecision(2) << fused_err
              << "\n";

    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_residual));
    CHECK_CUDA(cudaFree(d_gamma));
    CHECK_CUDA(cudaFree(d_beta));
    CHECK_CUDA(cudaFree(d_tmp));
    CHECK_CUDA(cudaFree(d_output));
}

// ============================================================
// main
// ============================================================

int main() {
    int device = 0;
    CHECK_CUDA(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    std::cout << "Device: " << prop.name << "\n";
    std::cout << "SM count: " << prop.multiProcessorCount << "\n\n";

    std::cout << "=== LayerNorm ===\n";

    std::cout << std::left
              << std::setw(8) << "M"
              << std::setw(8) << "N"
              << std::setw(8) << "block"

              << std::setw(12) << "naive_ms"
              << std::setw(12) << "warp_ms"
              << std::setw(12) << "vec4_ms"
              << std::setw(12) << "auto_ms"

              << std::setw(10) << "warp_spd"
              << std::setw(10) << "vec4_spd"
              << std::setw(10) << "auto_spd"

              << std::setw(12) << "naive_GB/s"
              << std::setw(12) << "warp_GB/s"
              << std::setw(12) << "vec4_GB/s"
              << std::setw(12) << "auto_GB/s"

              << std::setw(14) << "naive_err"
              << std::setw(14) << "warp_err"
              << std::setw(14) << "vec4_err"
              << std::setw(14) << "auto_err"
              << "\n";

    std::vector<BenchConfig> configs = {
        {128,   64,    128, 20, 100},
        {128,   128,   128, 20, 100},
        {128,   256,   128, 20, 100},
        {128,   512,   256, 20, 100},
        {128,   1024,  256, 20, 100},
        {512,   1024,  256, 20, 100},
        {1024,  1024,  256, 20, 100},
        {1024,  2048,  256, 20, 100},
        {1024,  4096,  256, 20, 100},
        {1024,  8192,  256, 20, 100},
        {256,   32000, 256, 10, 50},
        {256,   50000, 256, 10, 50}
    };

    for (const auto& cfg : configs) {
        run_one_config(cfg);
    }

    std::cout << "\n=== Add + LayerNorm: separate vs fused ===\n";

    std::cout << std::left
              << std::setw(8) << "M"
              << std::setw(8) << "N"
              << std::setw(8) << "block"
              << std::setw(14) << "separate_ms"
              << std::setw(14) << "fused_ms"
              << std::setw(12) << "speedup"
              << std::setw(16) << "separate_GB/s"
              << std::setw(16) << "fused_GB/s"
              << std::setw(16) << "separate_err"
              << std::setw(16) << "fused_err"
              << "\n";

    std::vector<BenchConfig> add_configs = {
        {128,   512,   256, 20, 100},
        {128,   1024,  256, 20, 100},
        {512,   1024,  256, 20, 100},
        {1024,  1024,  256, 20, 100},
        {1024,  2048,  256, 20, 100},
        {1024,  4096,  256, 20, 100},
        {1024,  8192,  256, 20, 100},
        {256,   32000, 256, 10, 50},
        {256,   50000, 256, 10, 50}
    };

    for (const auto& cfg : add_configs) {
        run_add_layernorm_config(cfg);
    }

    return 0;
}