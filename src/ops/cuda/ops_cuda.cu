#include "ops/ops.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdexcept>
#include <string>
#include <cmath>

namespace byteflow {
namespace ops {
namespace cuda {

// Helper to check CUDA errors
#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            throw std::runtime_error(std::string("CUDA Error: ") + cudaGetErrorString(err) + " at line " + std::to_string(__LINE__)); \
        } \
    } while (0)

// Helper to check cuBLAS errors
#define CHECK_CUBLAS(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            throw std::runtime_error(std::string("cuBLAS Error at line ") + std::to_string(__LINE__)); \
        } \
    } while (0)


// 1. RMSNorm CUDA Kernel
__global__ void rms_norm_kernel(const float* x, const float* w, float* out, size_t hidden_dim, float eps) {
    size_t row_idx = blockIdx.x;
    const float* row_in = x + row_idx * hidden_dim;
    float* row_out = out + row_idx * hidden_dim;

    extern __shared__ float sdata[];
    size_t tid = threadIdx.x;

    float local_sum = 0.0f;
    for (size_t c = tid; c < hidden_dim; c += blockDim.x) {
        local_sum += row_in[c] * row_in[c];
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    float rms = rsqrtf(sdata[0] / hidden_dim + eps);

    for (size_t c = tid; c < hidden_dim; c += blockDim.x) {
        row_out[c] = row_in[c] * rms * w[c];
    }
}

void rms_norm(const Tensor& x, const Tensor& w, Tensor& out, float eps) {
    size_t size = x.numel();
    size_t hidden_dim = w.numel();
    size_t num_rows = size / hidden_dim;

    int threads = 256;
    int blocks = num_rows;
    size_t shared_mem_size = threads * sizeof(float);

    rms_norm_kernel<<<blocks, threads, shared_mem_size>>>(
        x.data<float>(), w.data<float>(), out.data<float>(), hidden_dim, eps
    );
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 2. Softmax CUDA Kernel
__global__ void softmax_kernel(const float* x, float* out, size_t last_dim) {
    size_t row_idx = blockIdx.x;
    const float* row_in = x + row_idx * last_dim;
    float* row_out = out + row_idx * last_dim;

    extern __shared__ float sdata[];
    size_t tid = threadIdx.x;

    float local_max = -1e20f;
    for (size_t c = tid; c < last_dim; c += blockDim.x) {
        local_max = fmaxf(local_max, row_in[c]);
    }
    sdata[tid] = local_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (size_t c = tid; c < last_dim; c += blockDim.x) {
        float val = __expf(row_in[c] - max_val);
        row_out[c] = val;
        local_sum += val;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float sum_val = sdata[0];

    float scale = 1.0f / sum_val;
    for (size_t c = tid; c < last_dim; c += blockDim.x) {
        row_out[c] *= scale;
    }
}

void softmax(const Tensor& x, Tensor& out) {
    size_t numel = x.numel();
    size_t last_dim = x.shape().back();
    size_t outer_size = numel / last_dim;

    int threads = 256;
    int blocks = outer_size;
    size_t shared_mem_size = threads * sizeof(float);

    softmax_kernel<<<blocks, threads, shared_mem_size>>>(
        x.data<float>(), out.data<float>(), last_dim
    );
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 3. RoPE CUDA Kernel
__global__ void rope_kernel(const float* x, float* out, size_t head_dim, size_t num_elements, int pos, float theta) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements * (head_dim / 2)) return;

    size_t elem_idx = idx / (head_dim / 2);
    size_t i = (idx % (head_dim / 2)) * 2;

    const float* head_in = x + elem_idx * head_dim;
    float* head_out = out + elem_idx * head_dim;

    float freq = 1.0f / powf(theta, (float)i / (float)head_dim);
    float val = (float)pos * freq;
    float cos_val = cosf(val);
    float sin_val = sinf(val);

    float v0 = head_in[i];
    float v1 = head_in[i + 1];

    head_out[i]     = v0 * cos_val - v1 * sin_val;
    head_out[i + 1] = v0 * sin_val + v1 * cos_val;
}

void rope(const Tensor& x, Tensor& out, int pos, float theta) {
    size_t head_dim = x.shape().back();
    size_t numel = x.numel();
    size_t num_elements = numel / head_dim;

    size_t total_threads = num_elements * (head_dim / 2);
    int threads_per_block = 256;
    int blocks = (total_threads + threads_per_block - 1) / threads_per_block;

    rope_kernel<<<blocks, threads_per_block>>>(
        x.data<float>(), out.data<float>(), head_dim, num_elements, pos, theta
    );
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 4. MatMul cuBLAS implementation
void matmul(const Tensor& A, const Tensor& B, Tensor& C) {
    size_t M = A.shape()[0];
    size_t K = A.shape()[1];
    size_t N = B.shape()[1];

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    float alpha = 1.0f;
    float beta = 0.0f;

    CHECK_CUBLAS(cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
        &alpha,
        B.data<float>(), static_cast<int>(N),
        A.data<float>(), static_cast<int>(K),
        &beta,
        C.data<float>(), static_cast<int>(N)
    ));

    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 5. Element-wise Add CUDA Kernel
__global__ void add_kernel(float* a, const float* b, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        a[idx] += b[idx];
    }
}

void add(Tensor& A, const Tensor& B) {
    size_t size = A.numel();
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    add_kernel<<<blocks, threads>>>(A.data<float>(), B.data<float>(), size);
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 6. Element-wise Mul CUDA Kernel
__global__ void mul_kernel(float* a, const float* b, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        a[idx] *= b[idx];
    }
}

void mul(Tensor& A, const Tensor& B) {
    size_t size = A.numel();
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    mul_kernel<<<blocks, threads>>>(A.data<float>(), B.data<float>(), size);
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 7. SwiGLU Activation CUDA Kernel
__global__ void swiglu_kernel(float* out, const float* x, const float* y, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float xv = x[idx];
        float silu = xv / (1.0f + __expf(-xv));
        out[idx] = silu * y[idx];
    }
}

void swiglu(Tensor& out, const Tensor& x, const Tensor& y) {
    size_t size = out.numel();
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    swiglu_kernel<<<blocks, threads>>>(out.data<float>(), x.data<float>(), y.data<float>(), size);
    CHECK_CUDA(cudaDeviceSynchronize());
}


// 8. Causal Decoder Attention CUDA Kernel
__global__ void attention_kernel(const float* q, const float* k_cache, const float* v_cache, float* out, int pos, size_t hidden_dim, size_t head_dim) {
    size_t h = blockIdx.x;
    const float* q_h = q + h * head_dim;
    float* out_h = out + h * head_dim;

    extern __shared__ float sdata[];
    float* scores = sdata;
    size_t tid = threadIdx.x;

    for (int t = tid; t <= pos; t += blockDim.x) {
        const float* k_t = k_cache + t * hidden_dim + h * head_dim;
        float score = 0.0f;
        for (size_t i = 0; i < head_dim; ++i) {
            score += q_h[i] * k_t[i];
        }
        score /= sqrtf(static_cast<float>(head_dim));
        scores[t] = score;
    }
    __syncthreads();

    if (tid == 0) {
        float m = scores[0];
        for (int t = 1; t <= pos; ++t) {
            m = fmaxf(m, scores[t]);
        }
        sdata[pos + 1] = m;
    }
    __syncthreads();
    float max_val = sdata[pos + 1];

    for (int t = tid; t <= pos; t += blockDim.x) {
        scores[t] = __expf(scores[t] - max_val);
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            sum += scores[t];
        }
        sdata[pos + 2] = 1.0f / sum;
    }
    __syncthreads();
    float inv_sum = sdata[pos + 2];

    for (int t = tid; t <= pos; t += blockDim.x) {
        scores[t] *= inv_sum;
    }
    __syncthreads();

    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            const float* v_t = v_cache + t * hidden_dim + h * head_dim;
            sum += scores[t] * v_t[i];
        }
        out_h[i] = sum;
    }
}

void attention(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, Tensor& out, int pos) {
    size_t hidden_dim = q.numel();
    size_t head_dim = 32;
    size_t n_heads = hidden_dim / head_dim;

    int threads = 128;
    int blocks = n_heads;
    size_t shared_mem_size = (pos + 3) * sizeof(float);

    attention_kernel<<<blocks, threads, shared_mem_size>>>(
        q.data<float>(), k_cache.data<float>(), v_cache.data<float>(), out.data<float>(), pos, hidden_dim, head_dim
    );
    CHECK_CUDA(cudaDeviceSynchronize());
}

} // namespace cuda
} // namespace ops
} // namespace byteflow
