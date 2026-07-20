#include "ops/ops.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <vector>

#ifdef BYTEFLOW_USE_OPENBLAS
#include <cblas.h>
#endif

#ifdef BYTEFLOW_USE_CUDA
namespace byteflow {
namespace ops {
namespace cuda {
void rms_norm(const Tensor& x, const Tensor& w, Tensor& out, float eps);
void softmax(const Tensor& x, Tensor& out);
void rope(const Tensor& x, Tensor& out, int pos, float theta);
void matmul(const Tensor& A, const Tensor& B, Tensor& C);
void add(Tensor& A, const Tensor& B);
void mul(Tensor& A, const Tensor& B);
void swiglu(Tensor& out, const Tensor& x, const Tensor& y);
void attention(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, Tensor& out, int pos);
} // namespace cuda
} // namespace ops
} // namespace byteflow
#endif

namespace byteflow {
namespace ops {

void rms_norm(const Tensor& x, const Tensor& w, Tensor& out, float eps) {
    if (x.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::rms_norm(x, w, out, eps);
        return;
#else
        throw std::runtime_error("rms_norm: CUDA support not compiled");
#endif
    }

    if (x.device() != DeviceType::CPU || w.device() != DeviceType::CPU || out.device() != DeviceType::CPU) {
        throw std::runtime_error("rms_norm: mismatch device types");
    }
    if (x.dtype() != DataType::FP32 || w.dtype() != DataType::FP32 || out.dtype() != DataType::FP32) {
        throw std::runtime_error("rms_norm: currently only supports FP32");
    }

    const float* x_data = x.data<float>();
    const float* w_data = w.data<float>();
    float* out_data = out.data<float>();

    size_t size = x.numel();
    size_t hidden_dim = w.numel();
    size_t num_rows = size / hidden_dim;

    for (size_t r = 0; r < num_rows; ++r) {
        const float* row_in = x_data + r * hidden_dim;
        float* row_out = out_data + r * hidden_dim;

        float sum_sq = 0.0f;
        for (size_t c = 0; c < hidden_dim; ++c) {
            sum_sq += row_in[c] * row_in[c];
        }

        float rms = std::sqrt(sum_sq / hidden_dim + eps);
        float scale = 1.0f / rms;

        for (size_t c = 0; c < hidden_dim; ++c) {
            row_out[c] = row_in[c] * scale * w_data[c];
        }
    }
}

void softmax(const Tensor& x, Tensor& out) {
    if (x.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::softmax(x, out);
        return;
#else
        throw std::runtime_error("softmax: CUDA support not compiled");
#endif
    }

    if (x.device() != DeviceType::CPU || out.device() != DeviceType::CPU) {
        throw std::runtime_error("softmax: CPU operator requires CPU tensors");
    }
    if (x.dtype() != DataType::FP32 || out.dtype() != DataType::FP32) {
        throw std::runtime_error("softmax: currently only supports FP32");
    }

    const float* x_data = x.data<float>();
    float* out_data = out.data<float>();

    size_t numel = x.numel();
    const auto& shape = x.shape();
    size_t last_dim = shape.back();
    size_t outer_size = numel / last_dim;

    for (size_t i = 0; i < outer_size; ++i) {
        const float* row_in = x_data + i * last_dim;
        float* row_out = out_data + i * last_dim;

        float max_val = row_in[0];
        for (size_t j = 1; j < last_dim; ++j) {
            max_val = std::max(max_val, row_in[j]);
        }

        float sum = 0.0f;
        for (size_t j = 0; j < last_dim; ++j) {
            row_out[j] = std::exp(row_in[j] - max_val);
            sum += row_out[j];
        }

        float inv_sum = 1.0f / sum;
        for (size_t j = 0; j < last_dim; ++j) {
            row_out[j] *= inv_sum;
        }
    }
}

void rope(const Tensor& x, Tensor& out, int pos, float theta) {
    if (x.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::rope(x, out, pos, theta);
        return;
#else
        throw std::runtime_error("rope: CUDA support not compiled");
#endif
    }

    if (x.device() != DeviceType::CPU || out.device() != DeviceType::CPU) {
        throw std::runtime_error("rope: CPU operator requires CPU tensors");
    }
    if (x.dtype() != DataType::FP32 || out.dtype() != DataType::FP32) {
        throw std::runtime_error("rope: currently only supports FP32");
    }

    const float* x_data = x.data<float>();
    float* out_data = out.data<float>();

    const auto& shape = x.shape();
    size_t head_dim = shape.back();
    size_t numel = x.numel();
    size_t num_elements = numel / head_dim;

    if (head_dim % 2 != 0) {
        throw std::runtime_error("rope: head dimension must be even");
    }

    for (size_t elem = 0; elem < num_elements; ++elem) {
        const float* head_in = x_data + elem * head_dim;
        float* head_out = out_data + elem * head_dim;

        for (size_t i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / std::pow(theta, static_cast<float>(i) / static_cast<float>(head_dim));
            float val = static_cast<float>(pos) * freq;
            float cos_val = std::cos(val);
            float sin_val = std::sin(val);

            float v0 = head_in[i];
            float v1 = head_in[i + 1];

            head_out[i]     = v0 * cos_val - v1 * sin_val;
            head_out[i + 1] = v0 * sin_val + v1 * cos_val;
        }
    }
}

void matmul(const Tensor& A, const Tensor& B, Tensor& C) {
    if (A.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::matmul(A, B, C);
        return;
#else
        throw std::runtime_error("matmul: CUDA support not compiled");
#endif
    }

    if (A.device() != DeviceType::CPU || B.device() != DeviceType::CPU || C.device() != DeviceType::CPU) {
        throw std::runtime_error("matmul: CPU operator requires all CPU tensors");
    }
    if (A.dtype() != DataType::FP32 || B.dtype() != DataType::FP32 || C.dtype() != DataType::FP32) {
        throw std::runtime_error("matmul: currently only supports FP32");
    }

    const auto& shape_A = A.shape();
    const auto& shape_B = B.shape();
    const auto& shape_C = C.shape();

    if (shape_A.size() != 2 || shape_B.size() != 2 || shape_C.size() != 2) {
        throw std::runtime_error("matmul: tensors must be 2D matrices");
    }

    size_t M = shape_A[0];
    size_t K = shape_A[1];
    size_t N = shape_B[1];

    if (shape_B[0] != K || shape_C[0] != M || shape_C[1] != N) {
        throw std::runtime_error("matmul: matrix dimension mismatch");
    }

    const float* a_data = A.data<float>();
    const float* b_data = B.data<float>();
    float* c_data = C.data<float>();

#ifdef BYTEFLOW_USE_OPENBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                1.0f, a_data, static_cast<int>(K),
                b_data, static_cast<int>(N),
                0.0f, c_data, static_cast<int>(N));
#else
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (size_t l = 0; l < K; ++l) {
                sum += a_data[i * K + l] * b_data[l * N + j];
            }
            c_data[i * N + j] = sum;
        }
    }
#endif
}

void add(Tensor& A, const Tensor& B) {
    if (A.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::add(A, B);
        return;
#else
        throw std::runtime_error("add: CUDA support not compiled");
#endif
    }

    if (A.device() != DeviceType::CPU || B.device() != DeviceType::CPU) {
        throw std::runtime_error("add: CPU operator requires CPU tensors");
    }

    float* a = A.data<float>();
    const float* b = B.data<float>();
    size_t size = A.numel();

    for (size_t i = 0; i < size; ++i) {
        a[i] += b[i];
    }
}

void mul(Tensor& A, const Tensor& B) {
    if (A.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::mul(A, B);
        return;
#else
        throw std::runtime_error("mul: CUDA support not compiled");
#endif
    }

    if (A.device() != DeviceType::CPU || B.device() != DeviceType::CPU) {
        throw std::runtime_error("mul: CPU operator requires CPU tensors");
    }

    float* a = A.data<float>();
    const float* b = B.data<float>();
    size_t size = A.numel();

    for (size_t i = 0; i < size; ++i) {
        a[i] *= b[i];
    }
}

void swiglu(Tensor& out, const Tensor& x, const Tensor& y) {
    if (out.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::swiglu(out, x, y);
        return;
#else
        throw std::runtime_error("swiglu: CUDA support not compiled");
#endif
    }

    if (out.device() != DeviceType::CPU || x.device() != DeviceType::CPU || y.device() != DeviceType::CPU) {
        throw std::runtime_error("swiglu: CPU operator requires CPU tensors");
    }

    float* o = out.data<float>();
    const float* xv = x.data<float>();
    const float* yv = y.data<float>();
    size_t size = out.numel();

    for (size_t i = 0; i < size; ++i) {
        float silu = xv[i] / (1.0f + std::exp(-xv[i]));
        o[i] = silu * yv[i];
    }
}

void attention(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, Tensor& out, int pos) {
    if (q.device() == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cuda::attention(q, k_cache, v_cache, out, pos);
        return;
#else
        throw std::runtime_error("attention: CUDA support not compiled");
#endif
    }

    const float* q_ptr = q.data<float>();
    const float* k_cache_ptr = k_cache.data<float>();
    const float* v_cache_ptr = v_cache.data<float>();
    float* out_ptr = out.data<float>();

    size_t hidden_dim = q.numel();
    size_t head_dim = 32; // Standard default head dimension
    size_t n_heads = hidden_dim / head_dim;

    std::vector<float> scores(pos + 1);

    for (size_t h = 0; h < n_heads; ++h) {
        const float* q_h = q_ptr + h * head_dim;

        float max_score = -1e20f;
        for (int t = 0; t <= pos; ++t) {
            const float* k_t = k_cache_ptr + t * hidden_dim + h * head_dim;
            float score = 0.0f;
            for (size_t i = 0; i < head_dim; ++i) {
                score += q_h[i] * k_t[i];
            }
            score /= std::sqrt(static_cast<float>(head_dim));
            scores[t] = score;
            max_score = std::max(max_score, score);
        }

        float sum_exp = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = std::exp(scores[t] - max_score);
            sum_exp += scores[t];
        }
        float inv_sum = 1.0f / sum_exp;
        for (int t = 0; t <= pos; ++t) {
            scores[t] *= inv_sum;
        }

        float* out_h = out_ptr + h * head_dim;
        std::memset(out_h, 0, head_dim * sizeof(float));
        for (int t = 0; t <= pos; ++t) {
            const float* v_t = v_cache_ptr + t * hidden_dim + h * head_dim;
            float s = scores[t];
            for (size_t i = 0; i < head_dim; ++i) {
                out_h[i] += s * v_t[i];
            }
        }
    }
}

} // namespace ops
} // namespace byteflow
