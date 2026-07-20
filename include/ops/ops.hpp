#pragma once

#include "core/tensor.hpp"

namespace byteflow {
namespace ops {

// RMSNorm: out = (x / RMS(x)) * w
void rms_norm(const Tensor& x, const Tensor& w, Tensor& out, float eps = 1e-6f);

// Softmax along the last dimension
void softmax(const Tensor& x, Tensor& out);

// Rotary Position Embedding (RoPE)
void rope(const Tensor& x, Tensor& out, int pos, float theta = 10000.0f);

// Matrix Multiplication: C = A * B
void matmul(const Tensor& A, const Tensor& B, Tensor& C);

// Element-wise addition: A = A + B
void add(Tensor& A, const Tensor& B);

// Element-wise multiplication: A = A * B
void mul(Tensor& A, const Tensor& B);

// SwiGLU activation: out = (x * silu(x)) * y
void swiglu(Tensor& out, const Tensor& x, const Tensor& y);

// Single token causal attention forward pass using KV Cache
// q: [1, hidden_dim]
// k_cache: [max_seq_len, hidden_dim]
// v_cache: [max_seq_len, hidden_dim]
// out: pre-allocated output [1, hidden_dim]
// pos: current token index/position in the sequence
void attention(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, Tensor& out, int pos);

} // namespace ops
} // namespace byteflow
