#include "models/llama.hpp"
#include "ops/ops.hpp"
#include <stdexcept>
#include <cstring>
#include <cmath>

#ifdef BYTEFLOW_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace byteflow {

// Helper to copy a row of a source matrix into a target vector/matrix row
static void copy_tensor_row(const Tensor& src, Tensor& dst, size_t row_idx) {
    size_t cols = src.shape()[1];
    size_t bytes = cols * sizeof(float);
    const float* src_ptr = src.data<float>() + row_idx * cols;
    float* dst_ptr = dst.data<float>();

    if (src.device() == DeviceType::CPU) {
        std::memcpy(dst_ptr, src_ptr, bytes);
    } else {
#ifdef BYTEFLOW_USE_CUDA
        cudaMemcpy(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice);
#else
        throw std::runtime_error("copy_tensor_row: CUDA support not compiled");
#endif
    }
}

// Helper to copy a vector into the KV Cache matrix at a specific token position
static void copy_row_to_cache(Tensor& cache, const Tensor& row, int pos) {
    size_t cols = row.numel();
    size_t bytes = cols * sizeof(float);
    float* dst_ptr = cache.data<float>() + pos * cols;
    const float* src_ptr = row.data<float>();

    if (cache.device() == DeviceType::CPU) {
        std::memcpy(dst_ptr, src_ptr, bytes);
    } else {
#ifdef BYTEFLOW_USE_CUDA
        cudaMemcpy(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice);
#else
        throw std::runtime_error("copy_row_to_cache: CUDA support not compiled");
#endif
    }
}

// Helper to copy contents between matching shape tensors
static void copy_tensor_contents(const Tensor& src, Tensor& dst) {
    size_t bytes = src.size_in_bytes();
    const float* src_ptr = src.data<float>();
    float* dst_ptr = dst.data<float>();

    if (src.device() == DeviceType::CPU) {
        std::memcpy(dst_ptr, src_ptr, bytes);
    } else {
#ifdef BYTEFLOW_USE_CUDA
        cudaMemcpy(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice);
#else
        throw std::runtime_error("copy_tensor_contents: CUDA support not compiled");
#endif
    }
}


LlamaModel::LlamaModel(const LlamaConfig& config, DeviceType device)
    : config_(config), device_(device) {
    
    // 1. Allocate model weights
    token_embeddings = std::make_shared<Tensor>(
        std::vector<size_t>{config_.vocab_size, config_.hidden_dim}, DataType::FP32, device_
    );
    output_norm = std::make_shared<Tensor>(
        std::vector<size_t>{config_.hidden_dim}, DataType::FP32, device_
    );
    output_weight = std::make_shared<Tensor>(
        std::vector<size_t>{config_.hidden_dim, config_.vocab_size}, DataType::FP32, device_
    );

    layers.resize(config_.n_layers);
    for (size_t i = 0; i < config_.n_layers; ++i) {
        layers[i].wq = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim, config_.hidden_dim}, DataType::FP32, device_
        );
        layers[i].wk = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim, config_.hidden_dim}, DataType::FP32, device_
        );
        layers[i].wv = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim, config_.hidden_dim}, DataType::FP32, device_
        );
        layers[i].wo = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim, config_.hidden_dim}, DataType::FP32, device_
        );

        layers[i].w1 = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim, config_.intermediate_dim}, DataType::FP32, device_
        );
        layers[i].w2 = std::make_shared<Tensor>(
            std::vector<size_t>{config_.intermediate_dim, config_.hidden_dim}, DataType::FP32, device_
        );
        layers[i].w3 = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim, config_.intermediate_dim}, DataType::FP32, device_
        );

        layers[i].attn_norm = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim}, DataType::FP32, device_
        );
        layers[i].ffn_norm = std::make_shared<Tensor>(
            std::vector<size_t>{config_.hidden_dim}, DataType::FP32, device_
        );
    }

    // 2. Allocate KV Caches
    init_kv_cache();

    // 3. Allocate intermediate activation buffers
    init_activations();
}

void LlamaModel::init_kv_cache() {
    key_cache_.resize(config_.n_layers);
    value_cache_.resize(config_.n_layers);

    for (size_t i = 0; i < config_.n_layers; ++i) {
        key_cache_[i] = std::make_shared<Tensor>(
            std::vector<size_t>{config_.max_seq_len, config_.hidden_dim}, DataType::FP32, device_
        );
        value_cache_[i] = std::make_shared<Tensor>(
            std::vector<size_t>{config_.max_seq_len, config_.hidden_dim}, DataType::FP32, device_
        );
    }
}

void LlamaModel::init_activations() {
    x_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    residual_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    attn_norm_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    q_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    k_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    v_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    attn_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    attn_proj_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    ffn_norm_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    w1_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.intermediate_dim}, DataType::FP32, device_);
    w3_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.intermediate_dim}, DataType::FP32, device_);
    ffn_gate_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.intermediate_dim}, DataType::FP32, device_);
    ffn_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    final_norm_out_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.hidden_dim}, DataType::FP32, device_);
    logits_ = std::make_shared<Tensor>(std::vector<size_t>{1, config_.vocab_size}, DataType::FP32, device_);
}

void LlamaModel::init_dummy_weights() {
    // Fill weights with constant/predictable dummy floats for verification
    std::vector<float> embed_data(token_embeddings->numel(), 0.01f);
    std::vector<float> norm_data(output_norm->numel(), 1.0f);
    std::vector<float> out_weight_data(output_weight->numel(), 0.005f);

    if (device_ == DeviceType::CPU) {
        std::memcpy(token_embeddings->data<float>(), embed_data.data(), token_embeddings->size_in_bytes());
        std::memcpy(output_norm->data<float>(), norm_data.data(), output_norm->size_in_bytes());
        std::memcpy(output_weight->data<float>(), out_weight_data.data(), output_weight->size_in_bytes());
    } else {
#ifdef BYTEFLOW_USE_CUDA
        cudaMemcpy(token_embeddings->data<float>(), embed_data.data(), token_embeddings->size_in_bytes(), cudaMemcpyHostToDevice);
        cudaMemcpy(output_norm->data<float>(), norm_data.data(), output_norm->size_in_bytes(), cudaMemcpyHostToDevice);
        cudaMemcpy(output_weight->data<float>(), out_weight_data.data(), output_weight->size_in_bytes(), cudaMemcpyHostToDevice);
#endif
    }

    // Fill projections with identity-like weights (all 0.01f for testing FFN and attention)
    std::vector<float> proj_data(config_.hidden_dim * config_.hidden_dim, 0.002f);
    std::vector<float> ffn_proj_data(config_.hidden_dim * config_.intermediate_dim, 0.002f);

    for (size_t i = 0; i < config_.n_layers; ++i) {
        if (device_ == DeviceType::CPU) {
            std::memcpy(layers[i].wq->data<float>(), proj_data.data(), layers[i].wq->size_in_bytes());
            std::memcpy(layers[i].wk->data<float>(), proj_data.data(), layers[i].wk->size_in_bytes());
            std::memcpy(layers[i].wv->data<float>(), proj_data.data(), layers[i].wv->size_in_bytes());
            std::memcpy(layers[i].wo->data<float>(), proj_data.data(), layers[i].wo->size_in_bytes());

            std::memcpy(layers[i].w1->data<float>(), ffn_proj_data.data(), layers[i].w1->size_in_bytes());
            std::memcpy(layers[i].w2->data<float>(), ffn_proj_data.data(), layers[i].w2->size_in_bytes());
            std::memcpy(layers[i].w3->data<float>(), ffn_proj_data.data(), layers[i].w3->size_in_bytes());

            std::memcpy(layers[i].attn_norm->data<float>(), norm_data.data(), layers[i].attn_norm->size_in_bytes());
            std::memcpy(layers[i].ffn_norm->data<float>(), norm_data.data(), layers[i].ffn_norm->size_in_bytes());
        } else {
#ifdef BYTEFLOW_USE_CUDA
            cudaMemcpy(layers[i].wq->data<float>(), proj_data.data(), layers[i].wq->size_in_bytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(layers[i].wk->data<float>(), proj_data.data(), layers[i].wk->size_in_bytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(layers[i].wv->data<float>(), proj_data.data(), layers[i].wv->size_in_bytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(layers[i].wo->data<float>(), proj_data.data(), layers[i].wo->size_in_bytes(), cudaMemcpyHostToDevice);

            cudaMemcpy(layers[i].w1->data<float>(), ffn_proj_data.data(), layers[i].w1->size_in_bytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(layers[i].w2->data<float>(), ffn_proj_data.data(), layers[i].w2->size_in_bytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(layers[i].w3->data<float>(), ffn_proj_data.data(), layers[i].w3->size_in_bytes(), cudaMemcpyHostToDevice);

            cudaMemcpy(layers[i].attn_norm->data<float>(), norm_data.data(), layers[i].attn_norm->size_in_bytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(layers[i].ffn_norm->data<float>(), norm_data.data(), layers[i].ffn_norm->size_in_bytes(), cudaMemcpyHostToDevice);
#endif
        }
    }
}

void LlamaModel::load_weights(const std::string& path) {
    // Unused, calling init_dummy_weights() in tests
}

std::shared_ptr<Tensor> LlamaModel::forward(int token_id, int pos) {
    // 1. Embedding lookup
    copy_tensor_row(*token_embeddings, *x_, token_id);

    // 2. Transformer layers sequencing
    for (size_t l = 0; l < config_.n_layers; ++l) {
        // Save residual connection
        copy_tensor_contents(*x_, *residual_);

        // Attention Norm
        ops::rms_norm(*x_, *layers[l].attn_norm, *attn_norm_out_, config_.rms_norm_eps);

        // Q, K, V Projections
        ops::matmul(*attn_norm_out_, *layers[l].wq, *q_);
        ops::matmul(*attn_norm_out_, *layers[l].wk, *k_);
        ops::matmul(*attn_norm_out_, *layers[l].wv, *v_);

        // RoPE on Q and K
        ops::rope(*q_, *q_, pos, config_.rope_theta);
        ops::rope(*k_, *k_, pos, config_.rope_theta);

        // Store K and V in cache
        copy_row_to_cache(*key_cache_[l], *k_, pos);
        copy_row_to_cache(*value_cache_[l], *v_, pos);

        // Attention sequence forward
        ops::attention(*q_, *key_cache_[l], *value_cache_[l], *attn_out_, pos);

        // Attention output linear projection
        ops::matmul(*attn_out_, *layers[l].wo, *attn_proj_);

        // Residual sum
        ops::add(*x_, *attn_proj_);

        // Save residual for FFN
        copy_tensor_contents(*x_, *residual_);

        // FFN norm
        ops::rms_norm(*x_, *layers[l].ffn_norm, *ffn_norm_out_, config_.rms_norm_eps);

        // FFN linear branches (Gate w1 & Up w3)
        ops::matmul(*ffn_norm_out_, *layers[l].w1, *w1_out_);
        ops::matmul(*ffn_norm_out_, *layers[l].w3, *w3_out_);

        // SwiGLU activation: gate = w1 * SiLU(w1) * w3
        ops::swiglu(*ffn_gate_, *w1_out_, *w3_out_);

        // Down projection
        ops::matmul(*ffn_gate_, *layers[l].w2, *ffn_out_);

        // Residual sum
        ops::add(*x_, *ffn_out_);
    }

    // 3. Final classifier logits
    ops::rms_norm(*x_, *output_norm, *final_norm_out_, config_.rms_norm_eps);
    ops::matmul(*final_norm_out_, *output_weight, *logits_);

    // Return a copy of logits transferred back to CPU
    auto cpu_logits = std::make_shared<Tensor>(std::vector<size_t>{config_.vocab_size}, DataType::FP32, DeviceType::CPU);
    
    size_t bytes = config_.vocab_size * sizeof(float);
    if (device_ == DeviceType::CPU) {
        std::memcpy(cpu_logits->data<float>(), logits_->data<float>(), bytes);
    } else {
#ifdef BYTEFLOW_USE_CUDA
        cudaMemcpy(cpu_logits->data<float>(), logits_->data<float>(), bytes, cudaMemcpyDeviceToHost);
#endif
    }

    return cpu_logits;
}

} // namespace byteflow
