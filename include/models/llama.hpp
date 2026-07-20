#pragma once

#include "core/tensor.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace byteflow {

struct LlamaConfig {
    size_t vocab_size = 512;
    size_t hidden_dim = 128;
    size_t intermediate_dim = 256;
    size_t n_layers = 2;
    size_t n_heads = 4;
    size_t n_kv_heads = 4;
    size_t max_seq_len = 128;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
};

struct LlamaLayerWeights {
    std::shared_ptr<Tensor> wq; // [hidden_dim, hidden_dim]
    std::shared_ptr<Tensor> wk; // [hidden_dim, hidden_dim]
    std::shared_ptr<Tensor> wv; // [hidden_dim, hidden_dim]
    std::shared_ptr<Tensor> wo; // [hidden_dim, hidden_dim]

    std::shared_ptr<Tensor> w1; // [hidden_dim, intermediate_dim]
    std::shared_ptr<Tensor> w2; // [intermediate_dim, hidden_dim]
    std::shared_ptr<Tensor> w3; // [hidden_dim, intermediate_dim]

    std::shared_ptr<Tensor> attn_norm; // [hidden_dim]
    std::shared_ptr<Tensor> ffn_norm;  // [hidden_dim]
};

class LlamaModel {
public:
    LlamaModel(const LlamaConfig& config, DeviceType device);
    ~LlamaModel() = default;

    void load_weights(const std::string& path);
    void init_dummy_weights();

    std::shared_ptr<Tensor> forward(int token_id, int pos);

    const LlamaConfig& config() const { return config_; }

    std::shared_ptr<Tensor> token_embeddings; // [vocab_size, hidden_dim]
    std::shared_ptr<Tensor> output_norm;      // [hidden_dim]
    std::shared_ptr<Tensor> output_weight;    // [vocab_size, hidden_dim]
    std::vector<LlamaLayerWeights> layers;

private:
    void init_kv_cache();
    void init_activations();

    LlamaConfig config_;
    DeviceType device_;

    std::vector<std::shared_ptr<Tensor>> key_cache_;
    std::vector<std::shared_ptr<Tensor>> value_cache_;

    // Pre-allocated activation tensors
    std::shared_ptr<Tensor> x_;
    std::shared_ptr<Tensor> residual_;
    std::shared_ptr<Tensor> attn_norm_out_;
    std::shared_ptr<Tensor> q_;
    std::shared_ptr<Tensor> k_;
    std::shared_ptr<Tensor> v_;
    std::shared_ptr<Tensor> attn_out_;
    std::shared_ptr<Tensor> attn_proj_;
    std::shared_ptr<Tensor> ffn_norm_out_;
    std::shared_ptr<Tensor> w1_out_;
    std::shared_ptr<Tensor> w3_out_;
    std::shared_ptr<Tensor> ffn_gate_;
    std::shared_ptr<Tensor> ffn_out_;
    std::shared_ptr<Tensor> final_norm_out_;
    std::shared_ptr<Tensor> logits_;
};

} // namespace byteflow
