#include "models/llama.hpp"
#include <gtest/gtest.h>

using namespace byteflow;

TEST(ModelTest, ForwardPassCPU) {
    LlamaConfig config;
    config.vocab_size = 64;
    config.hidden_dim = 64;
    config.intermediate_dim = 128;
    config.n_layers = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.max_seq_len = 32;

    LlamaModel model(config, DeviceType::CPU);
    model.init_dummy_weights();

    auto logits1 = model.forward(5, 0);
    ASSERT_EQ(logits1->shape()[0], 64);
    EXPECT_NE(logits1->data<float>()[0], 0.0f);

    auto logits2 = model.forward(10, 1);
    ASSERT_EQ(logits2->shape()[0], 64);
    EXPECT_NE(logits2->data<float>()[0], 0.0f);
}

#ifdef BYTEFLOW_USE_CUDA
TEST(ModelTest, ForwardPassCUDA) {
    LlamaConfig config;
    config.vocab_size = 64;
    config.hidden_dim = 64;
    config.intermediate_dim = 128;
    config.n_layers = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.max_seq_len = 32;

    LlamaModel model(config, DeviceType::CUDA);
    model.init_dummy_weights();

    auto logits1 = model.forward(5, 0);
    ASSERT_EQ(logits1->shape()[0], 64);
    EXPECT_NE(logits1->data<float>()[0], 0.0f);

    auto logits2 = model.forward(10, 1);
    ASSERT_EQ(logits2->shape()[0], 64);
    EXPECT_NE(logits2->data<float>()[0], 0.0f);
}
#endif
