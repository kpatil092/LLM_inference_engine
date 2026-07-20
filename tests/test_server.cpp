#include "server/scheduler.hpp"
#include "server/server.hpp"
#include <gtest/gtest.h>
#include <future>
#include <fstream>
#include <cstdio>

using namespace byteflow;

TEST(ServerTest, SchedulerInference) {
    std::string vocab_path = "server_vocab.txt";
    std::ofstream vocab_file(vocab_path);
    ASSERT_TRUE(vocab_file.is_open());
    vocab_file << "0 <unk> 0.0\n";
    vocab_file << "1 <s> 0.0\n";
    vocab_file << "2 </s> 0.0\n";
    vocab_file << "3 a 1.0\n";
    vocab_file << "4 b 1.0\n";
    vocab_file << "5 c 1.0\n";
    vocab_file.close();

    auto tokenizer = std::make_shared<Tokenizer>();
    tokenizer->load(vocab_path);

    LlamaConfig config;
    config.vocab_size = 6;
    config.hidden_dim = 64;
    config.intermediate_dim = 128;
    config.n_layers = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.max_seq_len = 32;

    auto model = std::make_shared<LlamaModel>(config, DeviceType::CPU);
    model->init_dummy_weights();

    auto scheduler = std::make_shared<Scheduler>(model, tokenizer);
    scheduler->start();

    std::promise<void> promise_finish;
    auto future_finish = promise_finish.get_future();
    std::string generated_text = "";

    GenerationRequest req;
    req.prompt = "a";
    req.max_tokens = 5;
    req.callback = [&](const std::string& text, bool is_finished) {
        if (is_finished) {
            promise_finish.set_value();
        } else {
            generated_text += text;
        }
    };

    scheduler->add_request(req);
    future_finish.wait();

    EXPECT_FALSE(generated_text.empty());

    scheduler->stop();
    std::remove(vocab_path.c_str());
}

TEST(ServerTest, HttpServerBinding) {
    auto tokenizer = std::make_shared<Tokenizer>();
    LlamaConfig config;
    config.vocab_size = 6;
    config.hidden_dim = 64;
    config.intermediate_dim = 128;
    config.n_layers = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.max_seq_len = 32;

    auto model = std::make_shared<LlamaModel>(config, DeviceType::CPU);
    auto scheduler = std::make_shared<Scheduler>(model, tokenizer);

    // Bind server on a high test port
    HttpServer server(28080, scheduler);
    
    EXPECT_NO_THROW(server.start());
    EXPECT_NO_THROW(server.stop());
}
