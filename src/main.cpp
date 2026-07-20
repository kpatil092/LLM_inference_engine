#include "models/llama.hpp"
#include "tokenizer/tokenizer.hpp"
#include "server/scheduler.hpp"
#include "server/server.hpp"
#include <memory>
#include <iostream>
#include <fstream>
#include <thread>
#include <chrono>

using namespace byteflow;

void create_default_vocab_file(const std::string& path) {
    std::ifstream check(path);
    if (check.good()) return; // Already exists

    std::ofstream vocab_file(path);
    if (!vocab_file.is_open()) return;

    // A small sample vocabulary to allow encoding and decoding simple sentences
    vocab_file << "0 <unk> 0.0\n";
    vocab_file << "1 <s> 0.0\n";
    vocab_file << "2 </s> 0.0\n";
    vocab_file << "3 h 1.0\n";
    vocab_file << "4 e 1.0\n";
    vocab_file << "5 l 1.0\n";
    vocab_file << "6 o 1.0\n";
    vocab_file << "7 _ 1.0\n"; // space representation
    vocab_file << "8 w 1.0\n";
    vocab_file << "9 r 1.0\n";
    vocab_file << "10 d 1.0\n";
    vocab_file << "11 he 2.0\n";
    vocab_file << "12 ll 2.5\n";
    vocab_file << "13 lo 2.0\n";
    vocab_file << "14 hell 4.0\n";
    vocab_file << "15 hello 5.0\n";
    vocab_file << "16 wo 2.0\n";
    vocab_file << "17 rl 2.0\n";
    vocab_file << "18 rld 3.0\n";
    vocab_file << "19 world 5.0\n";
    vocab_file.close();
    std::cout << "Created default vocabulary file: " << path << std::endl;
}

int main() {
    std::cout << "===========================================" << std::endl;
    std::cout << "   Starting ByteFlow Local Inference Server" << std::endl;
    std::cout << "===========================================" << std::endl;

    std::string vocab_path = "vocab.txt";
    create_default_vocab_file(vocab_path);

    // Initialize configuration
    LlamaConfig config;
    config.vocab_size = 20;
    config.hidden_dim = 64;
    config.intermediate_dim = 128;
    config.n_layers = 2;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.max_seq_len = 64;

    // Determine device (Default to CPU for local stability, switch to CUDA if compiling with GPU support)
    DeviceType device = DeviceType::CPU;
#ifdef BYTEFLOW_USE_CUDA
    device = DeviceType::CUDA;
    std::cout << "Device: GPU (CUDA Enabled)" << std::endl;
#else
    std::cout << "Device: CPU-only" << std::endl;
#endif

    // Instantiate model and load weights
    std::cout << "Initializing model..." << std::endl;
    auto model = std::make_shared<LlamaModel>(config, device);
    model->init_dummy_weights();

    // Load Tokenizer
    std::cout << "Loading tokenizer vocabulary..." << std::endl;
    auto tokenizer = std::make_shared<Tokenizer>();
    tokenizer->load(vocab_path);
    tokenizer->set_special_tokens(1, 2, 0);

    // Initialize Asynchronous Request Scheduler
    std::cout << "Starting request scheduler..." << std::endl;
    auto scheduler = std::make_shared<Scheduler>(model, tokenizer);
    scheduler->start();

    // Start HttpServer on port 8080
    int port = 8080;
    auto server = std::make_unique<HttpServer>(port, scheduler);
    server->start();

    std::cout << "\nByteFlow server is ready to accept completions requests!" << std::endl;
    std::cout << "Test it by running this command in another terminal window:\n" << std::endl;
    std::cout << "  curl http://localhost:8080/v1/chat/completions \\" << std::endl;
    std::cout << "    -H \"Content-Type: application/json\" \\" << std::endl;
    std::cout << "    -d '{\"messages\": [{\"role\": \"user\", \"content\": \"hello_world\"}]}'" << std::endl;
    std::cout << "\nPress Ctrl+C to terminate the server." << std::endl;
    std::cout << "===========================================" << std::endl;

    // Keep server alive
    while (true) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    scheduler->stop();
    return 0;
}
