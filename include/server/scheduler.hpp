#pragma once

#include "models/llama.hpp"
#include "tokenizer/tokenizer.hpp"
#include <string>
#include <vector>
#include <queue>
#include <mutex>
#include <thread>
#include <functional>
#include <memory>
#include <condition_variable>

namespace byteflow {

struct GenerationRequest {
    std::string prompt;
    int max_tokens = 32;
    std::function<void(const std::string&, bool)> callback; // Streams output tokens (text, is_finished)
};

class Scheduler {
public:
    Scheduler(std::shared_ptr<LlamaModel> model, std::shared_ptr<Tokenizer> tokenizer);
    ~Scheduler();

    // Disable copy/move
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    void add_request(const GenerationRequest& req);

    void start();
    void stop();

private:
    void worker_loop();

    std::shared_ptr<LlamaModel> model_;
    std::shared_ptr<Tokenizer> tokenizer_;
    std::queue<GenerationRequest> queue_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_thread_;
    bool running_ = false;
};

} // namespace byteflow
