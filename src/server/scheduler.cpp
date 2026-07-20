#include "server/scheduler.hpp"
#include <iostream>
#include <algorithm>

namespace byteflow {

Scheduler::Scheduler(std::shared_ptr<LlamaModel> model, std::shared_ptr<Tokenizer> tokenizer)
    : model_(model), tokenizer_(tokenizer) {}

Scheduler::~Scheduler() {
    stop();
}

void Scheduler::start() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (running_) return;
        running_ = true;
    }
    worker_thread_ = std::thread(&Scheduler::worker_loop, this);
}

void Scheduler::stop() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!running_) return;
        running_ = false;
    }
    cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void Scheduler::add_request(const GenerationRequest& req) {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        queue_.push(req);
    }
    cv_.notify_one();
}

void Scheduler::worker_loop() {
    while (true) {
        GenerationRequest req;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return !queue_.empty() || !running_; });

            if (!running_ && queue_.empty()) {
                break;
            }

            req = queue_.front();
            queue_.pop();
        }

        // Process request autoregressively
        std::vector<int> tokens = tokenizer_->encode(req.prompt);
        if (tokens.empty()) {
            req.callback("", true);
            continue;
        }

        int max_gen = req.max_tokens;
        int vocab_size = model_->config().vocab_size;

        int current_token = tokens[0];
        int pos = 0;

        // 1. Prefill sequence tokens (excluding the last one)
        for (size_t i = 0; i < tokens.size() - 1; ++i) {
            model_->forward(tokens[i], pos);
            pos++;
        }
        current_token = tokens.back();

        // 2. Autoregressive generation
        for (int step = 0; step < max_gen; ++step) {
            auto logits = model_->forward(current_token, pos);
            pos++;

            // Greedy decoding: ArgMax
            float* logits_ptr = logits->data<float>();
            int next_token = 0;
            float max_logit = logits_ptr[0];

            for (int v = 1; v < vocab_size; ++v) {
                if (logits_ptr[v] > max_logit) {
                    max_logit = logits_ptr[v];
                    next_token = v;
                }
            }

            // Check for End of Sequence
            if (next_token == tokenizer_->eos_id()) {
                break;
            }

            std::string text = tokenizer_->decode({next_token});
            req.callback(text, false);

            current_token = next_token;
        }

        // Finished request
        req.callback("", true);
    }
}

} // namespace byteflow
