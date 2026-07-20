#pragma once

#include "server/scheduler.hpp"
#include <string>
#include <memory>
#include <thread>

namespace byteflow {

class HttpServer {
public:
    HttpServer(int port, std::shared_ptr<Scheduler> scheduler);
    ~HttpServer();

    // Disable copy/move
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void start();
    void stop();

private:
    void listen_loop();
    void handle_client(int client_fd);

    int port_;
    int server_fd_ = -1;
    std::shared_ptr<Scheduler> scheduler_;
    std::thread listener_thread_;
    bool running_ = false;
};

} // namespace byteflow
