#include "server/server.hpp"
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <iostream>
#include <sstream>
#include <future>
#include <cstring>

namespace byteflow {

HttpServer::HttpServer(int port, std::shared_ptr<Scheduler> scheduler)
    : port_(port), scheduler_(scheduler) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::start() {
    server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        throw std::runtime_error("HttpServer: Failed to create socket");
    }

    int opt = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(port_);

    if (bind(server_fd_, (struct sockaddr*)&address, sizeof(address)) < 0) {
        close(server_fd_);
        throw std::runtime_error("HttpServer: Failed to bind socket to port " + std::to_string(port_));
    }

    if (listen(server_fd_, 10) < 0) {
        close(server_fd_);
        throw std::runtime_error("HttpServer: Failed to listen");
    }

    running_ = true;
    listener_thread_ = std::thread(&HttpServer::listen_loop, this);
    std::cout << "HttpServer: Listening on http://localhost:" << port_ << std::endl;
}

void HttpServer::stop() {
    if (!running_) return;
    running_ = false;

    // Trigger socket shutdown to wake up accept block
    if (server_fd_ != -1) {
        shutdown(server_fd_, SHUT_RDWR);
        close(server_fd_);
        server_fd_ = -1;
    }

    if (listener_thread_.joinable()) {
        listener_thread_.join();
    }
}

void HttpServer::listen_loop() {
    while (running_) {
        sockaddr_in client_addr{};
        socklen_t addr_len = sizeof(client_addr);
        int client_fd = accept(server_fd_, (struct sockaddr*)&client_addr, &addr_len);
        if (client_fd < 0) {
            if (running_) {
                std::cerr << "HttpServer: Accept failed" << std::endl;
            }
            continue;
        }

        std::thread(&HttpServer::handle_client, this, client_fd).detach();
    }
}

// Simple helper to extract value of a JSON key (e.g. "prompt") from payload
static std::string extract_json_value(const std::string& json, const std::string& key) {
    size_t key_pos = json.find("\"" + key + "\"");
    if (key_pos == std::string::npos) return "";

    size_t colon_pos = json.find(":", key_pos);
    if (colon_pos == std::string::npos) return "";

    size_t start_quote = json.find("\"", colon_pos);
    if (start_quote == std::string::npos) return "";

    size_t end_quote = json.find("\"", start_quote + 1);
    if (end_quote == std::string::npos) return "";

    return json.substr(start_quote + 1, end_quote - start_quote - 1);
}

void HttpServer::handle_client(int client_fd) {
    char buffer[4096] = {0};
    ssize_t bytes_read = read(client_fd, buffer, sizeof(buffer) - 1);
    if (bytes_read <= 0) {
        close(client_fd);
        return;
    }

    std::string request(buffer);
    size_t body_pos = request.find("\r\n\r\n");
    if (body_pos == std::string::npos) {
        close(client_fd);
        return;
    }

    std::string body = request.substr(body_pos + 4);

    // Endpoint Routing
    if (request.find("POST /v1/chat/completions") == std::string::npos &&
        request.find("POST /v1/completions") == std::string::npos) {
        
        std::string response = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
        send(client_fd, response.c_str(), response.size(), 0);
        close(client_fd);
        return;
    }

    // Extract prompt from payload
    // Handles OpenAI structure: {"messages": [{"role": "user", "content": "hello"}]}
    // Or standard: {"prompt": "hello"}
    std::string prompt = extract_json_value(body, "content");
    if (prompt.empty()) {
        prompt = extract_json_value(body, "prompt");
    }

    if (prompt.empty()) {
        std::string err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\r\n{\"error\": \"Missing prompt or content field\"}";
        send(client_fd, err_resp.c_str(), err_resp.size(), 0);
        close(client_fd);
        return;
    }

    // Set up synchronization promise to wait for token generation stream to complete
    auto response_text = std::make_shared<std::string>();
    auto promise_finish = std::make_shared<std::promise<void>>();
    auto future_finish = promise_finish->get_future();

    GenerationRequest gen_req;
    gen_req.prompt = prompt;
    gen_req.max_tokens = 32;
    gen_req.callback = [response_text, promise_finish](const std::string& text, bool is_finished) {
        if (is_finished) {
            promise_finish->set_value();
        } else {
            *response_text += text;
        }
    };

    scheduler_->add_request(gen_req);

    // Block client handler thread until inference completes
    future_finish.wait();

    // Construct OpenAI compatible Chat Completion JSON Response
    std::stringstream json_body;
    json_body << "{"
              << "\"id\":\"chatcmpl-123\","
              << "\"object\":\"chat.completion\","
              << "\"created\":1677649420,"
              << "\"choices\":[{"
              <<   "\"index\":0,"
              <<   "\"message\":{"
              <<     "\"role\":\"assistant\","
              <<     "\"content\":\"" << *response_text << "\""
              <<   "},"
              <<   "\"finish_reason\":\"stop\""
              << "}],"
              << "\"usage\":{"
              <<   "\"prompt_tokens\":0,"
              <<   "\"completion_tokens\":0,"
              <<   "\"total_tokens\":0"
              << "}"
              << "}";

    std::string json_str = json_body.str();
    std::stringstream http_response;
    http_response << "HTTP/1.1 200 OK\r\n"
                  << "Content-Type: application/json\r\n"
                  << "Content-Length: " << json_str.size() << "\r\n"
                  << "Connection: close\r\n\r\n"
                  << json_str;

    std::string resp_str = http_response.str();
    send(client_fd, resp_str.c_str(), resp_str.size(), 0);
    close(client_fd);
}

} // namespace byteflow
