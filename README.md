# ByteFlow

ByteFlow is a high-performance C++/CUDA LLM inference engine built from scratch. It features modular hardware backends, dynamic memory allocator utilities, an asynchronous token scheduler, and a native TCP HTTP server implementing the OpenAI chat completions specification.

For a detailed breakdown of the internal design, diagrams, and future roadmap, see [docs/architecture.md](docs/architecture.md).

---

## Directory Structure

```text
ByteFlow/
├── CMakeLists.txt          # Root build configuration file
├── README.md               # Main project documentation
├── docs/                   # Additional documentation (architecture, API specs)
│   └── architecture.md
│
├── include/                # Public header files (.h, .hpp)
│   ├── core/               # Core data structures (Tensor, MemoryManager)
│   ├── ops/                # Math operators (MatMul, Softmax, RoPE)
│   ├── models/             # Model architectures (Llama)
│   ├── tokenizer/          # BPE Tokenizer interfaces
│   └── server/             # HTTP server and scheduler definitions
│
├── src/                    # Source code files (.cpp, .cu)
│   ├── CMakeLists.txt
│   ├── core/               # Implementations for memory and base tensor logic
│   ├── ops/                # CPU (OpenBLAS) & GPU (CUDA/cuBLAS) math kernels
│   │   ├── cpu/
│   │   └── cuda/
│   ├── models/             # Forward pass sequencing and KV cache logic
│   ├── tokenizer/          # BPE decoding and vocab parser logic
│   └── server/             # REST API routing and request scheduling
│
├── tests/                  # Unit tests (Google Test framework)
│   ├── CMakeLists.txt
│   ├── test_tensor.cpp
│   ├── test_ops.cpp
│   ├── test_tokenizer.cpp
│   ├── test_model.cpp
│   └── test_server.cpp
│
├── benchmarks/             # Performance testing (Google Benchmark)
│   └── CMakeLists.txt
│
└── models_dir/             # Directory to store model files
```

---

## Prerequisites

- **CMake**: >= 3.24
- **C++ Compiler**: GCC >= 11, Clang >= 14 (supports C++20 standard)
- **CUDA Toolkit (Optional)**: >= 12.0 (for GPU acceleration)
- **OpenBLAS (Optional)**: (for optimized CPU operations)
  ```bash
  sudo apt install -y libopenblas-dev
  ```

---

## Building the Project

Configure and compile the project using CMake:
```bash
# Configure the build (creates build/ folder)
cmake -S . -B build

# Compile the library and tests
cmake --build build
```

---

## Running the Unit Tests

Execute the unit tests using `ctest` to verify tensors, math operators, tokenizer, model sequencing, scheduler queues, and HTTP socket bindings:
```bash
ctest --test-dir build --output-on-failure
```

---

## Running the OpenAI-Compatible API Server

You can write a simple entrypoint (e.g. `main.cpp`) to run the engine as a local API service:

```cpp
#include "models/llama.hpp"
#include "tokenizer/tokenizer.hpp"
#include "server/scheduler.hpp"
#include "server/server.hpp"
#include <memory>

using namespace byteflow;

int main() {
    LlamaConfig config;
    config.vocab_size = 512;
    config.hidden_dim = 128;
    config.intermediate_dim = 256;
    
    // Choose CPU or CUDA
    auto model = std::make_shared<LlamaModel>(config, DeviceType::CPU);
    model->init_dummy_weights();
    
    auto tokenizer = std::make_shared<Tokenizer>();
    tokenizer->load("vocab.txt");
    
    auto scheduler = std::make_shared<Scheduler>(model, tokenizer);
    scheduler->start();
    
    // Start listening on port 8080
    HttpServer server(8080, scheduler);
    server.start();
    
    // Keep server running...
    std::this_thread::sleep_for(std::chrono::hours(24));
    return 0;
}
```

Once running, send requests using standard `curl` messages:
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "hello"}
    ],
    "max_tokens": 32
  }'
```
Response format:
```json
{
  "id": "chatcmpl-123",
  "object": "chat.completion",
  "created": 1677649420,
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "..."
    },
    "finish_reason": "stop"
  }]
}
```
