# ByteFlow: High-Performance C++/CUDA LLM Inference Engine

ByteFlow is a lightweight, high-performance C++/CUDA LLM inference engine designed from scratch. It features modular hardware backends, dynamic memory allocation utilities, a greedy autoregressive scheduler, and a zero-dependency HTTP server implementing the OpenAI chat completions specification.

---

## 1. System Architecture

ByteFlow employs a layered design separating raw memory buffers, mathematical operators, tokenizer sequences, model architecture loops, and network communications.

```mermaid
graph TD
    Client[HTTP Client / Curl] -->|POST /v1/chat/completions| HTTP[HttpServer Socket]
    HTTP -->|Enqueue Request| Queue[Scheduler Request Queue]
    Queue -->|Process Next Request| Worker[Scheduler Worker Thread]
    
    subgraph Engine [ByteFlow Engine Core]
        Worker -->|1. Encode Prompt| Tok[BPE Tokenizer]
        Worker -->|2. Run Forward Pass| Llama[LlamaModel Block]
        
        subgraph Operations [Operators Dispatcher]
            Llama -->|Dispatch by Tensor Device| Ops[Ops Entry Point]
            Ops -->|Device = CPU| CPU[CPU Kernels / OpenBLAS]
            Ops -->|Device = CUDA| CUDA[CUDA Kernels / cuBLAS]
        end
        
        subgraph Memory [Memory Layer]
            CPU -->|Read/Write Data| Alloc[MemoryManager]
            CUDA -->|Read/Write Data| Alloc
        end
        
        Llama -->|3. Retrieve/Update KV| KVCache[KV Cache Allocator]
    end
    
    Worker -->|4. Decode Token & Stream| HTTP
```

---

## 2. Module Details

### A. Core Tensor & Memory Infrastructure
* **Tensor (`core/tensor.hpp`)**: Manages multidimensional tensor layouts, shapes, strides, data types (`FP32`, etc.), and device placement (`CPU` or `CUDA`). Copy operations between CPU and GPU are handled cleanly via `.to(DeviceType)`.
* **MemoryManager (`core/allocator.hpp`)**: Standardizes allocation across backends. Abstracts system `malloc`/`free` and CUDA `cudaMalloc`/`cudaFree`. Allows zero-allocation forward passes by managing pre-allocated intermediate activation buffers.

### B. Math Operator Kernels (`ops/`)
* **RMSNorm**: Implemented on CPU and GPU. The GPU kernel leverages thread-block shared memory to calculate row-wise sums of squares in parallel.
* **Softmax**: Causal softmax scaling using block reduction methods on CUDA and standard SIMD-optimized math on CPU.
* **RoPE (Rotary Position Embedding)**: Performs dynamic rotational coordinate transformations on the head dimension grid.
* **MatMul**: Leverages OpenBLAS on CPU and NVIDIA cuBLAS on GPU for optimal GEMM (General Matrix Multiplication) throughput.
* **Causal Attention**: A custom CUDA decoder kernel designed to handle query-key dot products, scaling, causal softmax, and value aggregation within block shared memory for single-token inferences.

### C. Byte-Pair Encoding (BPE) Tokenizer (`tokenizer/`)
* Implements the greedy BPE merge algorithm. Uses token priority scores to collapse character sequences.
* Standalone parsing capabilities for loading token vocabularies and score descriptors.

### D. Llama Model & KV Cache (`models/`)
* **KV Cache**: Manages Key-Value sequences for active layers. Tensors of shape `[max_seq_len, hidden_dim]` are pre-allocated per layer and updated dynamically at token index `pos`.
* **Zero Allocation Sequencing**: All layer outputs, norm buffers, and FFN gates are pre-allocated during model initialization, guaranteeing that **no dynamic heap memory allocations occur during inference cycles**.

### E. Scheduler & Web API (`server/`)
* **Asynchronous Scheduler**: Orchestrates prompt encoding, KV Cache prefilling, autoregressive greedy token decoding (argmax logits selection), and callback-driven stream responses.
* **HttpServer**: A native C++ socket server listening for incoming HTTP connections. Parses OpenAI-formatted POST requests, triggers the scheduler, and returns OpenAI-compliant JSON payloads.

---

## 3. Project Scope & Design Decisions
* **Zero External Dependencies**: The core server and scheduler utilize standard POSIX socket and threading libraries (`<sys/socket.h>`, `<thread>`), eliminating heavy server frameworks.
* **Optional GPU Acceleration**: The build system dynamically identifies if `nvcc` or `OpenBLAS` are present. If absent, the engine falls back to naive CPU math kernels.
* **Decoder-Only Optimizations**: The engine is tailored for autoregressive, single-token generation stages (decoding phase).

---

## 4. Future Roadmap & Scaling

```mermaid
gantt
    title ByteFlow Scaling Roadmap
    dateFormat  YYYY-MM-DD
    section Optimization
    PagedAttention Cache Allocation :active, 2026-08-01, 30d
    Quantization FP8/INT4 Kernels   : 2026-09-01, 30d
    section Throughput
    Continuous Batching Scheduler   : 2026-10-01, 40d
    section Parallelism
    Tensor Parallel Multi-GPU       : 2026-11-10, 45d
```

### A. PagedAttention
* **Current Limitation**: KV caches are allocated continuously for `max_seq_len`, leading to memory fragmentation (virtual memory waste).
* **Future Solution**: Segment the KV Cache into fixed-size virtual blocks (similar to OS paging) and map them dynamically.

### B. Quantization
* Add quantized weights loading (e.g., GGUF INT4, INT8, FP8) and write custom fused kernels to unpack and multiply low-bit values.

### C. Continuous Batching
* Transition the scheduler from processing requests sequentially to token-level batching. Multiple requests are dynamically combined into a single matrix multiplication in the forward loop, boosting system throughput.

### D. Tensor Parallelism (TP)
* Implement split-weight matrix multiplications across multiple GPUs using MPI or NCCL, allowing execution of larger models (e.g., Llama-70B).
