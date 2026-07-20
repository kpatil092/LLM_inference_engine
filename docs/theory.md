# ByteFlow: Mathematical and Conceptual Theory

This document provides the mathematical formulas, architectural theory, and hardware optimization concepts underlying the **ByteFlow** inference engine.

---

## 1. Autoregressive LLM Inference: Prefill vs. Decode

LLM inference is split into two distinct phases with different computational behaviors.

```text
Prompt Tokens (e.g., 3 tokens) ────► [ Prefill Phase ] ────► Computes initial KV Cache (Compute-Bound)
                                            │
                                            ▼
Generated Token (Step pos)    ────► [ Decode Phase ]  ────► Updates Cache & Generates next token (Memory-Bound)
```

### A. Prefill Phase (Prompt Processing)
* **Goal**: Process all prompt tokens in parallel to generate the initial KV (Key-Value) cache.
* **Math**: Performs large matrix-matrix multiplications ($Q \times K^T$).
* **Characteristics**: **Compute-bound** (limited by arithmetic throughput, i.e., FLOPs/sec of the CPU/GPU). It scales efficiently on matrix engines (tensor cores).

### B. Decode Phase (Autoregressive Generation)
* **Goal**: Process one token at a time to generate subsequent tokens sequentially.
* **Math**: Performs matrix-vector multiplications. At step $t$, we compute query vector $q_t \in \mathbb{R}^{1 \times d}$ and multiply it with accumulated history keys $K_{\le t} \in \mathbb{R}^{t \times d}$.
* **Characteristics**: **Memory-bound** (limited by memory bandwidth, i.e., GB/s of RAM/VRAM). The processor spends most of its time loading weights from RAM/VRAM into local caches rather than doing arithmetic.

---

## 2. The KV Cache Mechanism

Without a KV cache, processing step $t$ requires re-evaluating the attention maps for all tokens $0 \dots t$. This results in a quadratic execution time complexity of $O(t^3)$. 

By saving the Key ($K$) and Value ($V$) activations of previous steps, we avoid recalculating them.

### Cache State Mapping
At layer $l$, the cache tensors are allocated with shape:
$$\text{Cache Shape} = [L_{\text{max}}, H, D_{\text{head}}]$$
where $L_{\text{max}}$ is the maximum sequence length, $H$ is the number of heads, and $D_{\text{head}}$ is the dimension of each head.

At generation step $t$, the new key $k_t$ and value $v_t$ are written to the cache:
$$\text{KeyCache}[t, :, :] \leftarrow k_t$$
$$\text{ValCache}[t, :, :] \leftarrow v_t$$

---

## 3. Mathematical Operators

### A. Root Mean Square Normalization (RMSNorm)
RMSNorm is a computationally simplified alternative to LayerNorm. It replaces the mean centering step with a raw root-mean-square calculation, saving arithmetic operations while preserving normalization stability.

$$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$
$$y_i = \frac{x_i}{\text{RMS}(x)} \times w_i$$
where $x \in \mathbb{R}^d$ is the input vector, $w \in \mathbb{R}^d$ is the learnable weight vector, and $\epsilon$ is a small float constant for division stability.

### B. Rotary Position Embedding (RoPE)
RoPE encodes positional information by rotating query ($q$) and key ($k$) vectors in 2D complex planes.

For a 2D vector slice $x = [x_1, x_2]^T$ at position $m$ with frequency $\theta$:
$$R_{\theta, m}^2 x = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}$$

For a full head dimension $d$, the vector is split into $d/2$ pairs, and each pair $i$ is rotated by its respective frequency:
$$\theta_i = \theta_{\text{base}}^{-2i/d}$$

### C. Causal Attention
For query $Q$, accumulated keys $K$, and values $V$:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_{\text{k}}}}\right) V$$

For a single token decoding step $t$:
1. **Scores vector** $S \in \mathbb{R}^{t+1}$:
   $$S_i = \frac{\sum_{j=1}^{d_{\text{head}}} q_j \cdot K[i, h, j]}{\sqrt{d_{\text{head}}}}, \quad i \in [0, t]$$
2. **Softmax**:
   $$P_i = \frac{e^{S_i - \max(S)}}{\sum_{k=0}^{t} e^{S_k - \max(S)}}$$
3. **Value Aggregation**:
   $$\text{Output}_j = \sum_{i=0}^{t} P_i \cdot V[i, h, j]$$

### D. SwiGLU Activation
Llama models use the SwiGLU (Swish Gated Linear Unit) activation in their Feed-Forward Networks (FFN).

$$\text{SwiGLU}(x) = \text{Swish}(x W_1) \otimes (x W_3)$$
$$\text{Swish}(z) = z \cdot \text{Sigmoid}(\beta z) = \frac{z}{1 + e^{-\beta z}}$$
$$\text{FFN\_Out}(x) = \text{SwiGLU}(x) W_2$$

---

## 4. Hardware Optimizations

### A. CUDA Thread Block Reductions (RMSNorm & Softmax)
Reductions (like calculating $\sum x_i^2$ or $\max(x)$) require communication between threads. ByteFlow implements these using **block shared memory reductions**:

```text
Thread 0    Thread 1    Thread 2    Thread 3
   │           │           │           │
   ▼           ▼           ▼           ▼
[ x0^2 ]    [ x1^2 ]    [ x2^2 ]    [ x3^2 ]  <── Local Register Accumulation
   └─────┬─────┘           └─────┬─────┘
         ▼                       ▼
      [ Sum ]                 [ Sum ]         <── Shared Memory Reduction Step 1
         └──────────┬────────────┘
                    ▼
               [ Block Sum ]                  <── Final Sum in sdata[0]
```

By storing temporary sums in shared memory (`__shared__ float sdata[]`) and reducing them in a tree structure ($O(\log N)$ stages), we minimize slow global memory accesses.

### B. Matrix Multiplications via GEMM Libraries
General Matrix Multiplications (GEMM) are optimized to target modern processor cache levels (L1, L2, L3) and vector execution pipes:
* **CPU (OpenBLAS)**: Uses cache blocking, loop unrolling, and AVX SIMD vector registers to calculate multiple elements in parallel.
* **GPU (cuBLAS)**: Targets GPU Tensor Cores, partitioning the matrices into tiles and performing massive parallel multiply-accumulate operations.
