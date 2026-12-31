# Backends and optimizations

## CPU path

- **Quantized inference:** INT4 weights with per-group scales; fused int8/int4 dot-product kernels.
- **SIMD backends:** ARM NEON, `dotprod`, `i8mm`; x86-64 SSE2, AVX, AVX2/FMA, AVX-512 VNNI; WebAssembly SIMD128 and Relaxed SIMD.
- **Bit-exact scheduling:** results are identical across thread counts and SIMD levels; batched VAD/LID match streaming/single execution bit-for-bit.
- **Search and front-end:** AVX-512 `top_k` and 4-way unrolled log-sum-exp, SIMD RNN-T beam search, speculative batched greedy decoding, branch-free decoder prep, AVX2 8-frame batched FFT VAD/fbank, precomputed STFT twiddles, and parallel FMA matvecs.
- **Fixed overhead:** pooled scratch buffers, decoder context rings, and parallel row-block granularity tuned for 8 cores.

## CUDA backend (`--features cuda`)

Accelerates the **Zipformer2 full-context encoder** only. Streaming, VAD, fbank, beam search, text processing, `tinylid`, and Zapformer models (`arch=1`) stay on the CPU.

- **Custom kernels, no BLAS/cuDNN:** `mma.sync.m16n8k32` INT8 tensor-core GEMMs for quantized linears, 4-stage `cp.async` pipeline (8 stages for narrow tiles), `ldmatrix` loads, shared-memory preloaded scales, and adaptive tiles.
- **Fused operations:** im2col + activation quantization, gate + depthwise conv + swoosh, attention + relative position + softmax, residual/activation/bypass epilogues, and elementwise/conv kernels.
- **GPU-resident pipeline:** weights uploaded once at load; activations stay on device for the whole encode; fixed 768 MiB arena; deduplicated positional encodings; pinned async H2D staging.
- **Async GPU/CPU overlap:** `encode_begin`/`ready`/`end` APIs overlap GPU encodes with VAD, CPU search, and head work; speculative next-piece/end-of-turn encodes run while CPU evaluates the current result.
- **Fallback:** automatically falls back to CPU on init/upload/encode failure; `TINYASR_CUDA=0` forces CPU.
- **Serialization:** a `Models` instance assumes GPU encodes are serialized by the caller; the Python extension serializes them automatically.

Supported targets: `sm_80` (A100/A30), `sm_86` (RTX 30xx/A10/A40), `sm_87` (Jetson Orin), `sm_89` (RTX 40xx/L4/L40), `sm_90` (H100/H200), `sm_100` (B200/GB200), `sm_120` (RTX 50xx/RTX PRO Blackwell). CUDA 11.8+/12.x support `sm_80`–`sm_90`; Blackwell requires CUDA 12.8+ (13.0 recommended). Compute capability ≤ 7.5 uses the CPU build.

## Experimental Vulkan backend (`--features vulkan`)

- Self-contained Vulkan 1.0 compute implementation of the same full-context encoder with GLSL 450 shaders and a dynamically loaded Vulkan loader (no Vulkan headers or extra Rust crates).
- Packed-int8 dot-product path when `VK_KHR_shader_integer_dot_product`/`GL_EXT_integer_dot_product` is available, with a scalar fallback.
- Tiled quantized/f32 GEMMs, fused depthwise conv + swoosh + quantization, cached per-size buffers, precreated pipelines, batched descriptor sets, and reduced uploads/copies.
- Requires a 64-bit platform (Linux `libvulkan.so.1`, Windows `vulkan-1.dll`, macOS MoltenVK) and build tools `glslangValidator`/`glslang` plus a C++17 compiler.
- `cuda` takes precedence if both features are enabled. Force CPU with `TINYASR_VULKAN=0`.

## Performance snapshot

Benchmark on the local machine: **CPU** AMD Ryzen 7 7700 (8 cores / 16 threads), pinned to CPUs 0–7 with 8 tinyasr threads; **GPU** NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`), driver 595.112.07, CUDA 13.0. Model `en-es-it-pt`, language `en`, `beam=4`. Each backend/audio pair ran in a fresh process and the same loaded model was transcribed 5 times; numbers are the warm mean of runs 2–5 (model load excluded, audio decode included).

| Backend | 49:07 audio (2947.007 s) | RTF / × realtime | Speedup vs CPU | 1:56:53 audio (7013.040 s) | RTF / × realtime | Speedup vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| **CPU** (Ryzen 7 7700, 8 threads) | 16.780 s | 0.00569 / 175.6× | 1.00× | 33.231 s | 0.00474 / 211.0× | 1.00× |
| **CUDA** (RTX 5060 Ti 16 GB) | **3.175 s** | **0.00108 / 928.1×** | **5.28×** | **7.060 s** | **0.00101 / 993.4×** | **4.71×** |
| **Vulkan** (RTX 5060 Ti 16 GB, experimental) | 6.649 s | 0.00226 / 443.2× | 2.52× | 11.511 s | 0.00164 / 609.2× | 2.89× |

- **CUDA is fastest:** 5.28× / 4.71× faster than CPU on the 49:07 / 1:56:53 recordings.
- **Vulkan is second:** 2.52× / 2.89× faster than CPU, reaching 48% / 61% of CUDA's throughput.
- **Combined workload** (9960.047 s / 2:46:00 total audio): CPU 50.011 s (RTF 0.00502, 199.2× realtime), CUDA 10.235 s (RTF 0.00103, 973.1×, 4.89× vs CPU), Vulkan 18.160 s (RTF 0.00182, 548.5×, 2.75× vs CPU).
- **Stable and deterministic:** repeats are byte-identical within each backend; cross-backend normalized WER vs CPU is 0.51–1.36%. Model load time is ~0.06 s (CPU), ~0.30 s (Vulkan), and ~0.35 s (CUDA).

Upstream mobile/WASM results: ~48× realtime on a Samsung Galaxy Z Fold7, ~155× realtime on an Apple M5 Pro (4 threads), and ~65× realtime single-threaded WASM with relaxed SIMD.

For deeper kernel notes and validation data, see [`CUDA.md`](https://github.com/RyanStudioo/tinyasr-gpu/blob/main/CUDA.md) and [`VULKAN.md`](https://github.com/RyanStudioo/tinyasr-gpu/blob/main/VULKAN.md).
