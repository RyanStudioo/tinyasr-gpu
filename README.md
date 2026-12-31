# tinyasr-gpu

**tinyasr** is a lightweight on-device speech recognition library and collection of quantized INT4 Zipformer models. It delivers multilingual ASR in ~30–38 MiB per model with no third-party Rust dependencies, running on mobile, desktop, server, and browser (WebAssembly).

This repository (`tinyasr-gpu`) is a GPU-enabled fork of [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). It adds an optional **CUDA** backend, an experimental **Vulkan** backend, and the **`tinyasr-gpu`** Python package/CLI, while remaining bit-for-bit compatible with the CPU implementation.

- **Live demo:** https://dkaraush.github.io/tinyasr/web/
- **Models:** https://huggingface.co/TelegramMessenger/TinyASR
- **Full benchmark:** https://dkaraush.github.io/tinyasr/benchmark.html
- **Upstream:** https://github.com/dkaraush/tinyasr

<img src="benchmark.svg" width="1160" alt="WER/CER benchmark chart">

## Features

- **Tiny models:** 38 recognizer files (~29–38 MiB gzipped) covering 75 languages and script variants, ~120 MiB RAM when loaded.
- **Streaming + full context:** live sessions with partial results and end-of-turn detection; chunked file transcription over full context with constant ~2–3 MiB audio RAM.
- **Production-ready output:** punctuation, capitalization, word timestamps, `tinypar` paragraph formatting, Silero VAD v5/v6, and context biasing from raw text or hotwords.
- **Spoken language ID:** `tinylid` (78 languages + `other`, ~4 MiB) with optional VAD speech filtering, in both Rust and C APIs.
- **Portable:** CPU kernels for ARM, x86-64, and WASM; optional CUDA and Vulkan full-context encoders with CPU fallback; `no_std` + `alloc` support.
- **Python + CLI:** PyO3/maturin package with model download/verification, audio decoding, CUDA diagnostics, and prebuilt CUDA variant wheels.

## Optimizations

### CPU path

- **Quantized inference:** INT4 weights with per-group scales; fused int8/int4 dot-product kernels.
- **SIMD backends:** ARM NEON, `dotprod`, `i8mm`; x86-64 SSE2, AVX, AVX2/FMA, AVX-512 VNNI; WebAssembly SIMD128 and Relaxed SIMD.
- **Bit-exact scheduling:** results are identical across thread counts and SIMD levels; batched VAD/LID match streaming/single execution bit-for-bit.
- **Search and front-end:** AVX-512 `top_k` and 4-way unrolled log-sum-exp, SIMD RNN-T beam search, speculative batched greedy decoding, branch-free decoder prep, AVX2 8-frame batched FFT VAD/fbank, precomputed STFT twiddles, and parallel FMA matvecs.
- **Fixed overhead:** pooled scratch buffers, decoder context rings, parallel row-block granularity tuned for 8 cores.

### CUDA backend (`--features cuda`)

Accelerates the **Zipformer2 full-context encoder** only; streaming, VAD, fbank, beam search, text processing, `tinylid`, and Zapformer models stay on CPU.

- **Custom kernels, no BLAS/cuDNN:** `mma.sync.m16n8k32` INT8 tensor-core GEMMs for quantized linears, 4-stage `cp.async` pipeline (8 stages for narrow tiles), `ldmatrix` loads, shared-memory preloaded scales, and adaptive tiles.
- **Fused operations:** im2col + activation quantization, gate + depthwise conv + swoosh, attention + relative position + softmax, residual/activation/bypass epilogues, and elementwise/conv kernels.
- **GPU-resident pipeline:** weights uploaded once at load; activations stay on device for the whole encode; fixed 768 MiB arena; deduplicated positional encodings; pinned async H2D staging.
- **Async GPU/CPU overlap:** `encode_begin`/`ready`/`end` API overlaps GPU encodes with VAD, CPU search, and head work; speculative next-piece/end-of-turn encodes run while the CPU evaluates the current result.
- **Fallback:** automatically falls back to CPU on init/upload/encode failure; `TINYASR_CUDA=0` forces CPU.

### Experimental Vulkan backend (`--features vulkan`)

- Self-contained Vulkan 1.0 compute implementation of the same full-context encoder with GLSL 450 shaders and a dynamically loaded Vulkan loader (no Vulkan headers or extra Rust crates).
- Packed-int8 dot-product path when `VK_KHR_shader_integer_dot_product`/`GL_EXT_integer_dot_product` is available, with a scalar fallback.
- Tiled quantized/f32 GEMMs, fused depthwise conv + swoosh + quantization, cached per-size buffers, precreated pipelines, batched descriptor sets, and reduced uploads/copies.
- `cuda` takes precedence if both features are enabled. See [`VULKAN.md`](VULKAN.md) for limitations.

### Performance snapshot

Benchmark on the local machine: **CPU** AMD Ryzen 7 7700 (8 cores / 16 threads), pinned to CPUs 0–7 with 8 tinyasr threads; **GPU** NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`), driver 595.112.07, CUDA 13.0. Model `en-es-it-pt`, language `en`, `beam=4`. Each backend/audio pair ran in a fresh process and the same loaded model was transcribed 5 times; numbers below are the warm mean of runs 2–5 (model load excluded, audio decode included).

| Backend | 49:07 audio (2947.007 s) | RTF / × realtime | Speedup vs CPU | 1:56:53 audio (7013.040 s) | RTF / × realtime | Speedup vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| **CPU** (Ryzen 7 7700, 8 threads) | 16.780 s | 0.00569 / 175.6× | 1.00× | 33.231 s | 0.00474 / 211.0× | 1.00× |
| **CUDA** (RTX 5060 Ti 16 GB) | **3.175 s** | **0.00108 / 928.1×** | **5.28×** | **7.060 s** | **0.00101 / 993.4×** | **4.71×** |
| **Vulkan** (RTX 5060 Ti 16 GB, experimental) | 6.649 s | 0.00226 / 443.2× | 2.52× | 11.511 s | 0.00164 / 609.2× | 2.89× |

- **CUDA is fastest:** 5.28× / 4.71× faster than CPU on the 49:07 / 1:56:53 recordings.
- **Vulkan is second:** 2.52× / 2.89× faster than CPU, reaching 48% / 61% of CUDA's throughput.
- **Combined workload** (9960.047 s / 2:46:00 total audio): CPU 50.011 s (RTF 0.00502, 199.2× realtime), CUDA 10.235 s (RTF 0.00103, 973.1×, 4.89× vs CPU), Vulkan 18.160 s (RTF 0.00182, 548.5×, 2.75× vs CPU).
- **Stable and deterministic:** repeats are byte-identical within each backend; cross-backend normalized WER vs CPU is 0.51–1.36%. Model load time is ~0.06 s (CPU), ~0.30 s (Vulkan), and ~0.35 s (CUDA).

Upstream mobile/WASM results: ~48× realtime on a Samsung Galaxy Z Fold7, ~155× realtime on an Apple M5 Pro (4 threads), and ~65× realtime single-threaded WASM with relaxed SIMD. Detailed kernel notes, validation, and older benchmarks are in [`CUDA.md`](CUDA.md) and [`VULKAN.md`](VULKAN.md).

## Installation

### Requirements

- **Rust:** 1.85+ (edition 2024). Root crate has zero third-party Rust dependencies.
- **Python:** 3.12+; `tinyasr-gpu` depends on `av>=14` and `platformdirs>=4`. A local `ffmpeg` is used when available.
- **CUDA (optional):** NVIDIA GPU compute capability 8.0+, CUDA toolkit (`nvcc`, `libcudart`), compatible driver, ~1 GiB free VRAM. Blackwell (`sm_100`/`sm_120`) needs CUDA 12.8+.
- **Vulkan (optional):** 64-bit platform with Vulkan 1.0 loader/driver (MoltenVK on macOS), C++17 compiler, and `glslangValidator`/`glslang`.

### 1. Prepare model files

`models/` contains gzipped files; the library consumes uncompressed bytes/files. The Python package downloads and verifies models automatically. For local use:

```bash
mkdir -p ~/tinyasr-models
gunzip -c models/en-fa.tzf.gz > ~/tinyasr-models/en-fa.tzf
gunzip -c models/silero_vad.onnx.gz > ~/tinyasr-models/silero_vad.onnx
# Optional:
gunzip -c models/tinylid.bin.gz > ~/tinyasr-models/tinylid.bin
gunzip -c models/tinypar.tpar.gz > ~/tinyasr-models/tinypar.tpar
```

Audio is mono `f32` at 16 kHz in `[-1, 1]`. Each recognition takes exactly one language code from the loaded model (`Models::langs()`, `tinyasr_lang()`, `model.languages`); use `tinylid` to detect it.

### 2. Build the Rust/C library

```bash
# CPU-only
cargo build --release --features c-api
# -> target/release/libtinyasr.a / libtinyasr.so
# -> headers: include/tinyasr.h, include/tinylid.h

# CUDA (auto-detects nvcc and GPU architecture)
cargo build --release --features "c-api cuda"

# Experimental Vulkan
cargo build --release --features vulkan
```

CUDA overrides: `TINYASR_CUDA_ARCH=native|sm_XX`, `TINYASR_CUDA_ARCHS=sm_80,sm_86,...` (portable fatbin), `TINYASR_NVCC`, `CUDA_HOME`, `TINYASR_CUDA_STATIC=1`. Vulkan overrides: `TINYASR_GLSLANG`, `TINYASR_VULKAN_CXX`. See [`CUDA.md`](CUDA.md) and [`VULKAN.md`](VULKAN.md).

### 3. Install the Python package

```bash
# Prebuilt wheels
pip install tinyasr-gpu
pip install "tinyasr-gpu[cu12]"      # CUDA 12 backend (Linux x86_64)
pip install "tinyasr-gpu[cu13]"      # CUDA 13 backend (Linux x86_64, newer driver)

# From a source checkout (auto-detects GPU + CUDA toolkit)
pip install .
TINYASR_BUILD_CUDA=0 pip install .   # force CPU-only
TINYASR_BUILD_CUDA=1 pip install .   # force CUDA

# Development install
uvx maturin develop --release
uvx maturin develop --release --features cuda
```

The CUDA extras install prebuilt backend wheels with static `libcudart` and a portable fatbin covering `sm_80`–`sm_120`, so users only need an NVIDIA driver. At runtime `tinyasr_gpu` selects the newest installed CUDA backend (`TINYASR_CUDA_VARIANT=cpu|cu12|cu13` overrides it). The release workflow builds and publishes all three distributions via tag pushes; version consistency is checked with `python scripts/check_python_versions.py`.

The older ctypes binding in `python_binding/` remains available for the separate `tinyasr` PyPI wrapper via `scripts/install_python_backend.sh`.

## Quickstart

### Python

```python
from tinyasr_gpu import Model

model = Model("en-fa", threads=2)          # downloads/verifies model + VAD, or pass local paths
print(model.languages, model.cuda_active)

result = model.transcribe("lecture.mp3", language="en")
print(result.text)
for word in result.words:
    print(word.start, word.end, word.text)

with model.stream(language="en") as stream:
    for event in stream.push(pcm_s16le):   # raw 16 kHz mono s16le, <= 1 s per push
        print(event)                        # Partial / Commit
    for event in stream.finish():
        print(event)
```

CLI:

```bash
tinyasr-gpu models
tinyasr-gpu doctor                                    # backend, toolkit, driver/GPU status
tinyasr-gpu transcribe lecture.mp3 --model en-fa --language en --json
tinyasr-gpu stream --model en-fa --language en < audio.pcm
```

### Rust

```rust
use tinyasr::{DEFAULT_BEAM, Models, Transcription};

let mut models = Models::load_file("model.tzf", "silero_vad.onnx")?;
models.set_threads(2);
models.set_para_file(Some(std::path::Path::new("tinypar.tpar")))?;

let mut t = Transcription::new(&models, "en", DEFAULT_BEAM)?;
t.push(&pcm);                                            // 16 kHz mono f32
t.finish();
for words in &mut t {
    for w in words {
        println!("{} [{:.2}-{:.2}]", w.text, w.start, w.end);
    }
}
```

Use `Session::new(&models, "en", Options::default())` for live audio, `Models::load(Files { asr, vad })` for byte buffers, and `tinyasr::lid::Model::detect` for language detection. See the crate docs in `src/lib.rs`.

### C

Link `libtinyasr.a`/`.so`, include `include/tinyasr.h` (and `include/tinylid.h` for language ID), and use `tinyasr_load_file`, `tinyasr_session_new` / `tinyasr_session_push` / `tinyasr_session_finish` (live), or `tinyasr_file_new` / `tinyasr_file_push` / `tinyasr_file_finish` / `tinyasr_file_next` (files). Results are UTF-8 JSON owned by the object. `tinyasr_set_threads` sets CPU parallelism.

## Verify

```bash
# Rust CPU test suite
cargo test --release --features c-api

# GPU correctness (prints a skip if the model is absent; requires maxdiff < 1e-2)
TINYASR_TEST_MODEL=$HOME/tinyasr-models/en-fa.tzf \
  cargo test --release --features cuda gpu_matches_cpu -- --nocapture
# use --features vulkan for the Vulkan backend

# Python tests
python -m unittest discover -s tests -v
TINYASR_TEST_MODEL=/path/model.tzf TINYASR_TEST_VAD=/path/silero_vad.onnx \
TINYASR_TEST_AUDIO=/path/audio.wav TINYASR_TEST_LANGUAGE=en \
  python -m unittest discover -s tests -v
```

## Common environment variables

| Variable | Effect |
|---|---|
| `TINYASR_CUDA=0` | Force CPU path (runtime and Python build) |
| `TINYASR_CUDA_DEBUG=1` / `TINYASR_CUDA_PROFILE=1` | CUDA errors / per-encode timings |
| `TINYASR_CUDA_VARIANT=cpu\|cu12\|cu13` | Force Python backend |
| `TINYASR_CACHE_DIR` / `TINYASR_MODELS_BASE_URL` | Python model cache / download mirror |
| `TINYASR_PROFILE=1` | Coarse CPU phase timers |
| `TINYASR_VULKAN=0`, `TINYASR_VULKAN_DEVICE`, `TINYASR_VULKAN_DEBUG=1`, `TINYASR_VULKAN_DOT=0` | Vulkan runtime controls |
| `TINYASR_BUILD_CUDA=auto\|0\|1`, `TINYASR_NVCC`, `TINYASR_CUDA_ARCH`, `TINYASR_CUDA_ARCHS`, `TINYASR_CUDA_STATIC` | Build-time CUDA controls |
| `TINYASR_TEST_MODEL`, `TINYASR_TEST_VAD`, `TINYLID_MODEL` | Model paths for tests |

## Documentation

- [`CUDA.md`](CUDA.md) — CUDA kernels, async pipeline, performance, validation.
- [`VULKAN.md`](VULKAN.md) — experimental Vulkan backend details and limitations.
- `include/tinyasr.h`, `include/tinylid.h` — C API contracts.
- `src/lib.rs` — Rust API docs and examples.
- `python/tinyasr_gpu/` — Python package, CLI, model manifest.

## WebAssembly

`web/build.sh` builds `web/tinyasr.wasm`, `tinyasr-relaxed.wasm`, `tinyasr-mt.wasm`, and `tinyasr-mt-relaxed.wasm` (SIMD128 / Relaxed SIMD, single- and multi-threaded). Multi-threaded builds require nightly Rust with `rust-src` and `-Z build-std`; see the script for details.

## License

Apache License 2.0 (see `LICENSE`), including the model files. Models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0); VAD uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT); the Uzbek model was trained with [kotib.ai](https://kotib.ai/).
