# tinyasr-gpu

**tinyasr** is a lightweight on-device speech recognition library and collection of quantized INT4 Zipformer models. It delivers multilingual ASR in ~29–38 MiB per model with no third-party Rust dependencies, running on mobile, desktop, server, and browser (WebAssembly).

This repository is the GPU-enabled fork of [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). It adds:

- An optional **CUDA** backend for the Zipformer2 full-context encoder.
- An experimental **Vulkan** compute backend.
- The packaged Python API/CLI **`tinyasr-gpu`** with optional prebuilt CUDA backend wheels.
- The original Rust library, C API, models, and WebAssembly demo.

## Documentation

- [Installation](installation.md) — requirements, model files, Rust/C builds, Python packages.
- [Quickstart](quickstart.md) — Python, CLI, Rust, and C examples.
- [Backends and optimizations](backends.md) — CPU SIMD, CUDA/Vulkan kernels, pipeline optimizations, and benchmark results.
- [Python package](python.md) — `tinyasr-gpu` distributions, CLI, model cache, diagnostics.
- [Models](models.md) — model catalog, sizes, language coverage, auxiliary assets.
- [API](api.md) — Rust and C interfaces, language identification, context biasing.
- [Configuration](configuration.md) — runtime, build, and test environment variables.
- [Development](development.md) — repository layout, tests, bit-exact invariants, WebAssembly and release builds.

## Highlights

- **Small models:** 38 recognizers covering 75 languages and script variants.
- **Streaming + full context:** live sessions with partial text and end-of-turn detection, plus chunked file transcription with constant ~2–3 MiB audio RAM.
- **Ready output:** punctuation, capitalization, word timestamps, `tinypar` paragraph formatting, Silero VAD v5/v6, and context biasing.
- **Language ID:** `tinylid` (78 languages + `other`, ~4 MiB) with optional VAD speech filtering.
- **Portable:** CPU kernels for ARM, x86-64, and WASM; optional CUDA/Vulkan full-context encoder with CPU fallback; `no_std` + `alloc` support.

**Links:** [Live web demo](https://dkaraush.github.io/tinyasr/web/) · [Hugging Face models](https://huggingface.co/TelegramMessenger/TinyASR) · [Full WER/CER benchmark](https://dkaraush.github.io/tinyasr/benchmark.html) · [Source on GitHub](https://github.com/RyanStudioo/tinyasr-gpu)
