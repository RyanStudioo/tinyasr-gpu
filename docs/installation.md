# Installation

## Requirements

- **Rust:** 1.85+ (edition 2024). The root crate has no third-party Rust dependencies and supports `no_std` + `alloc` without the default `std` feature.
- **C/C++:** a C11/C++17 toolchain for the `c-api` feature and headers in `include/`.
- **Python:** 3.12+; `tinyasr-gpu` depends on `av>=14` and `platformdirs>=4`. A local `ffmpeg` executable is used when available.
- **CUDA (optional):** NVIDIA GPU with compute capability 8.0+, CUDA toolkit (`nvcc`, `libcudart`), a compatible driver, and ~1 GiB free VRAM. Blackwell (`sm_100`/`sm_120`) requires CUDA 12.8+.
- **Vulkan (optional, experimental):** a 64-bit platform with a Vulkan 1.0 loader/driver (MoltenVK on macOS), a C++17 compiler, and `glslangValidator`/`glslang`.
- **WebAssembly (optional):** `wasm32-unknown-unknown`; multi-threaded builds also need nightly Rust with `rust-src`.

## 1. Prepare model files

Files in `models/` are gzip-compressed. The Rust/C/Python APIs take uncompressed bytes or files; the Python package downloads and verifies models automatically.

```bash
mkdir -p ~/tinyasr-models
gunzip -c models/en-fa.tzf.gz > ~/tinyasr-models/en-fa.tzf
gunzip -c models/silero_vad.onnx.gz > ~/tinyasr-models/silero_vad.onnx
# Optional:
gunzip -c models/tinylid.bin.gz > ~/tinyasr-models/tinylid.bin      # spoken language ID
gunzip -c models/tinypar.tpar.gz > ~/tinyasr-models/tinypar.tpar    # paragraph formatting
```

Audio is mono `f32` at 16 kHz in `[-1, 1]`. A model may cover several languages; each recognition takes **exactly one** language code from the loaded model. Use `tinylid` to pick it automatically.

## 2. Build the Rust/C library

### CPU-only

```bash
cargo build --release --features c-api
# Produces target/release/libtinyasr.a / libtinyasr.so
# Headers: include/tinyasr.h and include/tinylid.h
```

Rust users can depend on the crate with default features and omit `c-api`.

### CUDA

```bash
cargo build --release --features "c-api cuda"
```

`build.rs` automatically finds a compatible `nvcc` and the visible GPU architecture. Overrides:

```bash
export TINYASR_CUDA_ARCH=native          # or sm_80 / sm_86 / sm_87 / sm_89 / sm_90 / sm_100 / sm_120
# or a portable multi-architecture fatbin:
export TINYASR_CUDA_ARCHS=sm_80,sm_86,sm_87,sm_89,sm_90,sm_100,sm_120
export TINYASR_NVCC=/path/to/nvcc
export TINYASR_CUDA_STATIC=1             # link libcudart_static
```

See [Backends](backends.md) for GPU requirements and behavior.

### Experimental Vulkan

```bash
cargo build --release --features vulkan
```

Set `TINYASR_GLSLANG=/path/to/glslang` or `TINYASR_VULKAN_CXX=/path/to/c++` if the tools are not found automatically.

## 3. Install the Python package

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

CUDA extras install prebuilt backend wheels with static `libcudart` and a portable fatbin covering `sm_80`–`sm_120`, so users only need an NVIDIA driver. At runtime `tinyasr_gpu` selects the newest installed CUDA backend; override with `TINYASR_CUDA_VARIANT=cpu|cu12|cu13`.

See [Python package](python.md) for details, or [Models](models.md) for the model list.

## Install the docs locally (optional)

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

Then open http://127.0.0.1:8000.
