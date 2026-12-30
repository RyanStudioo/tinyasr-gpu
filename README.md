# tinyasr

**tinyasr** is a lightweight speech recognition library and collection of quantized INT4 Zipformer models bringing competitive, multilingual ASR accuracy at a tiny download size (~30–38 MiB per model) for 75 languages to every device — mobile, desktop, and browser (WebAssembly). 
This repository aims to add CUDA implementation for Nvidia GPU Acceleration, and is bundled with a python wrapper for easy integration.

**Live Web Demo**: https://dkaraush.github.io/tinyasr/web/

**HuggingFace**: https://huggingface.co/TelegramMessenger/TinyASR

**Full Benchmark**: https://dkaraush.github.io/tinyasr/benchmark.html

<img src="benchmark.svg" width="1160">

### Features

- **Tiny download & memory footprint**: ~30–38 MiB gzipped models covering 75 languages and script variants, taking around 120 MiB in RAM.
- **Fast on-device inference**: ~48× realtime on Samsung Galaxy Z Fold7, ~155× realtime on Apple Silicon (M5 Pro, 4 threads), ~65× realtime on single-threaded WebAssembly (M5 Pro, relaxed SIMD; ~90×+ with 4 threads in Chrome) in full-context second-pass mode (`beam=4`).
- **Streaming + second pass**: live streaming with real-time updates for the open sentence, plus a higher-accuracy chunked full-context pass over finished recordings with constant ~2–3 MiB audio RAM.
- **Ready-to-use output**: punctuation, capitalization, word timestamps, automatic paragraph splitting for long text (>300 chars via 700 KB `tinypar`), built-in Silero VAD, and end-of-turn detection.
- **Spoken language identification**: `tinylid` (78 languages, 4-bit Whisper-tiny encoder, ~4 MiB) is part of the library, with its own C API (`include/tinylid.h`), and hears only the speech Silero VAD finds (`tinylid_set_vad`, `tinylid_speech`): music, noise and silence are left out.
- **Portable & zero dependencies**: multi-threaded Rust library with SIMD kernels for ARM (`i8mm`, `dotprod`, NEON), x86_64 (AVX-512 VNNI, AVX-VNNI, AVX2, AVX), and WebAssembly (SIMD128, Relaxed SIMD).

### Setup Guide

**CPU builds** work on every supported platform (x86_64, aarch64, WebAssembly) with no GPU or CUDA dependencies. **CUDA** is optional and accelerates the Zipformer2 full-context encoder (file transcription, live re-decodes, end-of-turn probes); the streaming pass, VAD, fbank, tinylid, text processing and beam search stay on the CPU, and Zapformer models always use the CPU.

#### 1. Requirements

- Rust 1.85+ (`cargo`, `rustc`; edition 2024). The crate has no third-party dependencies.
- For CUDA:
  - NVIDIA GPU with compute capability **8.0+ (Ampere or newer)**. Turing (`sm_75`) and older are not supported by the CUDA kernels (they use inline PTX requiring `sm_80`); use the CPU build on those GPUs.
  - CUDA toolkit with `nvcc` and the CUDA runtime (`libcudart`) — no cuBLAS/cuDNN needed — plus a driver that supports that toolkit (`nvidia-smi`'s "CUDA Version" must be ≥ your toolkit version).
  - ~0.9–1 GiB free VRAM: the backend allocates a fixed 768 MiB device arena, uploads expanded int8 weights (~60–100 MiB), and uses a 16 MiB pinned host buffer.
- For the Python package `tinyasr-cuda`: Rust 1.85+ and `pip install .` (PEP 517 backend auto-detects CPU vs CUDA; see **Python Library** below).
- For the legacy `tinyasr` ctypes wrapper: the `tinyasr` Python package installed in a virtual environment; `scripts/install_python_backend.sh` replaces its `_native` extension with the ctypes binding from `python_binding/`.

#### 2. Decompress the models

Files in `models/` are gzip-compressed; the library takes uncompressed bytes or files. Decompress at least one recognizer (`.tzf`) and the VAD model:

```bash
mkdir -p ~/tinyasr-models
gunzip -c models/en-fa.tzf.gz > ~/tinyasr-models/en-fa.tzf
gunzip -c models/silero_vad.onnx.gz > ~/tinyasr-models/silero_vad.onnx
# optional:
gunzip -c models/tinylid.bin.gz > ~/tinyasr-models/tinylid.bin      # spoken language identification
gunzip -c models/tinypar.tpar.gz > ~/tinyasr-models/tinypar.tpar    # paragraph / line-break formatting
```

Audio is mono `f32` at 16 kHz in `[-1, 1]`. One `.tzf` model can cover one or more languages; the loaded model lists its language codes (`Models::langs()` in Rust, `tinyasr_lang_count`/`tinyasr_lang` in C). Each recognition takes **exactly one** of those codes (for example `"en"` or `"fa"` for `en-fa.tzf`). To pick it automatically, use `tinylid` (`lid::Model::detect` in Rust, `tinylid_detect` in C).

#### 3. Build: CPU only (default)

```bash
cargo build --release --features c-api
# C/C++ library: target/release/libtinyasr.a (and .so)
# headers: include/tinyasr.h and include/tinylid.h
```

Rust users can depend on the crate with default features and omit `c-api`. WebAssembly builds come from `web/build.sh` (CPU only).

#### 4. Build with CUDA (optional)

Check the GPU's compute capability and driver:

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
```

| Compute capability | Target | Typical GPUs |
|---|---|---|
| 8.0 | `sm_80` | A100, A30 |
| 8.6 | `sm_86` | RTX 30xx, A10, A40, RTX A6000 |
| 8.7 | `sm_87` | Jetson Orin |
| 8.9 | `sm_89` | RTX 40xx, L4, L40 |
| 9.0 | `sm_90` | H100, H200 |
| 10.0 | `sm_100` | B200, GB200 |
| 12.0 | `sm_120` | RTX 50xx, RTX PRO Blackwell |
| ≤ 7.5 | — | CPU build only |

Toolkit notes: CUDA 11.8+/12.x target `sm_80`–`sm_90`; `sm_100`/`sm_120` (Blackwell) require CUDA 12.8+.

**Automatic detection is now the default.** `build.rs` inspects the machine and picks the right target automatically:

```bash
cargo build --release --features "c-api cuda"
```

- It finds a usable `nvcc` (from `TINYASR_NVCC`, `CUDA_HOME`/`CUDA_PATH`, `PATH`, and common install locations such as `/usr/local/cuda*`), preferring a toolkit new enough for the detected GPU. You no longer need to hard-code `CUDA_HOME=/usr/local/cuda-13.0`.
- It queries `nvidia-smi` for the compute capability of the visible GPU(s) and compiles for those architectures (`-gencode=arch=compute_XX,code=sm_XX`). On a machine without a visible GPU (CI/container), it builds a portable fatbin covering supported generations (`sm_80,sm_86,sm_87,sm_89,sm_90,sm_100,sm_120` filtered by the toolkit) plus forward-compatible PTX.
- If a toolkit is too old for the detected GPU, the build fails with a clear message (for example, `sm_120` requires CUDA 12.8+; CUDA 13.0 recommended).
- The selected plan is printed as a Cargo warning, e.g. `tinyasr: CUDA build: nvcc 13.0 (...), detected GPU archs = sm_120`.

Explicit overrides still work:

```bash
export TINYASR_CUDA_ARCH=native         # or sm_80 / sm_86 / sm_87 / sm_89 / sm_90 / sm_100 / sm_120
# or build a fatbin for multiple GPU generations:
export TINYASR_CUDA_ARCHS=sm_80,sm_86,sm_87,sm_89,sm_90,sm_100,sm_120
# optional: export TINYASR_NVCC=/path/to/nvcc, TINYASR_CUDA_STATIC=1
cargo build --release --features "c-api cuda"
```

- `TINYASR_CUDA_ARCH=native` (CUDA 11.5+) compiles for the GPU(s) present on the build machine.
- `TINYASR_CUDA_ARCHS` emits one `-gencode` per entry (`sm_XX` or `compute_XX`) and does not need a GPU at build time.
- `TINYASR_NVIDIA_SMI=/path/to/nvidia-smi` overrides GPU detection.
- Set `TINYASR_CUDA_STATIC=1` to link `libcudart_static` instead of dynamic `libcudart` (and drop the CUDA rpath), producing a self-contained binary/wheel that only needs the host NVIDIA driver at runtime.
- With dynamic linking, at runtime the NVIDIA driver and `libcudart` are needed (the rpath is baked from the detected toolkit library directory; `nvcc` is build-time only).
- The CUDA backend requires the `std` feature, is Unix-oriented (the build script uses `ar`, rpath), uses the current CUDA device (GPU 0 by default) on the default stream, and assumes GPU encodes on one `Models` instance are serialized by the caller (avoid concurrent GPU transcriptions sharing the same instance).
- If CUDA initialization, weight upload or an encode fails, the library falls back to the CPU path. Set `TINYASR_CUDA=0` to force CPU. See `CUDA.md` for developer notes and benchmarks.

#### 5. Verify the CUDA backend

```bash
TINYASR_TEST_MODEL=$HOME/tinyasr-models/en-fa.tzf \
  cargo test --release --features cuda gpu_matches_cpu -- --nocapture
```

The test compares the GPU encoder against the CPU reference on a deterministic feature tensor and prints `test model::cuda_tests::gpu_matches_cpu ... ok` with `maxdiff` below `1e-2`. Set `TINYASR_CUDA_DEBUG=1` to see why initialization or encoding failed. If the model path is wrong the test prints a skip message and passes without exercising the GPU.

#### 6. Use the library

- **Rust:** `Models::load(Files { asr, vad })` or `Models::load_file(...)`, then `Session::new(&models, "en", Options::default())` for live audio or `Transcription::new(&models, "en", DEFAULT_BEAM)` for recorded files. See the crate-level docs in `src/lib.rs`.
- **C/C++:** link `target/release/libtinyasr.a` (or `.so`) and include `include/tinyasr.h` (plus `include/tinylid.h` for language ID). Typical calls: `tinyasr_load_file`, `tinyasr_session_new(m, "en", NULL, 0, 0, err, sizeof err)`, `tinyasr_session_push` (returns JSON events) and `tinyasr_session_finish`. CPU threading: `tinyasr_set_threads(m, n)`.
- **Python wrapper:** the install script builds with CUDA and replaces the package's `_native` extension with the ctypes binding:

  ```bash
  scripts/install_python_backend.sh .venv/bin/python
  ```

  The script now auto-detects the GPU/toolkit and builds with CUDA only when supported; set `TINYASR_BUILD_CUDA=0` for CPU-only or `TINYASR_NVCC`/`CUDA_HOME` to pick a toolkit explicitly.

  For a CPU-only Python install:

  ```bash
  cargo build --release --features c-api
  SP="$(.venv/bin/python -c 'import pathlib, tinyasr; print(pathlib.Path(tinyasr.__file__).resolve().parent)')"
  cp target/release/libtinyasr.so "$SP/"
  cp python_binding/_native.py python_binding/_audio.py "$SP/"
  if [ -f "$SP/_native.abi3.so" ]; then mv "$SP/_native.abi3.so" "$SP/_native.abi3.so.disabled"; fi
  ```

  The ctypes binding finds `libtinyasr.so` next to itself; alternatively point `TINYASR_NATIVE_LIB` at the built shared library.

#### 7. Runtime options and troubleshooting

| Environment variable | Effect |
|---|---|
| `TINYASR_CUDA=0` | Force the CPU path (even in CUDA builds); also disables CUDA during automatic Python builds |
| `TINYASR_BUILD_CUDA` | Build-time Python installer override: `auto` (default), `0` CPU-only, `1` force CUDA (portable fatbin if no GPU is visible) |
| `TINYASR_CUDA_DEBUG=1` | Print CUDA init / upload / encode errors to stderr |
| `TINYASR_NVIDIA_SMI` | Override the `nvidia-smi` executable used for GPU auto-detection |
| `TINYASR_PROFILE=1` | Print coarse phase timers (`gpu_encode`, `cpu_encode`, …) when models are freed |
| `TINYASR_CUDA_PROFILE=1` | Print per-encode GPU phase timings |
| `TINYASR_NATIVE_LIB` | Explicit path to `libtinyasr.so` for the legacy ctypes Python binding |
| `TINYASR_TEST_MODEL` | `.tzf` path used by `gpu_matches_cpu` |
| `TINYASR_CUDA_ARCH` | Single target passed to `nvcc -arch=` (e.g. `sm_89`, `native`); overrides auto-detection |
| `TINYASR_CUDA_ARCHS` | Comma-separated CUDA arches for a fatbin build (e.g. `sm_80,sm_89,sm_120`); overrides auto-detection |
| `TINYASR_NVCC` | Explicit path to `nvcc`; overrides toolkit discovery |
| `TINYASR_CUDA_STATIC` | `1` links `libcudart_static` (self-contained binary/wheel); Python builds default to `1` |

| Problem | Fix |
|---|---|
| `CUDA feature enabled but no usable nvcc found` | Install the CUDA toolkit, or set `CUDA_HOME` / `TINYASR_NVCC` to its location |
| `no installed nvcc supports the requested CUDA architecture(s)` | Upgrade the toolkit (CUDA 12.8+ for Blackwell `sm_120`, CUDA 13.0 recommended) or pass the matching `TINYASR_CUDA_ARCH` |
| `nvcc` fails with PTX / target-architecture errors | Target is below `sm_80`; use an Ampere+ GPU or the CPU-only build |
| `nvcc` crashes with "Segmentation fault" | Compiler temp space ran out (e.g. `/tmp` on a full tmpfs); point `TMPDIR` at a disk with free space |
| Test prints "skipping gpu encoder test" | `TINYASR_TEST_MODEL` is unset or the file is missing (use an uncompressed `.tzf`) |
| `CUDA encoder did not initialize` | GPU init/upload failed: check `TINYASR_CUDA_DEBUG=1`, driver version, and free VRAM (~1 GiB) |
| Build/run succeeds but `gpu_encode` is unused | Arch mismatch (wheel/binary built for another GPU; rebuild or use `TINYASR_CUDA_ARCH=native`), `TINYASR_CUDA=0`, a Zapformer model, or a pre-Ampere GPU |
| Python: `libtinyasr.so not found` | Copy the library into the package as shown or set `TINYASR_NATIVE_LIB` |

### Python Library

The repository builds a PyO3 + maturin Python package family: the base `tinyasr-cuda` distribution (import name `tinyasr_cuda`, CPU extension `_native`) plus optional prebuilt CUDA backend distributions `tinyasr-cuda-cu12` and `tinyasr-cuda-cu13` (extensions `_native_cuda12` / `_native_cuda13`):

- PyO3 extension in `bindings/python/` over the Rust API, built with maturin (`pyproject.toml` for the base wheel, `variants/cu12/` and `variants/cu13/` for the CUDA variants).
- High-level package in `python/tinyasr_cuda/`: `Model`, `Stream`, `Result`, `Word`, `Partial`, `Commit`, model download/cache (`_models.py`, `models.json`), audio decoding (`_audio.py` using ffmpeg or PyAV), backend selection (`_backend.py`), diagnostics (`_cuda_info.py`), and a CLI.
- Models are downloaded from the pinned URLs in `python/tinyasr_cuda/models.json`, verified by size + SHA-256, and cached (default under the platform user cache directory). Local `.tzf`/`.tzf.gz` and `.onnx`/`.onnx.gz` files can be passed instead; `offline=True` disables downloads.
- `Model(..., cuda=True)` uses the CUDA full-context encoder when the selected backend was built with `--features cuda` and a supported GPU is present (`Ampere+`, ~1 GiB free VRAM); otherwise it falls back to CPU (`model.cuda_active` reports which path is active). `cuda=False` and `TINYASR_CUDA=0` force CPU.

**Installing from PyPI (prebuilt wheels):**

```bash
pip install tinyasr-cuda                    # CPU-only base wheel (small)
pip install "tinyasr-cuda[cu12]"            # + CUDA 12 backend (built with CUDA 12.8)
pip install "tinyasr-cuda[cu13]"            # + CUDA 13 backend (built with CUDA 13.0)
```

The CUDA extras only install prebuilt Linux x86_64 wheels (the environment markers skip them
elsewhere); users never need the CUDA toolkit, only a compatible NVIDIA driver. Each variant
wheel embeds a static `libcudart` and a portable fatbin (`sm_80` through `sm_120` plus PTX
`compute_80`), so one wheel covers all Ampere-or-newer GPUs. The `cu13` build requires a
newer driver (CUDA 13 / r580+); `cu12` works with CUDA 12-era drivers. At runtime
`tinyasr_cuda` selects the newest installed CUDA backend automatically (or use
`TINYASR_CUDA_VARIANT=cpu|cu12|cu13` to force one):

```bash
tinyasr-cuda doctor          # selected backend, build toolkit/archs, driver/GPU status
tinyasr-cuda doctor --json
```

`doctor` reports the selected module, whether the wheel was built with CUDA, the toolkit and
fatbin architectures, driver CUDA capability, each GPU's compute capability, and whether
CUDA is usable or the CPU fallback will be used. `tinyasr_cuda.cuda_info()` returns the same
information as a dictionary.

**Local / source installs (no prebuilt extras):** `pip install .` / `uv build` run a small PEP 517 detection backend (`_tinyasr_build.py`) before calling maturin to build the base `_native` extension:

- On a machine with an NVIDIA GPU (`compute capability >= 8.0`) and a compatible `nvcc`, it automatically enables the `cuda` feature, targets the detected GPU(s), and links `libcudart_static` so the resulting wheel only needs the host driver.
- On a machine without a supported GPU/toolkit (or on macOS) it builds the CPU-only wheel automatically.
- It prints the decision, e.g. `[tinyasr] CUDA build: enabled (GPU: sm_120; nvcc 13.0 at /usr/local/cuda-13.0/bin/nvcc; archs: sm_120)`.

```bash
pip install .                     # auto: CPU or CUDA matching this machine
TINYASR_BUILD_CUDA=0 pip install .  # force CPU-only wheel
```

Build locally with maturin directly (still supported; direct `maturin` builds CPU unless `--features cuda` is passed, and `build.rs` then auto-detects the CUDA target):

```bash
uvx maturin build --release --out dist                        # CPU wheel
uvx maturin build --release --features cuda --out dist        # CUDA wheel for detected GPU/toolkit
```

Build a portable multi-arch CUDA wheel without a GPU at build time (CI/release):

```bash
TINYASR_BUILD_CUDA=1 \
TINYASR_CUDA_ARCHS=sm_80,sm_86,sm_87,sm_89,sm_90,sm_100,sm_120 \
TINYASR_CUDA_STATIC=1 \
uv build --wheel
# or with maturin:
CUDA_HOME=/path/to/cuda \
TINYASR_CUDA_ARCHS=sm_80,sm_86,sm_87,sm_89,sm_90,sm_100,sm_120 \
TINYASR_CUDA_STATIC=1 \
  uvx maturin build --release --features cuda --out dist
```

The `tinyasr-cuda-cu12` / `tinyasr-cuda-cu13` variant wheels are built from `variants/cu12/` and
`variants/cu13/` (their `pyproject.toml` sets the module name and Cargo feature; the same
`TINYASR_CUDA_*` environment variables select the toolkit and architectures). The GitHub Actions
`release.yml` workflow builds all base/variant wheels and the sdist on tag pushes, validates the
backend selection, and publishes via PyPI trusted publishing. Bump all three distribution versions
together; `python scripts/check_python_versions.py --expected v0.1.0` verifies they match.

For development, `uvx maturin develop --release` (or `--features cuda` with the CUDA env vars above) installs the extension into the active virtual environment. Install a built wheel with `pip install dist/tinyasr_cuda-*.whl`.

Build-time environment overrides: `TINYASR_BUILD_CUDA=auto|0|1`, `TINYASR_CUDA=0`, `TINYASR_NVCC`, `CUDA_HOME`/`CUDA_PATH`, `TINYASR_CUDA_ARCH`, `TINYASR_CUDA_ARCHS`, `TINYASR_CUDA_STATIC`, `TINYASR_NVIDIA_SMI`.

Python usage:

```python
from tinyasr_cuda import Model

model = Model("en-fa", threads=2)          # downloads/verifies model + VAD, or pass local paths
print(model.languages, model.cuda_active)
result = model.transcribe("lecture.mp3", language="en")
print(result.text)
for word in result.words:
    print(word.start, word.end, word.text)

with model.stream(language="en") as stream:
    for event in stream.push(pcm_s16le_bytes):   # raw 16 kHz mono s16le, <= 1 s per push
        print(event)                             # Partial / Commit
    for event in stream.finish():
        print(event)
```

CLI:

```bash
tinyasr-cuda models
tinyasr-cuda doctor
tinyasr-cuda transcribe lecture.mp3 --model en-fa --language en --json
tinyasr-cuda stream --model en-fa --language en < audio.pcm   # raw 16 kHz mono s16le on stdin
```

Useful package env vars: `TINYASR_CACHE_DIR` (model cache location), `TINYASR_MODELS_BASE_URL` (mirror base URL), `TINYASR_CUDA=0` (force CPU). `tests/test_python_api.py` has smoke tests (`python -m unittest discover -s tests -v`; set `TINYASR_TEST_MODEL`, `TINYASR_TEST_VAD`, `TINYASR_TEST_AUDIO`, `TINYASR_TEST_LANGUAGE` for integration tests). The older ctypes binding in `python_binding/` and `scripts/install_python_backend.sh` remain available for the existing `tinyasr` PyPI wrapper.

### Models

**Full Benchmark**: https://dkaraush.github.io/tinyasr/benchmark.html

<table>
  <thead>
    <tr>
      <th rowspan="2">Size</th>
      <th rowspan="2">Language</th>
      <th colspan="4">FLEURS (WER / CER)</th>
      <th colspan="4">Common Voice 17 (WER / CER)</th>
    </tr>
    <tr>
      <th>tinyasr</th>
      <th>MLKit</th>
      <th>Apple Speech</th>
      <th>Apple Dict</th>
      <th>tinyasr</th>
      <th>MLKit</th>
      <th>Apple Speech</th>
      <th>Apple Dict</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="3" align="right">31.9 MiB</td><td>English</td><td align="right">7.8 / 3.4</td><td align="right">11.6 / 5.6</td><td align="right"><b>7.4 / 3.2</b></td><td align="right">12.1 / 5.6</td><td align="right">13.5 / 6.6</td><td align="right">22.3 / 12.9</td><td align="right"><b>11.7 / 5.8</b></td><td align="right">20.4 / 11.7</td></tr>
    <tr><td>Russian</td><td align="right"><b>5.1 / 1.4</b></td><td align="right">11.6 / 3.4</td><td align="right">—</td><td align="right">10.8 / 3.0</td><td align="right"><b>7.6 / 2.1</b></td><td align="right">15.3 / 5.4</td><td align="right">—</td><td align="right">14.2 / 4.5</td></tr>
    <tr><td>Ukrainian</td><td align="right"><b>6.5 / 1.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">12.9 / 6.0</td><td align="right"><b>8.6 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">15.2 / 7.1</td></tr>
    <tr><td rowspan="2" align="right">35.5 MiB</td><td>Chinese (Simplified)</td><td align="right">10.0</td><td align="right">20.2</td><td align="right"><b>9.2</b></td><td align="right">11.7</td><td align="right">13.1</td><td align="right">26.0</td><td align="right"><b>12.2</b></td><td align="right">17.1</td></tr>
    <tr><td>Chinese (Traditional)</td><td align="right"><b>9.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">30.4 MiB</td><td>Hindi</td><td align="right"><b>10.4 / 3.9</b></td><td align="right">26.5 / 10.3</td><td align="right">26.1 / 10.0</td><td align="right">30.9 / 16.9</td><td align="right"><b>10.8 / 4.1</b></td><td align="right">28.2 / 11.7</td><td align="right">29.6 / 10.3</td><td align="right">32.7 / 16.3</td></tr>
    <tr><td>Urdu</td><td align="right"><b>13.1 / 4.6</b></td><td align="right">—</td><td align="right">92.1 / 37.7</td><td align="right">—</td><td align="right"><b>13.3 / 4.9</b></td><td align="right">—</td><td align="right">92.3 / 38.0</td><td align="right">—</td></tr>
    <tr><td>Marathi</td><td align="right"><b>18.2 / 5.5</b></td><td align="right">—</td><td align="right">38.1 / 11.3</td><td align="right">—</td><td align="right"><b>18.1 / 4.0</b></td><td align="right">—</td><td align="right">34.0 / 7.8</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">30.7 MiB</td><td>Spanish</td><td align="right">5.7 / 2.0</td><td align="right">7.4 / 2.9</td><td align="right"><b>4.9 / 1.9</b></td><td align="right">7.6 / 2.7</td><td align="right">8.9 / 3.3</td><td align="right">11.2 / 5.4</td><td align="right"><b>6.4 / 2.1</b></td><td align="right">11.7 / 5.1</td></tr>
    <tr><td>Portuguese</td><td align="right">6.5 / 2.2</td><td align="right">9.4 / 3.7</td><td align="right"><b>4.8 / 1.9</b></td><td align="right">8.0 / 3.2</td><td align="right">9.1 / 3.5</td><td align="right">11.8 / 5.5</td><td align="right"><b>5.7 / 2.0</b></td><td align="right">11.1 / 5.0</td></tr>
    <tr><td>Italian</td><td align="right">4.9 / 1.3</td><td align="right">7.3 / 2.3</td><td align="right"><b>4.2 / 1.4</b></td><td align="right">6.1 / 1.8</td><td align="right">7.5 / 2.3</td><td align="right">10.7 / 4.1</td><td align="right"><b>5.4 / 1.6</b></td><td align="right">9.6 / 3.2</td></tr>
    <tr><td align="right">29.8 MiB</td><td>Arabic</td><td align="right"><b>5.0 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">19.1 / 6.9</td><td align="right"><b>6.2 / 1.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">24.6 / 9.3</td></tr>
    <tr><td rowspan="2" align="right">30.8 MiB</td><td>French</td><td align="right">8.8 / 3.0</td><td align="right">19.2 / 8.7</td><td align="right"><b>7.1 / 2.5</b></td><td align="right">16.3 / 6.4</td><td align="right">13.6 / 5.0</td><td align="right">24.4 / 12.1</td><td align="right"><b>10.8 / 4.2</b></td><td align="right">20.4 / 9.6</td></tr>
    <tr><td>German</td><td align="right">7.7 / 2.1</td><td align="right">13.6 / 4.5</td><td align="right"><b>6.8 / 2.2</b></td><td align="right">13.7 / 4.1</td><td align="right">9.4 / 2.9</td><td align="right">15.9 / 6.7</td><td align="right"><b>7.5 / 2.2</b></td><td align="right">16.2 / 6.1</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Bengali</td><td align="right"><b>14.4 / 4.6</b></td><td align="right">—</td><td align="right">71.4 / 19.8</td><td align="right">—</td><td align="right"><b>9.9 / 2.6</b></td><td align="right">—</td><td align="right">69.3 / 19.1</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">29.9 MiB</td><td>Indonesian</td><td align="right"><b>5.9 / 1.9</b></td><td align="right">10.2 / 4.4</td><td align="right">—</td><td align="right">7.5 / 4.0</td><td align="right"><b>6.3 / 2.3</b></td><td align="right">9.9 / 4.9</td><td align="right">—</td><td align="right">8.2 / 4.0</td></tr>
    <tr><td>Malay</td><td align="right"><b>8.5 / 2.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">13.7 / 5.4</td><td align="right"><b>4.9 / 1.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">5.2 / 1.6</td></tr>
    <tr><td rowspan="3" align="right">37.0 MiB</td><td>Japanese (Kanji + Kana)</td><td align="right">7.7</td><td align="right">11.9</td><td align="right"><b>6.2</b></td><td align="right">9.5</td><td align="right">15.1</td><td align="right">19.8</td><td align="right"><b>14.6</b></td><td align="right">18.4</td></tr>
    <tr><td>Japanese (Hiragana)</td><td align="right"><b>5.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>16.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Japanese (Katakana)</td><td align="right"><b>5.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>16.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="4" align="right">37.0 MiB</td><td>Telugu</td><td align="right"><b>21.2 / 5.9</b></td><td align="right">—</td><td align="right">61.1 / 15.3</td><td align="right">—</td><td align="right"><b>36.3 / 7.7</b></td><td align="right">—</td><td align="right">65.9 / 13.7</td><td align="right">—</td></tr>
    <tr><td>Tamil</td><td align="right"><b>25.0 / 8.2</b></td><td align="right">—</td><td align="right">85.9 / 28.6</td><td align="right">—</td><td align="right"><b>28.6 / 4.8</b></td><td align="right">—</td><td align="right">83.6 / 23.1</td><td align="right">—</td></tr>
    <tr><td>Kannada</td><td align="right"><b>19.0 / 6.1</b></td><td align="right">—</td><td align="right">37.7 / 9.2</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Malayalam</td><td align="right"><b>18.7 / 5.7</b></td><td align="right">—</td><td align="right">83.0 / 20.6</td><td align="right">—</td><td align="right"><b>33.6 / 7.1</b></td><td align="right">—</td><td align="right">89.3 / 20.1</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">29.9 MiB</td><td>Turkish</td><td align="right"><b>7.5 / 2.1</b></td><td align="right">10.8 / 3.1</td><td align="right">—</td><td align="right">12.7 / 3.3</td><td align="right"><b>7.9 / 2.0</b></td><td align="right">11.7 / 3.4</td><td align="right">—</td><td align="right">14.6 / 4.8</td></tr>
    <tr><td>Azerbaijani</td><td align="right"><b>10.6 / 3.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>10.7 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">37.9 MiB</td><td>Cantonese</td><td align="right">11.1</td><td align="right">—</td><td align="right"><b>8.8</b></td><td align="right">10.1</td><td align="right"><b>6.8</b></td><td align="right">—</td><td align="right">9.5</td><td align="right">9.7</td></tr>
    <tr><td align="right">35.1 MiB</td><td>Vietnamese</td><td align="right"><b>6.8 / 4.0</b></td><td align="right">9.9 / 6.2</td><td align="right">—</td><td align="right">10.8 / 6.3</td><td align="right"><b>6.2 / 2.9</b></td><td align="right">13.2 / 7.7</td><td align="right">—</td><td align="right">7.7 / 4.5</td></tr>
    <tr><td align="right">36.0 MiB</td><td>Korean</td><td align="right">5.5</td><td align="right">8.2</td><td align="right"><b>5.3</b></td><td align="right">8.5</td><td align="right"><b>5.1</b></td><td align="right">11.9</td><td align="right">6.4</td><td align="right">15.9</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Persian</td><td align="right"><b>5.5 / 1.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>11.7 / 3.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="5" align="right">36.5 MiB</td><td>Punjabi</td><td align="right"><b>16.6 / 6.9</b></td><td align="right">—</td><td align="right">61.6 / 20.1</td><td align="right">—</td><td align="right"><b>17.0 / 5.8</b></td><td align="right">—</td><td align="right">55.7 / 16.7</td><td align="right">—</td></tr>
    <tr><td>Sinhala</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Gujarati</td><td align="right"><b>17.6 / 5.0</b></td><td align="right">—</td><td align="right">44.7 / 12.7</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Odia</td><td align="right"><b>19.7 / 4.7</b></td><td align="right">—</td><td align="right">50.6 / 14.6</td><td align="right">—</td><td align="right"><b>24.4 / 4.5</b></td><td align="right">—</td><td align="right">48.5 / 10.9</td><td align="right">—</td></tr>
    <tr><td>Assamese</td><td align="right"><b>19.5 / 5.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>16.5 / 4.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Thai</td><td align="right">8.7</td><td align="right">8.9</td><td align="right">—</td><td align="right"><b>8.3</b></td><td align="right">4.7</td><td align="right">4.8</td><td align="right">—</td><td align="right"><b>3.8</b></td></tr>
    <tr><td>Lao</td><td align="right"><b>15.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.0 MiB</td><td>Amharic</td><td align="right"><b>17.8 / 5.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>26.8 / 10.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Burmese</td><td align="right"><b>6.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">30.3 MiB</td><td>Polish</td><td align="right"><b>7.0 / 2.2</b></td><td align="right">11.9 / 4.6</td><td align="right">—</td><td align="right">12.8 / 6.5</td><td align="right"><b>6.0 / 1.6</b></td><td align="right">10.6 / 4.0</td><td align="right">—</td><td align="right">11.5 / 5.3</td></tr>
    <tr><td>Czech</td><td align="right"><b>7.5 / 2.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">15.0 / 7.2</td><td align="right"><b>5.3 / 1.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">11.6 / 6.0</td></tr>
    <tr><td>Slovak</td><td align="right"><b>5.6 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">11.9 / 5.9</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">32.6 MiB</td><td><a href="#uzbek-kotib">Uzbek (Latin)</a></td><td align="right"><b>10.1 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.6 / 1.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Uzbek (Mixed)</td><td align="right"><b>9.7</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Uzbek (Cyrillic)</td><td align="right"><b>10.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Romanian</td><td align="right"><b>10.9 / 3.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">17.8 / 12.0</td><td align="right"><b>9.7 / 2.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">11.5 / 4.4</td></tr>
    <tr><td>Albanian</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>12.8 / 3.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="7" align="right">36.5 MiB</td><td>Dutch</td><td align="right"><b>11.3 / 3.6</b></td><td align="right">14.6 / 6.2</td><td align="right">—</td><td align="right">16.9 / 6.6</td><td align="right">7.2 / 2.6</td><td align="right"><b>6.9 / 2.9</b></td><td align="right">—</td><td align="right">8.8 / 3.5</td></tr>
    <tr><td>Afrikaans</td><td align="right"><b>18.8 / 8.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>14.5 / 4.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Swedish</td><td align="right"><b>14.5 / 4.5</b></td><td align="right">18.5 / 6.5</td><td align="right">—</td><td align="right">17.7 / 6.1</td><td align="right"><b>12.4 / 5.1</b></td><td align="right">16.9 / 7.9</td><td align="right">—</td><td align="right">13.8 / 6.0</td></tr>
    <tr><td>Danish</td><td align="right"><b>16.8 / 8.2</b></td><td align="right">24.9 / 10.1</td><td align="right">—</td><td align="right">17.7 / 7.2</td><td align="right"><b>10.9 / 3.9</b></td><td align="right">20.4 / 9.2</td><td align="right">—</td><td align="right">13.9 / 5.0</td></tr>
    <tr><td>Norwegian (Bokmål)</td><td align="right">9.5 / 4.2</td><td align="right"><b>8.9 / 2.9</b></td><td align="right">—</td><td align="right">13.3 / 4.8</td><td align="right">20.4 / 10.3</td><td align="right"><b>18.2 / 9.9</b></td><td align="right">—</td><td align="right">26.6 / 15.4</td></tr>
    <tr><td>Norwegian (Nynorsk)</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>27.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Icelandic</td><td align="right"><b>10.8 / 4.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>13.6 / 3.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">28.7 MiB</td><td>Khmer</td><td align="right"><b>8.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">36.0 MiB</td><td>Kazakh</td><td align="right"><b>7.9 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>19.7 / 10.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Kyrgyz</td><td align="right"><b>10.4 / 4.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>12.6 / 8.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Kurdish (Kurmanji)</td><td align="right"><b>34.8 / 14.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>11.5 / 2.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Kurdish (Sorani)</td><td align="right"><b>27.8 / 7.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>26.7 / 7.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Greek</td><td align="right"><b>10.6 / 5.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">14.0 / 8.0</td><td align="right"><b>9.2 / 2.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">13.6 / 6.4</td></tr>
    <tr><td rowspan="3" align="right">36.0 MiB</td><td>Hungarian</td><td align="right"><b>13.6 / 3.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">21.8 / 13.0</td><td align="right"><b>11.4 / 2.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">15.2 / 7.0</td></tr>
    <tr><td>Finnish</td><td align="right"><b>9.1 / 2.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>9.3 / 1.7</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Estonian</td><td align="right"><b>9.7 / 2.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>15.9 / 3.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="7" align="right">35.1 MiB</td><td>Serbian (Cyrillic)</td><td align="right"><b>6.4 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.3 / 2.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Serbian (Latin)</td><td align="right"><b>6.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Bulgarian</td><td align="right"><b>9.2 / 2.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>9.7 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Croatian</td><td align="right"><b>8.7 / 2.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">21.5 / 11.2</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Slovenian</td><td align="right"><b>10.3 / 3.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.5 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Bosnian</td><td align="right"><b>8.2 / 2.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Macedonian</td><td align="right"><b>6.0 / 2.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.1 / 1.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.0 MiB</td><td>Tajik</td><td align="right"><b>11.8 / 5.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>7.1 / 3.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">36.0 MiB</td><td>Hebrew</td><td align="right"><b>20.3 / 9.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">35.0 / 15.5</td><td align="right"><b>16.9 / 5.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">35.8 / 20.1</td></tr>
    <tr><td align="right">35.1 MiB</td><td>Turkmen</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>14.9 / 3.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Armenian</td><td align="right"><b>13.5 / 3.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>13.7 / 3.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Georgian</td><td align="right"><b>13.2 / 3.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>8.6 / 1.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">36.0 MiB</td><td>Tatar</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.5 / 3.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Bashkir</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.3 / 2.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.0 MiB</td><td>Mongolian</td><td align="right"><b>11.9 / 4.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.1 MiB</td><td>Belarusian</td><td align="right"><b>10.6 / 4.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.7 / 1.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Lithuanian</td><td align="right"><b>12.1 / 5.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>7.6 / 1.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Latvian</td><td align="right"><b>6.8 / 1.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.2 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
  </tbody>
</table>

### License

tinyasr, including the model files in `models/`, is licensed under the [Apache License 2.0](LICENSE).

Models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), a corpus of Creative Commons-licensed YouTube audio; see the dataset card for per-source attribution. Voice activity detection uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).

### Attribution

<a id="uzbek-kotib"></a>
- The Uzbek model was trained in collaboration with [kotib.ai](https://kotib.ai/), which contributed to dataset collection and benchmarking.
