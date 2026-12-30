# AGENTS.md

## Repo layout and constraints

- Root crate `tinyasr` is Rust 2024 (Rust 1.85+) with **zero third-party Rust dependencies** (keep it that way; only `bindings/python` adds PyO3). Features: default `std`, `c-api` (gates the C ABI), `cuda` (GPU backend, requires `std`).
- Core Rust in `src/`: `lib.rs` public API; `model.rs` + `kernels.rs` Zipformer2 encoder and CPU SIMD kernels; `zapformer.rs`; `file.rs` recorded-audio decoding; `session.rs` live streaming; `vad.rs`, `fbank.rs`, `text.rs`, `tinypar.rs`, `context.rs`; `lid/` tinylid language ID; `cuda.rs` + `cuda/tinyasr_gpu.cu` optional GPU full-context encoder; `ffi.rs` and `lid/ffi.rs` C ABIs.
- `include/tinyasr.h` / `include/tinylid.h` are the C contracts for `src/ffi.rs` / `src/lid/ffi.rs`; keep declaration and implementation in sync.
- Root `#![deny(unsafe_code)]`: unsafe is allowed only via module/function-local `#[allow(unsafe_code)]` for SIMD/FFI/CUDA. `bindings/python` uses `#![forbid(unsafe_code)]`.
- CUDA math lives in `cuda/tinyasr_gpu.cu`; `src/cuda.rs` only marshals model weights/buffers and computes positional encodings. `build.rs` compiles the `.cu` with `nvcc` and archives it with `ar`; it parses `CUDA_HOME`, `TINYASR_NVCC`/`TINYASR_CUDA_ARCH`, plus `TINYASR_CUDA_ARCHS`/`TINYASR_CUDA_STATIC`.
- Python distribution `tinyasr-gpu` (`import tinyasr_gpu`): PyO3 `abi3-py312` extension in `bindings/python/` over `tinyasr`, high-level package/CLI in `python/tinyasr_gpu/`, built via maturin (`pyproject.toml`). File decoding uses local `ffmpeg` if available, else PyAV (`av`). Optional prebuilt CUDA backend distributions `tinyasr-gpu-cu12` / `tinyasr-gpu-cu13` live in `variants/cu12/` and `variants/cu13/` (PyO3 modules `_native_cuda12` / `_native_cuda13`, enabled by `tinyasr-gpu[cu12]` / `[cu13]` extras). `_backend.py` selects the newest installed CUDA module or `_native` (override with `TINYASR_CUDA_VARIANT=cpu|cu12|cu13`); `_cuda_info.py` powers `cuda_info()` and `tinyasr-gpu doctor`. `.github/workflows/release.yml` builds base wheels/sdist and variant wheels and publishes via PyPI trusted publishing; `scripts/check_python_versions.py` keeps the three distribution versions in sync.
- Python release versioning: all three distributions (`tinyasr-gpu`, `tinyasr-gpu-cu12`, `tinyasr-gpu-cu13`) share one version, checked by `scripts/check_python_versions.py`. `0.1.0` is still the unreleased initial version—nothing has been published to PyPI yet—so keep `0.1.0` and retag/re-run when fixing an unpublished release; bump the version only after a release has actually been published.
- `python_binding/` + `scripts/install_python_backend.sh` are the **legacy ctypes binding** for a separate `tinyasr` PyPI wrapper. The script copies `libtinyasr.so` and the ctypes `_native.py`/`_audio.py` into that package and disables its `_native.abi3.so`; do not confuse it with `tinyasr_gpu`.
- `web/build.sh` builds four committed wasm artifacts in `web/` from `web/wasm/`; single-thread builds need `wasm32-unknown-unknown`, multithread builds additionally need nightly `-Z build-std` with `rust-src`.
- `models/*.gz` are compressed assets. The Rust library takes uncompressed bytes/files; the Python package downloads/verifies/decompresses using `python/tinyasr_gpu/models.json` (size + SHA-256, commit-pinned `base_url`—update it and the manifest when models change).
- Root `Cargo.lock` is gitignored; only `bindings/python/Cargo.lock` is tracked.

## Build

CPU (C library + headers):
```bash
cargo build --release --features c-api
```

CUDA (auto-detects GPU arch and a compatible `nvcc` via `nvidia-smi`/`nvcc --list-gpu-arch`):
```bash
cargo build --release --features "c-api cuda"
```
- `build.rs` auto-discovers `nvcc` (newest compatible; `TINYASR_NVCC` pins the executable, `CUDA_HOME`/`CUDA_PATH` are searched alongside `PATH` and `/usr/local/cuda*`), targets visible GPU(s), and builds a portable fatbin (`sm_80+` + PTX) when no GPU is visible. Kernels require compute capability 8.0+. Explicit `TINYASR_CUDA_ARCH`/`TINYASR_CUDA_ARCHS` still override detection. Use `TINYASR_CUDA_STATIC=1` for self-contained wheels/binaries. Debug with `TINYASR_CUDA_DEBUG=1`; force CPU with `TINYASR_CUDA=0`. See `README.md` §4–7 and `CUDA.md`.

Python extension/wheel (PEP 517 backend `_tinyasr_build.py` auto-detects CUDA on install; `TINYASR_BUILD_CUDA=0|1` overrides):
```bash
uvx maturin develop --release                  # CPU
pip install .                                  # auto: CPU or CUDA for this machine
uvx maturin develop --release --features cuda  # explicit CUDA build
uvx maturin build --release --out dist         # add --features cuda for CUDA wheel
```

## Tests and invariants

- Rust tests are inline `#[cfg(test)]` modules in `src/`. Run `cargo test --release --features c-api` (the C-ABI JSON test requires `c-api`). For GPU: `TINYASR_TEST_MODEL=/abs/model.tzf cargo test --release --features cuda gpu_matches_cpu -- --nocapture`.
- Model-dependent Rust tests silently pass when their file is missing—a skip is not coverage. Env vars: `TINYASR_TEST_MODEL` (uncompressed `.tzf`, `gpu_matches_cpu`), `TINYASR_TEST_VAD` (`vad_tests::chunks_match_single`), `TINYLID_MODEL` (`lid::parallel_tests::parallel_matches_serial`).
- Python smoke/integration tests: install the extension (`maturin develop` or wheel), then `python -m unittest discover -s tests -v`. Integration cases run only with `TINYASR_TEST_MODEL` (plus optional `TINYASR_TEST_VAD`, `TINYASR_TEST_AUDIO`, `TINYASR_TEST_LANGUAGE`, `TINYASR_TEST_CUDA=0`); the test file skips entirely if `tinyasr_gpu` is not installed.
- Bit-exactness is a contract on the CPU path: outputs must match across thread counts and SIMD levels, and batched VAD/LID must match single/streaming execution bit-for-bit (`threads_same_bits`, `x86_levels_same_bits`, `x86_int_same_bits`, `exp_same_bits`, `chunks_match_single`, `parallel_matches_serial`). Do not casually change accumulation order or FMA behavior. CUDA is compared to CPU only within `maxdiff < 1e-2`.
- Kernel-path overrides for tests: `TINYASR_KERNEL=f32|scalar|neon|dot|i8mm`, `TINYASR_X86=sse2|avx|avx2`, `TINYASR_INT8`, `TINYASR_QF_F32=1` (disables QuantF fast path).
