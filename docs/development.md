# Development

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Core Rust library: public API (`lib.rs`), model loading (`model.rs`), SIMD kernels (`kernels.rs`), live sessions (`session.rs`), file transcription (`file.rs`), VAD (`vad.rs`), fbank (`fbank.rs`), text (`text.rs`), `tinypar` (`tinypar.rs`), context biasing (`context.rs`), language ID (`lid/`), CUDA/Vulkan FFI (`cuda.rs`, `vulkan.rs`), C ABI (`ffi.rs`, `lid/ffi.rs`). |
| `include/` | C API headers: `tinyasr.h`, `tinylid.h`. |
| `cuda/` | CUDA kernels (`tinyasr_gpu.cu`). |
| `vulkan/` | Experimental Vulkan host + GLSL compute shaders. |
| `bindings/python/` | PyO3 extension (`tinyasr_gpu._native` and CUDA variants). |
| `python/tinyasr_gpu/` | Python package, model manifest, audio decoding, diagnostics, CLI. |
| `python_binding/` | Legacy ctypes binding for the separate `tinyasr` package. |
| `web/` | Browser demo and committed wasm artifacts; rebuild with `web/build.sh`. |
| `variants/cu12/`, `variants/cu13/` | CUDA variant wheel packaging projects. |
| `models/` | Gzipped model assets. |
| `tests/` | Python smoke and integration tests. |
| `scripts/` | Legacy backend installer and version consistency check. |
| `CUDA.md`, `VULKAN.md` | GPU backend design notes, benchmarks, and validation. |
| `docs/` | This documentation site. |

## Cargo features

| Feature | Effect |
|---|---|
| `std` (default) | Standard library support, filesystem helpers, threading pools, GPU backends |
| `c-api` | C ABI (`src/ffi.rs`, `src/lid/ffi.rs`). No-op for pure Rust builds. |
| `cuda` | CUDA full-context encoder (requires `std`) |
| `vulkan` | Experimental Vulkan full-context encoder (requires `std`) |

The root crate has zero third-party Rust dependencies. `bindings/python` adds PyO3. Root unsafe code is gated behind module/function-local `#[allow(unsafe_code)]` for SIMD/FFI/GPU; `bindings/python` uses `#![forbid(unsafe_code)]`.

## Tests and invariants

```bash
# Full Rust suite (C ABI test requires c-api)
cargo test --release --features c-api

# GPU correctness against CPU reference (skips if TINYASR_TEST_MODEL is missing)
TINYASR_TEST_MODEL=/abs/model.tzf cargo test --release --features cuda gpu_matches_cpu -- --nocapture
TINYASR_TEST_MODEL=/abs/model.tzf cargo test --release --features vulkan gpu_matches_cpu -- --nocapture

# Python tests after building/installing the package
python -m unittest discover -s tests -v
```

- CPU outputs are **bit-exact** across thread counts and SIMD levels; batched VAD/LID must match single/streaming execution bit-for-bit (`threads_same_bits`, `x86_levels_same_bits`, `x86_int_same_bits`, `exp_same_bits`, `chunks_match_single`, `parallel_matches_serial`). Do not casually change accumulation order or FMA behavior.
- GPU output is compared to CPU within `maxdiff < 1e-2`.
- Tests that need model files silently skip when those files are missing; a skip is not coverage. Set `TINYASR_TEST_MODEL`, `TINYASR_TEST_VAD`, `TINYLID_MODEL`, `TINYASR_TEST_AUDIO`, `TINYASR_TEST_LANGUAGE` as needed.

## WebAssembly

`web/build.sh` produces four committed artifacts in `web/` from `web/wasm/`:

- `tinyasr.wasm` — single-thread SIMD128.
- `tinyasr-relaxed.wasm` — single-thread SIMD128 + Relaxed SIMD.
- `tinyasr-mt.wasm` — multi-threaded with atomics/shared memory imported from the page.
- `tinyasr-mt-relaxed.wasm` — multi-threaded + Relaxed SIMD.

Single-thread builds require `wasm32-unknown-unknown`; multi-thread builds require nightly Rust with `-Z build-std` and `rust-src`. The page selects relaxed SIMD and multi-threading when supported and runs recognition + `tinylid` in workers.

## Python releases

All three distributions (`tinyasr-gpu`, `tinyasr-gpu-cu12`, `tinyasr-gpu-cu13`) share one version. `.github/workflows/release.yml` builds the base wheels, variant wheels, and sdist on `v*` tag pushes, validates wheel backend selection, and publishes via PyPI trusted publishing. Keep versions in sync; `python scripts/check_python_versions.py --expected v0.1.0` checks them.

`pyproject.toml` excludes `models/**`, so wheels don't bundle model files; models are downloaded and SHA-256 verified from the pinned base URL in `python/tinyasr_gpu/models.json` at runtime.
