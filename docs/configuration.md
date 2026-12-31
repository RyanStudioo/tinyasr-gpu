# Configuration

## Runtime

| Variable | Effect |
|---|---|
| `TINYASR_CUDA=0` | Force CPU path (even in CUDA builds); also disables CUDA in Python source builds |
| `TINYASR_CUDA_DEBUG=1` | Print CUDA init/upload/encode errors to stderr |
| `TINYASR_CUDA_PROFILE=1` | Print per-encode GPU phase timings |
| `TINYASR_PROFILE=1` | Print coarse phase timers (`gpu_encode`, `cpu_encode`, `fbank`, `search`, `vad`, …) when models are freed |
| `TINYASR_CUDA_VARIANT` | Python backend override: `cpu`, `cu12`, or `cu13` |
| `TINYASR_CACHE_DIR` | Python model cache directory |
| `TINYASR_MODELS_BASE_URL` | Override the base URL for Python model downloads |
| `TINYASR_VULKAN=0` | Disable the Vulkan backend at model load |
| `TINYASR_VULKAN_DEVICE` | Select a Vulkan physical device by index or name substring |
| `TINYASR_VULKAN_DEBUG=1` | Print Vulkan init/encode failures |
| `TINYASR_VULKAN_DOT=0` | Disable the packed-int8 dot-product shader path (force scalar fallback) |
| `TINYASR_VULKAN_PROFILE=1` | Print Vulkan dispatch/GPU timings when an encoder is freed |
| `TINYASR_NATIVE_LIB` | Explicit `libtinyasr.so` path for the legacy ctypes binding |
| `TINYASR_BATCH_BYTES` | Chunk batching for the legacy ctypes binding (default 32000 = 0.5 s) |

For Vulkan device isolation: `VK_ICD_FILENAMES=/path/to/icd.json`.

## Build (CUDA / Python)

| Variable | Effect |
|---|---|
| `TINYASR_BUILD_CUDA` | Python installer override: `auto` (default), `0` CPU-only, `1` force CUDA |
| `TINYASR_CUDA` | Fallback build-time flag: `0` disables CUDA, `1` forces it |
| `TINYASR_NVCC` | Explicit path to `nvcc` |
| `CUDA_HOME` / `CUDA_PATH` | CUDA toolkit root |
| `TINYASR_CUDA_ARCH` | Single target passed to `nvcc -arch=` (e.g. `sm_89`, `native`); overrides auto-detection |
| `TINYASR_CUDA_ARCHS` | Comma-separated fatbin targets (e.g. `sm_80,sm_89,sm_120`); overrides auto-detection |
| `TINYASR_CUDA_STATIC` | `1` links `libcudart_static`; Python builds default to static |
| `TINYASR_NVIDIA_SMI` | `nvidia-smi` executable used for GPU auto-detection |
| `TINYASR_GLSLANG` | `glslangValidator` / `glslang` executable for Vulkan shaders |
| `TINYASR_VULKAN_CXX` | C++17 compiler for the Vulkan host runtime |

## Tests and diagnostics

| Variable | Effect |
|---|---|
| `TINYASR_TEST_MODEL` | Uncompressed `.tzf` for Rust GPU tests and Python integration tests |
| `TINYASR_TEST_VAD` | Silero VAD ONNX for VAD chunk tests / Python integration tests |
| `TINYASR_TEST_AUDIO`, `TINYASR_TEST_LANGUAGE`, `TINYASR_TEST_CUDA` | Python integration transcription inputs and CUDA override |
| `TINYLID_MODEL` | `tinylid.bin` for `lid::parallel_tests::parallel_matches_serial` |
| `TINYASR_TEST_T`, `TINYASR_TEST_REPS` | Feature length and repetitions for the ignored `gpu_profile_one` test |
| `TINYASR_EOU_QUIET` | Delay end-of-turn checks by N frames (default 24; 20 reproduces older timestamps) |
| `TINYASR_KERNEL` | Force CPU integer kernel: `f32`, `scalar`, `neon`, `dot`, `i8mm` |
| `TINYASR_X86` | Cap x86 SIMD level for tests: `sse2`, `avx`, `avx2` |
| `TINYASR_INT8` | Force x86 integer path (`scalar` or `0`) for tests |
| `TINYASR_QF_F32=1` | Disable the int8 QuantF few-row fast path |
| `TINYASR_LAG` | Transcript stabilization lag override (developer tuning) |
| `TINYASR_NOTRIM` | Disable transcript whitespace trimming (developer diagnostic) |
