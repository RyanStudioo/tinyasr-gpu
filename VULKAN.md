# Experimental Vulkan backend

Branch: `experimental/vulkan-backend`.

This is a self-contained, opt-in Vulkan 1.0 compute implementation of the
Zipformer2 full-context encoder. It does not modify or import any CUDA source
(`cuda/**` and the existing `cuda` feature path are untouched).

## Build and test

Requirements: a C++17 compiler (`c++`/`g++`/`clang++`) and `glslangValidator`
(or `glslang`) from glslang-tools. Set `TINYASR_GLSLANG=/path/to/glslang` if it
is not on `PATH`. The Vulkan loader is loaded dynamically at runtime
(`libvulkan.so.1` on Linux, `vulkan-1.dll` on Windows, or `libMoltenVK.dylib`
on macOS); no Vulkan headers or third-party Rust crates are needed.

```bash
cargo build --release --features vulkan
TINYASR_TEST_MODEL=/path/to/model.tzf cargo test --release --features vulkan gpu_matches_cpu -- --nocapture
```

Optional environment variables:

- `TINYASR_VULKAN=0` disables the backend at model load (same role as `TINYASR_CUDA=0`).
- `TINYASR_VULKAN_DEVICE=<index|name substring>` selects a physical device.
- `TINYASR_VULKAN_DEBUG=1` prints init/encode failures.
- `TINYASR_GLSLANG=<path>`, `TINYASR_VULKAN_CXX=<path>` override build tools.

## Layout

- `vulkan/shaders/*.comp` + `common.glsl`: GLSL 450 compute shaders, one per
  encoder operation (f32/quantized GEMMs, int8 activation quantization, conv,
  attention softmax, depthwise conv, biasnorm, resampling, copies).
- `vulkan/tinyasr_vulkan.cpp`: host runtime (dynamic Vulkan loader, memory
  pools, arena, descriptor sets, pipeline cache, command recording) plus the
  encoder orchestration mirroring the CUDA host.
- `vulkan/tinyasr_vk_min.h`: minimal hand-written Vulkan 1.0 declarations.
- `vulkan/tinyasr_vulkan.h`: C ABI (`tinyasr_vulkan_*`), same descriptor shapes
  as the CUDA ABI.
- `src/vulkan.rs`: Rust FFI wrapper mirroring `src/cuda.rs`; `src/lib.rs`
  aliases it as `gpu` when the `vulkan` feature is enabled without `cuda`.
- `build.rs`: `build_vulkan()` compiles shaders with glslang to SPIR-V, embeds
  them in a generated header, and compiles the C++ host with the system compiler.

## Experiment notes / limitations

- Numerics: matches the CUDA contract (compared to CPU within `maxdiff < 1e-2`
  on the default `t=256` test; observed `maxdiff=0.0070` on NVIDIA RTX 5060 Ti
  vs CUDA's `0.0092`, `0.0087` on AMD RADV iGPU, `0.0066` on llvmpipe).
- Performance: GEMM shaders are simple per-output-element loops (no tiling /
  shared-memory blocking yet) and quantized weights are expanded to int32 in
  device memory (4x the int8 size) to avoid packed-byte decoding. Correctness
  first; expect a later tiled/UBO version to be much faster.
- The quantized GEMM uses exact i32 dot products and the same group-folding /
  rounding order as the CUDA kernels.
- Only core Vulkan 1.0 compute is used; on macOS the loader must be MoltenVK
  (bundled in the app/wheel). Only 64-bit platforms are supported (handle
  layout in `tinyasr_vk_min.h`).
- `cuda` takes precedence if both features are enabled; `cuda_built()` /
  `vulkan_built()` report what was compiled (the latter is new in this branch).
