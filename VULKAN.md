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
- `TINYASR_VULKAN_PROFILE=1` prints host-side dispatch/recording timings when an encoder is freed.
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
  vs CUDA's `0.0092`, `0.0067` on AMD RADV iGPU, `0.0064` on llvmpipe).
  The tiled GEMMs keep per-output sequential k-order accumulation and exact i32
  dot products with the same group-folding / rounding order as the CUDA kernels.
- Layout and bandwidth: 4-bit quantized weights are uploaded packed
  (two codes per byte, kind 2; raw int8, kind 1) instead of being expanded to
  int32 (4-8x less device memory and weight traffic). Quantized activations are
  packed as int8 (four codes per uint32), halving scratch size and GEMM traffic.
- Compute: f32 GEMMs use 64x64 shared-memory tiles (BK=16) with 4x4 register
  blocking; the quantized GEMM uses a 32x64 tile (BK=32) with exact int32
  accumulation/folding and packed weight/activation decoding. `quant_act`
  processes two groups per 32-thread workgroup and caches g=64 values in
  registers; attention softmax caches scores in registers for `tk <= 2048`;
  biasnorm caches rows in registers for `d <= 512`; gate/pad and depthwise
  convolution use 2D grids.
- Dispatch reduction: the main GEMMs can fuse the next linear's activation
  quantization into their epilogue (enabled when the producer output width is
  a multiple of 64 and the next linear has group 64). This eliminates ~190 of
  the ~710 dispatches per encode on the bundled model while keeping the packed
  codes/scales bit-identical to a separate `quant_act` pass. The two quantized
  scratch pairs are ping-ponged so producer/consumer reads and writes never
  alias. `attn.in_proj` and `ff1.inp` share one quantization of the layer input.
- Host/runtime: per-encode device buffers are cached by size class and reused
  (no per-encode `vkCreateBuffer`/`vkDestroyBuffer`); descriptor sets are
  allocated in batches and only the used bindings are written; pipelines are
  cached; one fence is reused with `vkResetFences`; redundant output copies for
  stacks whose next stack changes width are skipped.
- Measured on NVIDIA RTX 5060 Ti (release build): repeated full-context encode
  best improved from baseline to ~10.0 ms (T=45), ~11.3 ms (T=256),
  ~23.7 ms (T=2000), ~65 ms (T=5000); a 60-second transcription benchmark went
  from ~0.37 s to ~0.22 s (~270x RTF); the full 7013-second audio benchmark
  runs in ~28 s (~248x RTF) with `maxdiff` unchanged on the t=256 test and on
  llvmpipe/RADV (`T=64` runs pass; RADV 60 s also runs cleanly). Host recording
  is ~1.6-2.7 ms; the rest is GPU execution/dispatch dependencies.
- Remaining portability caveats: the single 12-binding storage-buffer set
  layout and existing 256-invocation shaders rely on desktop GPU limits above
  the Vulkan 1.0 guaranteed minimums (4 storage-buffer bindings per stage, 128
  invocations per workgroup); large grids for very long audio still use 1D
  dispatch. Long-input 32-bit offset limits are unchanged from the original
  backend. These are candidates for a later portability-focused pass.
- Only core Vulkan 1.0 compute is used; on macOS the loader must be MoltenVK
  (bundled in the app/wheel). Only 64-bit platforms are supported (handle
  layout in `tinyasr_vk_min.h`).
- `cuda` takes precedence if both features are enabled; `cuda_built()` /
  `vulkan_built()` report what was compiled (the latter is new in this branch).
