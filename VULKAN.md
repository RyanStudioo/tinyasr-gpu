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
- `TINYASR_VULKAN_DOT=0` disables the optional packed-int8 dot-product path and forces the scalar Vulkan 1.0 fallback.
- `TINYASR_VULKAN_PROFILE=1` prints host dispatch/recording timings and, where timestamp queries are supported, per-shader/per-shape GPU timings when an encoder is freed.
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

- Numerics: matches the CUDA contract (compared to CPU within `maxdiff < 1e-2`:
  `0.007033` at the default `t=256` test on NVIDIA RTX 5060 Ti, `0.006606` on
  llvmpipe, `0.008710` on AMD RADV; `T=64` runs pass with `0.006360` /
  `0.006692`; `T=45` with `0.006513`). The tiled GEMMs keep per-output
  sequential k-order accumulation and exact i32 dot products with the same
  group-folding / rounding order as the CUDA kernels. Packed dot-product and
  scalar fallback produce identical results (`TINYASR_VULKAN_DOT=0` verified).
- Weight/activation layout: 4-bit weights upload packed as two codes per byte
  (kind 2), raw int8 as kind 1, both repacked once at upload into 32-wide k
  blocks `[k/32][n][16/32 bytes]` for contiguous tile loads. Quantized
  activations use packed int8 (four codes per uint32) in the matching
  `[k/32][m][8 words]` blocked layout produced by `quant_act`, `im2col_quant_c32`
  and all fused output-quantization epilogues.
- Quantized GEMM: optional `VK_KHR_shader_integer_dot_product` /
  `GL_EXT_integer_dot_product` path uses non-saturating `dotPacked4x8EXT`
  (`dp4a`) with blocked weight loads. Host selects a 64x64/4x4 tile for large
  grids, the 32x64/2x4 tile otherwise, and an 8x16 or 8x64 small-m kernel when
  the grid has <= 32 workgroups, increasing parallelism and trimming padding
  waste at short/streaming lengths. The scalar `gemm_quant` shader remains the
  fallback when the extension is absent or disabled.
- f32 GEMMs and attention: the 64x64 GEMMs use interleaved columns to remove
  shared-memory bank conflicts and `vec4` global loads where rows are 4-float
  aligned (`gemm_f32_ntv`/`gemm_f32_nnv`), with scalar-layout fallbacks for
  unaligned shapes. Attention value projections use a narrow 64x16 tile
  (`gemm_f32_nn16v32`, BK=32, `vec4` A loads), and attention queries longer
  than 2048 use a 256-thread cached-score softmax variant (`tk <= 4096`).
  Position correlation is specialized for the common `pd == 4` case; the
  128-thread cached path preserves the previous per-thread summation order.
- Fusions: `conv_dw_swoosh_fused` fuses gate computation, depthwise causal/chunk
  conv and swoosh from `z` directly (kernel <= 32), uses shared-memory gated
  tiles, and emits the next linear's blocked quantized activations/scales
  directly (the old gate_pad + conv path remains for larger kernels). BiasNorm
  can also emit the next layer's blocked quantized activations; layers within a
  stack and the first layer after embedding reuse this instead of re-quantizing
  the layer input. Direct quantization epilogues remain on the GEMMs, and the
  two quantized scratch pairs are ping-ponged to avoid aliasing.
- Host/runtime: pipelines are precreated at encoder creation (model load) to
  remove the first-encode compile stall; per-encode buffers are cached by size
  class; feature and per-stack positional-encoding uploads are batched into one
  staging copy/barrier; redundant downsampled-stack original copies and
  stack-boundary output copies are skipped; descriptor sets are allocated in
  batches and only used bindings written; one fence is reused. Devices with
  non-coherent host-visible memory are flushed/invalidated on staging and
  output reads, and arena/upload offsets honor
  `minStorageBufferOffsetAlignment`. `convnext_dw` caches input rows in
  registers, and `quant_act` specialises the common `g=64` path.
- Measured on NVIDIA RTX 5060 Ti (release build, encoder widths t=10/62/498/1248
  for input t=45/256/2000/5000): warm repeated encode best/avg ~5.2/6.5 ms
  (T=45), ~5.9/7.1 ms (T=256), ~12.7/14.1 ms (T=2000), ~28.6/30.5 ms (T=5000).
  First encode after model load is ~21-24 ms at T=45/256, ~30 ms at T=2000 and
  ~53 ms at T=5000 (first-use device buffer allocation/GPU warmup; shader
  compilation is no longer included). The 60-second transcription benchmark runs
  in ~0.14-0.16 s (~385-423x RTF, up from ~0.22 s); the full 7013-second audio
  benchmark runs in ~20 s (~342-347x RTF) with identical word output. RADV (Raphael
  iGPU) completes 60 seconds in ~0.73 s (~82x RTF); llvmpipe and RADV pass the
  T=64/T=256 correctness tests. Per-encode dispatch count is ~443 (from ~524
  before this round).
- Remaining portability caveats: the single 12-binding storage-buffer set
  layout and existing 256-invocation shaders rely on desktop GPU limits above
  the Vulkan 1.0 guaranteed minimums (4 storage-buffer bindings per stage, 128
  invocations per workgroup); large grids for very long audio still use 1D
  dispatch; long-input 32-bit offset limits and the storage-buffer range limit
  for very long attention matrices are unchanged. The optional int-dot path
  requires a device extension and otherwise falls back to scalar code; building
  the embedded dot shaders requires a glslang with `GL_EXT_integer_dot_product`
  support (glslang 16.2 tested). Quantized model layers must use k and group
  multiples of 32 (the CPU kernels also allow group 16). Subgroup reductions and
  cooperative-matrix/tensor-core paths are not implemented yet. Storage-buffer
  slice offsets are validated against `minStorageBufferOffsetAlignment`.
- Only core Vulkan 1.0 compute is used (with the optional integer-dot device
  extension); on macOS the loader must be MoltenVK (bundled in the app/wheel).
  Only 64-bit platforms are supported (handle layout in `tinyasr_vk_min.h`).
- `cuda` takes precedence if both features are enabled; `cuda_built()` /
  `vulkan_built()` report what was compiled (the latter is new in this branch).
