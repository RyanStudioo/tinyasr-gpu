# tinyasr CUDA backend

Local CUDA selected for the build: **CUDA 13.0** (`/usr/local/cuda-13.0`, `nvcc 13.0.88`,
`-arch=sm_120`) for the local **RTX 5060 Ti (compute capability 12.0)**.  The 12.4 toolkit
in `/usr/bin/nvcc` cannot target Blackwell `sm_120`, so `build.rs` defaults to the CUDA 13.0
toolkit (`CUDA_HOME` / `TINYASR_NVCC` can override it).

## What was rewritten

`cuda/tinyasr_gpu.cu` implements the Zipformer2 full-context encoder on the GPU; `src/cuda.rs`
uploads the already-loaded model weights as opaque GPU descriptors and runs the pass.  The
The CPU kernels in `src/kernels.rs` remain as a fallback (`TINYASR_CUDA=0`) and include the
CPU optimizations below; the crate still builds without `--features cuda`.

Engine kernels (all custom CUDA, no BLAS/cuBLAS dependency):

- `k_quant_gemm`: quantized int4/int8-linears as INT8 matrix multiply on the Blackwell tensor
  cores (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`), 4-stage `cp.async.cg` pipeline
  (8 stages for narrow tiles), `ldmatrix` fragment loads, shared-memory preloaded transposed
  activation/weight scales, zero-C first-chunk MMA, adaptive BN tiles (16/32/64/128), and the
  same per-group int32 accumulate + sequential f32 scale fold as the CPU x86 VNNI path (bias
  added last, round-half-away-from-zero activation quantization in `k_quant_act`).
- `k_quant_act_fixed`: register-cached fixed-group activation quantization (G=32/64/128/288/384).
- `k_gemm_f32_nt` / `k_gemm_f32_nn` / `k_gemm_f32_nn16`: FP32 GEMMs for attention QK, values,
  nonlinear attention, front-end projections and self-attention with fused residual /
  activation epilogues; transposed shared-memory 64x64/64x32 fast paths, register-prefetch
  double buffering, vectorized loads, padded aligned attention row stride, and a 2-stage
  self-attention-nn16 kernel.
- `k_attn_pos_softmax_fast`: fused register-resident relative-position dot + softmax.
- `k_conv_dw_swoosh_fast`/`_fast2`, `k_convnext_dw` (one thread per `(t,c)`), `k_conv3_c0`
  direct front-end conv, fused `k_im2col_quant_c32` (im2col + activation quantization),
  fused `ff2.out` bypass-mid quantized epilogue, `k_gate_pad`, `k_biasnorm_bypass`,
  `k_biasnorm_lang`, `k_downsample`, `k_upsample_bypass`, `k_channel_convert`, `k_copy_2d`,
  and the small elementwise kernels.
- Weights are uploaded once at model load; activations stay on device for the whole encoder
  pass (only fbank features in, encoder frames out).  Quant scratch buffers are carved from the
  preallocated arena, features/positional encodings use pinned async H2D staging, and
  positional-encoding buffers are deduplicated across stacks. Kernel launches are fused where
  possible (residual adds, swoosh activations, bypass-mid, BiasNorm+bypass).

End-to-end performance work:
- **Asynchronous GPU/CPU pipeline** (`src/file.rs`, `src/model.rs`, `src/cuda.rs`,
  `cuda/tinyasr_gpu.cu`): `tinyasr_gpu_encode_begin` launches kernels and records an event;
  `tinyasr_gpu_ready`/`_end` poll and copy results. While a GPU encode is in flight (EOU
  probes or final pieces), the file transcription advances VAD on buffered audio and overlaps
  CPU search/head work; next EOU probes and next-piece encodes are speculatively launched
  while the CPU evaluates the current head/search. Silence-skipping is canonicalized to the
  0.5 s push grid so output is independent of async read-ahead.
- **Captured CUDA graph replay** (`cuda/tinyasr_gpu.cu`), mirroring the Vulkan backend's
  command-graph cache: the first encode for a `(t, lang)` captures all kernel and H2D-copy
  launches into a `cudaGraphExec_t`; repeats on the dedicated stream replay it while
  refreshing only the pinned feature/positional-encoding staging bytes. `TINYASR_CUDA_GRAPH=0`
  disables it. On the RTX 5060 Ti this removes ~3-5% of warm encode time at T=45/256 and
  ~1-2% at T=2000/5000 (443 launches -> 1 graph launch).
- **Long-context cached attention softmax** (`k_attn_pos_softmax_fast256`), ported from the
  Vulkan 256-thread cached path for `2048 < tk <= 4096` and using warp-shuffle reductions:
  register-caches each row's scores instead of re-reading/writing the score matrix.
- **CPU decode/VAD/fbank optimizations** (`src/kernels.rs`, `src/model.rs`, `src/vad.rs`,
  `src/fbank.rs`, `src/pool.rs`, `src/par.rs`): AVX-512 `top_k` and 4-way unrolled
  `log_sum_exp`, SIMD beam-rnnt candidate selection + vectorized LSE, speculative batched
  greedy decoding, branch-free decoder prep / buffer recycling, fixed-size decoder context ring,
  vectorized `Quant` small-m path, AVX2 8-frame batched FFT VAD and fbank, precomputed
  STFT twiddles/bit-reversal, tap-major VAD conv weights, parallel FMA matvecs, SSE2
  `dec_conv_g4`, and smaller parallel row-block granularity (8 rows).
- **Delayed end-of-turn checks**: same head input when triggered; default
  `TINYASR_EOU_QUIET=24` frames (was 20), which skips more failed pause probes with unchanged
  transcript text (3 word end timestamps shift slightly; set `TINYASR_EOU_QUIET=20` for
  byte-identical timestamps to the earlier output).
- Python binding (`python_binding/_native.py`, `_audio.py`): ctypes wrapper for the C API and
  ffmpeg-pipe decoding; chunks are batched to 0.5 s (`TINYASR_BATCH_BYTES`).
- CUDA-accelerated full-context encoder is used by `Model.transcribe` / `Model::full` /
  `encode_full`; streaming falls back to the CPU path.

## Build and run

```bash
# CUDA build + Python binding install into the active venv
tinyasr/scripts/install_python_backend.sh .venv/bin/python
# 8-core benchmark
taskset -c 0-7 .venv/bin/python src/main.py
```

Rust-only:
```bash
cd tinyasr
cargo build --release --features "c-api cuda"   # libtinyasr.so / .a
cargo test  --release --features cuda gpu_matches_cpu -- --nocapture
TINYASR_TEST_MODEL=/path/to/model.tzf cargo test --release --features cuda gpu_matches_cpu -- --nocapture
```

Useful env vars: `TINYASR_CUDA=0` force CPU; `TINYASR_CUDA_GRAPH=0` disable captured graph
replay; `TINYASR_PROFILE=1` coarse phase timers; `TINYASR_EOU_QUIET`/`TINYASR_BATCH_BYTES`
tuning; `TINYASR_QF_F32=1` disable the int8 QuantF few-row fast path; `TINYASR_CUDA_DEBUG=1`
CUDA init/encode errors.

## Validation

`cargo test --release --features cuda gpu_matches_cpu -- --nocapture` compares the CUDA
encoder output against the CPU encoder on a deterministic feature tensor (relative mean
error ~8e-4 / max ~9e-3; integer group dots match exactly, remaining drift is f32 order /
ULP differences amplified by int8 activation quantization).  Silero batched VAD matches
single-chunk VAD bit-for-bit (`cargo test ... vad_tests::chunks_match_single`), and the
optimized CPU paths are bit-identical across thread counts / SIMD levels
(`threads_same_bits`, `x86_levels_same_bits`).  The full 49-minute transcript has 4292 words
with 0 token-WER against the original CUDA baseline; `TINYASR_EOU_QUIET=20` reproduces the
baseline JSON byte-for-byte (default `TINYASR_EOU_QUIET=24` matches all text, with three word
end timestamps shifted by 0.04-0.16 s near 1860 s).

Measured on the local 8-core Ryzen 7 7700 + RTX 5060 Ti (49:07 audio, beam=4, CUDA 13.0):

| path | transcribe time | RTF |
|---|---|---|
| CPU baseline (14 threads, original test.md) | 37.03 s | 0.0126 |
| CPU baseline, 8 threads pinned (`taskset -c 0-7`) | 33.74 s | 0.0115 |
| CUDA encoder + optimized CPU search/VAD, 8 threads pinned (first pass) | 7.93 s | 0.0027 |
| CUDA kernel rewrite + CPU SIMD search/VAD/fbank + async/speculative pipeline, 8 threads pinned (`src/main.py`) | 3.86 s | 0.0013 |
| Same, profile sample (overlapped) | GPU encode timer 1.03 s, search 0.91 s, VAD 0.52 s, head 0.22 s, fbank 0.08 s | |
