/* CUDA backend for tinyasr's Zipformer2 full-context encoder.
 * Compiled with CUDA 13.0 (sm_120).  All descriptors are plain C structs;
 * weights are uploaded and packed on the GPU at model load. */
#ifndef TINYASR_CUDA_H
#define TINYASR_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* kind = 0: f32 weights (wf: n x k), kind = 1: quantized int8/int4 weights
 * already expanded to int8 row-major (wq: n x k) with f32 group scales
 * (ws: n x (k/group)).  bias: n floats or NULL. */
typedef struct {
    int kind;
    int n;
    int k;
    int group;
    const int8_t* wq;
    const float* wf;
    const float* ws;
    const float* bias;
} GpuLinearDesc;

typedef struct {
    GpuLinearDesc c0;
    GpuLinearDesc c1;
    GpuLinearDesc c2;
    const float* dw_w;
    const float* dw_b;
    GpuLinearDesc pw1;
    GpuLinearDesc pw2;
    GpuLinearDesc out;
    const float* norm_bias;
    float norm_scale;
} GpuEmbedDesc;

typedef struct {
    GpuLinearDesc in_proj;
    GpuLinearDesc pos;
    int heads;
    int qd;
    int pd;
} GpuAttnDesc;

typedef struct {
    GpuLinearDesc inp;
    GpuLinearDesc out;
} GpuFFDesc;

typedef struct {
    GpuLinearDesc inp;
    GpuLinearDesc out;
    int heads;
} GpuSelfAttnDesc;

typedef struct {
    GpuLinearDesc inp;
    GpuLinearDesc out;
    int hid;
} GpuNonlinDesc;

typedef struct {
    GpuLinearDesc inp;
    GpuLinearDesc out;
    int dim;
    int kernel;
    const float* causal_w;
    const float* causal_b;
    const float* chunk_w;
    const float* chunk_b;
    const float* scale;
} GpuConvDesc;

typedef struct {
    GpuAttnDesc attn;
    GpuFFDesc ff1;
    GpuFFDesc ff2;
    GpuFFDesc ff3;
    GpuNonlinDesc nonlin;
    GpuSelfAttnDesc sa1;
    GpuSelfAttnDesc sa2;
    GpuConvDesc conv1;
    GpuConvDesc conv2;
    const float* norm_bias;
    float norm_scale;
    const float* bypass;
    const float* bypass_mid;
} GpuLayerDesc;

/* Returns an opaque encoder handle, or NULL on failure (message in
 * tinyasr_gpu_last_error()). */
void* tinyasr_gpu_new(void);
void tinyasr_gpu_free(void* enc);
const char* tinyasr_gpu_last_error(void);

int tinyasr_gpu_set_meta(void* enc, int d0, int pos_dim, int n_langs, int enc_dim,
                         int out_down_len, const float* lang_vec, const float* out_down);
int tinyasr_gpu_set_embed(void* enc, const GpuEmbedDesc* desc);
void* tinyasr_gpu_add_stack(void* enc, int dim, int ds, const float* down, int down_len,
                            const float* combine);
int tinyasr_gpu_stack_add_layer(void* enc, void* stack, const GpuLayerDesc* desc);

/* Runs the full Zipformer2 encoder on feats (t x 80 f32).  pe_by_stack[s] points
 * to the CPU-computed positional encodings for stack s ((2*t_s-1) x pos_dim f32).
 * On success returns 1, sets *out_t, and *out_ptr points to a host buffer owned by
 * the encoder (valid until the next call or free). */
int tinyasr_gpu_encode(void* enc, const float* feats, int t, int lang,
                       const float* const* pe_by_stack, int n_stacks,
                       const float** out_ptr, int* out_t);

#ifdef __cplusplus
}
#endif
#endif
