/* Vulkan compute backend for tinyasr's Zipformer2 full-context encoder.
 * Experimental: mirrors the CUDA backend's C ABI so the Rust wrapper can swap
 * backends, while keeping all CUDA sources untouched. */
#ifndef TINYASR_VULKAN_H
#define TINYASR_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* kind = 0: f32 weights (wf: n x k), kind = 1: int8 row-major weights
 * (wq: n x k), kind = 2: int4 row-major weights, two two's-complement codes per
 * byte (low nibble = even k, wq: n x k / 2); kind 1/2 have f32 group scales
 * transposed to [k/group][n] (ws) and k a multiple of 32. bias: n floats or NULL.
 * The host repacks kind 1/2 into 32-wide k blocks ([k/32][n][32 bytes] or
 * [k/32][n][16 bytes]) before upload. */
typedef struct {
    int kind;
    int n;
    int k;
    int group;
    const int8_t* wq;
    const float* wf;
    const float* ws;
    const float* bias;
} VulkanLinearDesc;

typedef struct {
    VulkanLinearDesc c0;
    VulkanLinearDesc c1;
    VulkanLinearDesc c2;
    const float* dw_w;
    const float* dw_b;
    VulkanLinearDesc pw1;
    VulkanLinearDesc pw2;
    VulkanLinearDesc out;
    const float* norm_bias;
    float norm_scale;
} VulkanEmbedDesc;

typedef struct {
    VulkanLinearDesc in_proj;
    VulkanLinearDesc pos;
    int heads;
    int qd;
    int pd;
} VulkanAttnDesc;

typedef struct {
    VulkanLinearDesc inp;
    VulkanLinearDesc out;
} VulkanFFDesc;

typedef struct {
    VulkanLinearDesc inp;
    VulkanLinearDesc out;
    int heads;
} VulkanSelfAttnDesc;

typedef struct {
    VulkanLinearDesc inp;
    VulkanLinearDesc out;
    int hid;
} VulkanNonlinDesc;

typedef struct {
    VulkanLinearDesc inp;
    VulkanLinearDesc out;
    int dim;
    int kernel;
    const float* causal_w;
    const float* causal_b;
    const float* chunk_w;
    const float* chunk_b;
    const float* scale;
} VulkanConvDesc;

typedef struct {
    VulkanAttnDesc attn;
    VulkanFFDesc ff1;
    VulkanFFDesc ff2;
    VulkanFFDesc ff3;
    VulkanNonlinDesc nonlin;
    VulkanSelfAttnDesc sa1;
    VulkanSelfAttnDesc sa2;
    VulkanConvDesc conv1;
    VulkanConvDesc conv2;
    const float* norm_bias;
    float norm_scale;
    const float* bypass;
    const float* bypass_mid;
} VulkanLayerDesc;

void* tinyasr_vulkan_new(void);
void tinyasr_vulkan_free(void* enc);
const char* tinyasr_vulkan_last_error(void);

int tinyasr_vulkan_set_meta(void* enc, int d0, int pos_dim, int n_langs, int enc_dim,
                            int out_down_len, const float* lang_vec, const float* out_down);
int tinyasr_vulkan_set_embed(void* enc, const VulkanEmbedDesc* desc);
void* tinyasr_vulkan_add_stack(void* enc, int dim, int ds, const float* down, int down_len,
                               const float* combine);
int tinyasr_vulkan_stack_add_layer(void* enc, void* stack, const VulkanLayerDesc* desc);

int tinyasr_vulkan_encode_begin(void* enc, const float* feats, int t, int lang,
                                const float* const* pe_by_stack, int n_stacks);
int tinyasr_vulkan_ready(void* enc);
int tinyasr_vulkan_encode_end(void* enc, const float** out_ptr, int* out_t);

#ifdef __cplusplus
}
#endif
#endif
