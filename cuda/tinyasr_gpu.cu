/* tinyasr CUDA backend (Zipformer2 full-context encoder).
 * Targets CUDA 13.0, sm_120 (RTX 5060 Ti).
 *
 * The quantized integer GEMM reproduces the CPU x86 integer path:
 *   codes are quantized per row/group with round-half-away-from-zero,
 *   integer dot products are exact i32, and groups are folded in f32 in
 *   increasing group order with separate mul/add and bias added last.
 */
#include "tinyasr_gpu.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>

struct CudaError {
    const char* msg;
};
static char g_err[512] = "";

static bool cprof_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("TINYASR_CUDA_PROFILE");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v != 0;
}
static double cnow_ms() {
    return (double)clock() * (1000.0 / (double)CLOCKS_PER_SEC);
}
static double g_prof_t[8];
static long g_prof_calls = 0;

template <typename T>
struct Vec {
    T* p = nullptr;
    int n = 0, cap = 0;
    ~Vec() {
        if (p) free(p);
    }
    void push(const T& v) {
        if (n == cap) {
            cap = cap ? cap * 2 : 8;
            p = (T*)realloc(p, sizeof(T) * cap);
        }
        p[n++] = v;
    }
    void resize(int m) {
        if (cap < m) {
            cap = m;
            p = (T*)realloc(p, sizeof(T) * cap);
        }
        n = m;
    }
    int size() const { return n; }
    T& operator[](int i) { return p[i]; }
    const T& operator[](int i) const { return p[i]; }
};

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t _e = (x);                                                                       \
        if (_e != cudaSuccess) {                                                                    \
            throw CudaError{cudaGetErrorString(_e)};                                                \
        }                                                                                           \
    } while (0)

/* --------------------------------------------------------------------------------------------- */
/* device math matching kernels.rs (x86 float path)                                               */

__device__ __forceinline__ float d_fexp(float x) {
    float t = __fmul_rn(x, 1.4426950408889634f);
    t = fminf(fmaxf(t, -126.0f), 126.0f);
    float i = floorf(t);
    float f = __fsub_rn(t, i);
    float p = 0.001333355f;
    p = __fadd_rn(__fmul_rn(f, p), 0.009618129f);
    p = __fadd_rn(__fmul_rn(f, p), 0.05550411f);
    p = __fadd_rn(__fmul_rn(f, p), 0.2402265f);
    p = __fadd_rn(__fmul_rn(f, p), 0.6931472f);
    p = __fadd_rn(__fmul_rn(f, p), 1.0f);
    int ii = (int)i;
    float pow2 = __int_as_float((ii + 127) << 23);
    return __fmul_rn(pow2, p);
}

__device__ __forceinline__ float d_fln(float x) {
    unsigned int b = __float_as_uint(x);
    int e = ((int)(b - 0x3f3504f3u)) >> 23;
    float m = __uint_as_float(b - ((unsigned int)e << 23));
    float s = __fdiv_rn(__fsub_rn(m, 1.0f), __fadd_rn(m, 1.0f));
    float z = __fmul_rn(s, s);
    float p = 0.1818182f;
    p = __fadd_rn(__fmul_rn(z, p), 0.2222222f);
    p = __fadd_rn(__fmul_rn(z, p), 0.2857143f);
    p = __fadd_rn(__fmul_rn(z, p), 0.4f);
    p = __fadd_rn(__fmul_rn(z, p), 0.6666667f);
    p = __fadd_rn(__fmul_rn(z, p), 2.0f);
    float a = __fmul_rn((float)e, 0.6931472f);
    return __fadd_rn(a, __fmul_rn(s, p));
}

__device__ __forceinline__ float d_softplus(float x) {
    float pos = x > 0.0f ? x : 0.0f;
    return __fadd_rn(pos, d_fln(__fadd_rn(1.0f, d_fexp(-fabsf(x)))));
}

__device__ __forceinline__ float d_swoosh_l(float v) {
    return __fsub_rn(__fsub_rn(d_softplus(__fsub_rn(v, 4.0f)), __fmul_rn(0.08f, v)), 0.035f);
}

__device__ __forceinline__ float d_swoosh_r(float v) {
    return __fsub_rn(__fsub_rn(d_softplus(__fsub_rn(v, 1.0f)), __fmul_rn(0.08f, v)), 0.3132617f);
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, d_fexp(-x)));
}

__device__ __forceinline__ float d_tanh(float x) {
    return __fsub_rn(1.0f, __fdiv_rn(2.0f, __fadd_rn(d_fexp(__fmul_rn(2.0f, x)), 1.0f)));
}

/* --------------------------------------------------------------------------------------------- */
/* kernels                                                                                        */

__global__ void k_quant_act(const float* __restrict__ a, int m, int k, int g, int ng,
                             int8_t* __restrict__ q, float* __restrict__ s) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    long long gi = (long long)blockIdx.x * 4 + warp;
    long long total = (long long)m * ng;
    if (gi >= total) return;
    int row = (int)(gi / ng);
    int c = (int)(gi % ng);
    long long base = (long long)row * k + (long long)c * g;
    float mx = 0.0f;
    for (int j = lane; j < g; j += 32) {
        float v = fabsf(a[base + j]);
        if (v > mx) mx = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, mx, off);
        if (o > mx) mx = o;
    }
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float inv = mx > 0.0f ? __fdiv_rn(127.0f, mx) : 0.0f;
    for (int j = lane; j < g; j += 32) {
        float r = __fmul_rn(a[base + j], inv);
        unsigned int rb = __float_as_uint(r);
        float half = __uint_as_float((rb & 0x80000000u) | 0x3f000000u);
        float y = __fadd_rn(r, half);
        q[base + j] = (int8_t)(int)y;
    }
    if (lane == 0) s[(long long)c * m + row] = __fdiv_rn(mx, 127.0f);
}

/* Fixed group size: each lane caches PER = g/32 values in registers, so the input is read once. */
template <int PER>
__global__ void k_quant_act_fixed(const float* __restrict__ a, int m, int k, int g, int ng,
                                  int8_t* __restrict__ q, float* __restrict__ s) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    long long gi = (long long)blockIdx.x * 4 + warp;
    long long total = (long long)m * ng;
    if (gi >= total) return;
    int row = (int)(gi / ng);
    int c = (int)(gi % ng);
    long long base = (long long)row * k + (long long)c * g;
    float vals[PER];
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        float v = a[base + j * 32 + lane];
        vals[j] = v;
        float av = fabsf(v);
        if (av > mx) mx = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, mx, off);
        if (o > mx) mx = o;
    }
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float inv = mx > 0.0f ? __fdiv_rn(127.0f, mx) : 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        float r = __fmul_rn(vals[j], inv);
        unsigned int rb = __float_as_uint(r);
        float half = __uint_as_float((rb & 0x80000000u) | 0x3f000000u);
        float y = __fadd_rn(r, half);
        q[base + j * 32 + lane] = (int8_t)(int)y;
    }
    if (lane == 0) s[(long long)c * m + row] = __fdiv_rn(mx, 127.0f);
}

#define QG_BM 64
#define QG_BN 64
#define QG_BK 32
#define QG_STRIDE 48

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int valid_bytes) {
    unsigned int saddr = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem), "r"(valid_bytes));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void mma_s8_16x8x32(int d[4], const int a[4], const int b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_s8_16x8x32_zero(int d[4], const int a[4], const int b[2]) {
    int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(z));
}
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldmatrix_x4(int out[4], unsigned int saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "r"(saddr));
}
__device__ __forceinline__ void ldmatrix_x2(int out[2], unsigned int saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(out[0]), "=r"(out[1])
                 : "r"(saddr));
}

template <int BN, int TILE_N, int MT, int STAGES, int MINB, int ACT, bool RES, bool BYPASS>
__global__ void __launch_bounds__((64 / (16 * MT)) * (BN / TILE_N) * 32, MINB) k_quant_gemm(
    const int8_t* __restrict__ aq, const float* __restrict__ as,
    const int8_t* __restrict__ wq, const float* __restrict__ ws,
    const float* __restrict__ bias, int m, int n, int k, int g,
    const float* __restrict__ residual, const float* __restrict__ orig,
    const float* __restrict__ bypass, float* __restrict__ out) {
    constexpr int BM = 64;
    constexpr int NT = TILE_N / 8;
    constexpr int NWARPS_N = BN / TILE_N;
    constexpr int NWARPS_M = BM / (16 * MT);
    constexpr int NWARPS = NWARPS_M * NWARPS_N;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int ACOPIES = BM * 2;
    constexpr int WCOPIES = BN * 2;
    constexpr int MAXCP = (ACOPIES + WCOPIES + NTHREADS - 1) / NTHREADS;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int8_t* sA = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* sW = sA + STAGES * BM * QG_STRIDE;
    float* sAs = reinterpret_cast<float*>(sW + STAGES * BN * QG_STRIDE);
    int ng = k / g;
    int cpg = g / QG_BK;
    int total_chunks = k / QG_BK;
    float* sWs = sAs + ng * BM;

    int tid = threadIdx.x; /* 0..NTHREADS-1 */
    int warp = tid >> 5;
    int lane = tid & 31;
    int lg = lane >> 2; /* 0..7 */
    int lt = lane & 3;  /* 0..3 */
    int warp_m = (warp / NWARPS_N) * (16 * MT);
    int warp_n = (warp % NWARPS_N) * TILE_N;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    /* Preload transposed scales ([group][row/col]) into shared memory. */
    for (int i = tid; i < ng * BM; i += NTHREADS) {
        int c = i / BM;
        int r = i - c * BM;
        int gr = bm + r;
        sAs[i] = gr < m ? as[(long long)c * m + gr] : 0.0f;
    }
    for (int i = tid; i < ng * BN; i += NTHREADS) {
        int c = i / BN;
        int r = i - c * BN;
        int gc = bn + r;
        sWs[i] = gc < n ? ws[(long long)c * n + gc] : 0.0f;
    }

    float facc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) facc[mi][ni][e] = 0.0f;

    const int8_t* c_src[MAXCP];
    int8_t* c_dst[MAXCP];
    int c_stride[MAXCP];
    int c_valid[MAXCP];
#pragma unroll
    for (int i = 0; i < MAXCP; ++i) {
        c_src[i] = aq;
        c_dst[i] = sA;
        c_stride[i] = 0;
        c_valid[i] = 0;
    }
    int ncp = 0;
    for (int idx = tid; idx < ACOPIES + WCOPIES; idx += NTHREADS) {
        if (idx < ACOPIES) {
            int r = idx >> 1;
            int h = (idx & 1) * 16;
            int gr = bm + r;
            c_src[ncp] = aq + (long long)(gr < m ? gr : 0) * k + h;
            c_valid[ncp] = gr < m ? 16 : 0;
            c_dst[ncp] = sA + r * QG_STRIDE + h;
            c_stride[ncp] = BM * QG_STRIDE;
        } else {
            int j = idx - ACOPIES;
            int r = j >> 1;
            int h = (j & 1) * 16;
            int gc = bn + r;
            c_src[ncp] = wq + (long long)(gc < n ? gc : 0) * k + h;
            c_valid[ncp] = gc < n ? 16 : 0;
            c_dst[ncp] = sW + r * QG_STRIDE + h;
            c_stride[ncp] = BN * QG_STRIDE;
        }
        ++ncp;
    }

    auto issue = [&](int ci) {
        int stage = ci & (STAGES - 1);
        int off = ci * QG_BK;
#pragma unroll
        for (int i = 0; i < MAXCP; ++i)
            if (i < ncp)
                cp_async16(c_dst[i] + stage * c_stride[i], c_src[i] + off, c_valid[i]);
        cp_async_commit();
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < total_chunks) issue(s);
        else cp_async_commit();
    }

    unsigned int sA_sbase = (unsigned int)__cvta_generic_to_shared(sA);
    unsigned int sW_sbase = (unsigned int)__cvta_generic_to_shared(sW);
    int ld_lrow8 = lane & 7;
    int ld_lgrp = lane >> 3;
    int a_off[MT];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
        a_off[mi] = (warp_m + mi * 16 + ((ld_lgrp & 1) ? 8 : 0) + ld_lrow8) * QG_STRIDE +
                    ((ld_lgrp >= 2) ? 16 : 0);
    int b_off0, b_off1 = 0, b_off_x2;
    if (NT == 1) {
        b_off_x2 = (warp_n + ld_lrow8) * QG_STRIDE + ((lane & 8) ? 16 : 0);
        b_off0 = b_off_x2;
    } else {
        b_off0 = (warp_n + ((ld_lgrp >= 2) ? 8 : 0) + ld_lrow8) * QG_STRIDE +
                 ((ld_lgrp & 1) ? 16 : 0);
        b_off1 = (warp_n + 16 + ((ld_lgrp >= 2) ? 8 : 0) + ld_lrow8) * QG_STRIDE +
                 ((ld_lgrp & 1) ? 16 : 0);
    }

    int d[MT][NT][4];
    int gi = 0;
    int cc = 0;
    for (int ci = 0; ci < total_chunks; ++ci) {
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();
        int next = ci + STAGES - 1;
        if (next < total_chunks) issue(next);
        else cp_async_commit();

        int a[MT][4];
        int b[NT][2];
        unsigned int stA = sA_sbase + (unsigned int)((ci & (STAGES - 1)) * (BM * QG_STRIDE));
        unsigned int stW = sW_sbase + (unsigned int)((ci & (STAGES - 1)) * (BN * QG_STRIDE));
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) ldmatrix_x4(a[mi], stA + (unsigned int)a_off[mi]);
        if (NT == 1) {
            ldmatrix_x2(b[0], stW + (unsigned int)b_off_x2);
        } else {
#pragma unroll
            for (int bl = 0; bl < NT / 2; ++bl) {
                int tmp[4];
                ldmatrix_x4(tmp, stW + (unsigned int)(bl == 0 ? b_off0 : b_off1));
                b[2 * bl][0] = tmp[0];
                b[2 * bl][1] = tmp[1];
                b[2 * bl + 1][0] = tmp[2];
                b[2 * bl + 1][1] = tmp[3];
            }
        }
        if (cc == 0) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) mma_s8_16x8x32_zero(d[mi][ni], a[mi], b[ni]);
        } else {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) mma_s8_16x8x32(d[mi][ni], a[mi], b[ni]);
        }
        if (++cc == cpg) {
            cc = 0;
            const float* pa = sAs + gi * BM;
            const float* pw = sWs + gi * BN;
            float sa[MT][2];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                int rb = warp_m + mi * 16 + lg;
                sa[mi][0] = pa[rb];
                sa[mi][1] = pa[rb + 8];
            }
            float sw0[NT], sw1[NT];
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                int col = warp_n + ni * 8 + lt * 2;
                sw0[ni] = pw[col];
                sw1[ni] = pw[col + 1];
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    float s00 = __fmul_rn(sa[mi][0], sw0[ni]);
                    float s01 = __fmul_rn(sa[mi][0], sw1[ni]);
                    float s10 = __fmul_rn(sa[mi][1], sw0[ni]);
                    float s11 = __fmul_rn(sa[mi][1], sw1[ni]);
                    facc[mi][ni][0] = __fadd_rn(facc[mi][ni][0], __fmul_rn((float)d[mi][ni][0], s00));
                    facc[mi][ni][1] = __fadd_rn(facc[mi][ni][1], __fmul_rn((float)d[mi][ni][1], s01));
                    facc[mi][ni][2] = __fadd_rn(facc[mi][ni][2], __fmul_rn((float)d[mi][ni][2], s10));
                    facc[mi][ni][3] = __fadd_rn(facc[mi][ni][3], __fmul_rn((float)d[mi][ni][3], s11));
                }
            ++gi;
        }
    }
    cp_async_wait_all();
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        int row0 = bm + warp_m + mi * 16 + lg;
        int row1 = row0 + 8;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            int col0 = bn + warp_n + ni * 8 + lt * 2;
            int col1 = col0 + 1;
            int rows[2] = {row0, row1};
            int cols[2] = {col0, col1};
#pragma unroll
            for (int re = 0; re < 2; ++re) {
                int row = rows[re];
                if (row >= m) continue;
#pragma unroll
                for (int ce = 0; ce < 2; ++ce) {
                    int col = cols[ce];
                    if (col >= n) continue;
                    float v = facc[mi][ni][re * 2 + ce];
                    if (bias) v = __fadd_rn(v, bias[col]);
                    if (ACT == 1) v = d_swoosh_l(v);
                    else if (ACT == 2) v = d_swoosh_r(v);
                    long long oi = (long long)row * n + col;
                    if (RES) v = __fadd_rn(residual[oi], v);
                    if (BYPASS) {
                        float o = orig[oi];
                        v = __fadd_rn(o, __fmul_rn(__fsub_rn(v, o), bypass[col]));
                    }
                    out[oi] = v;
                }
            }
        }
    }
}

#define F3_BM 64
#define F3_BN 64
#define F3_BK 16
#define F3_SASTRIDE 17

template <int ACT, bool RES>
__global__ void k_gemm_f32_nt_legacy(const float* __restrict__ A0, int lda, int aoff,
                              const float* __restrict__ B0, int ldb, int boff,
                              const float* __restrict__ bias, float* __restrict__ C0, int ldc,
                              int coff, int m, int n, int k, const float* __restrict__ residual,
                              int abatch_off, int bbatch_off, long long c_batch_stride) {
    __shared__ float sA[F3_BM * F3_SASTRIDE];
    __shared__ float sB[F3_BN * F3_SASTRIDE];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off;
    const float* B = B0 + (long long)h * bbatch_off;
    float* C = C0 + (long long)h * c_batch_stride;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int bm = blockIdx.y * F3_BM;
    int bn = blockIdx.x * F3_BN;
    int rbase = ty * 4;
    int cbase = tx * 4;
    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            acc[r][q] = (bias && col < n) ? bias[col] : 0.0f;
        }
    for (int kk0 = 0; kk0 < k; kk0 += F3_BK) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = tid * 4 + e;
            int lr = idx >> 4;
            int lc = idx & 15;
            int ga = bm + lr;
            int gb = bn + lr;
            int gk = kk0 + lc;
            float va = (ga < m && gk < k) ? A[(long long)ga * lda + aoff + gk] : 0.0f;
            float vb = (gb < n && gk < k) ? B[(long long)gb * ldb + boff + gk] : 0.0f;
            sA[lr * F3_SASTRIDE + lc] = va;
            sB[lr * F3_SASTRIDE + lc] = vb;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < F3_BK; ++kk) {
            float av[4], bv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) av[r] = sA[(rbase + r) * F3_SASTRIDE + kk];
#pragma unroll
            for (int q = 0; q < 4; ++q) bv[q] = sB[(cbase + q) * F3_SASTRIDE + kk];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[r][q] = __fmaf_rn(av[r], bv[q], acc[r][q]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (ACT == 1) v = d_swoosh_l(v);
            else if (ACT == 2) v = d_swoosh_r(v);
            if (RES) v = __fadd_rn(residual[(long long)row * ldc + coff + col], v);
            C[(long long)row * ldc + coff + col] = v;
        }
    }
}

#define F3_SBSTRIDE 65

template <bool HASMUL>
__global__ void k_gemm_f32_nn_legacy(const float* __restrict__ A0, int lda,
                              const float* __restrict__ B0, int ldb, int boff,
                              float* __restrict__ C0, int ldc, int coff, int m, int n, int k,
                              int abatch_off, int bbatch_off, int cbatch_off,
                              const float* __restrict__ mul, int mul_stride, int mul_off) {
    __shared__ float sA[F3_BM * F3_SASTRIDE];
    __shared__ float sB[F3_BK * F3_SBSTRIDE];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off;
    const float* B = B0;
    float* C = C0;
    int colboff = boff + h * bbatch_off;
    int colcoff = coff + h * cbatch_off;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int bm = blockIdx.y * F3_BM;
    int bn = blockIdx.x * F3_BN;
    int rbase = ty * 4;
    int cbase = tx * 4;
    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    for (int kk0 = 0; kk0 < k; kk0 += F3_BK) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = tid * 4 + e;
            int lr = idx >> 4;
            int lc = idx & 15;
            int ga = bm + lr;
            int gk = kk0 + lc;
            float va = (ga < m && gk < k) ? A[(long long)ga * lda + gk] : 0.0f;
            sA[lr * F3_SASTRIDE + lc] = va;
        }
        /* Load B tile (BK x BN = 16 x 64 = 1024 floats, 4 per thread). */
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = tid * 4 + e;
            int lr = idx >> 6;  /* 0..15 */
            int lc = idx & 63;  /* 0..63 */
            int gk = kk0 + lr;
            int gc = bn + lc;
            float vb = (gk < k && gc < n) ? B[(long long)gk * ldb + colboff + gc] : 0.0f;
            sB[lr * F3_SBSTRIDE + lc] = vb;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < F3_BK; ++kk) {
            float av[4], bv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) av[r] = sA[(rbase + r) * F3_SASTRIDE + kk];
#pragma unroll
            for (int q = 0; q < 4; ++q) bv[q] = sB[kk * F3_SBSTRIDE + cbase + q];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[r][q] = __fmaf_rn(av[r], bv[q], acc[r][q]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (HASMUL) v = __fmul_rn(v, mul[(long long)row * mul_stride + mul_off + col]);
            C[(long long)row * ldc + colcoff + col] = v;
        }
    }
}

/* NN f32 GEMM specialised for small n (<= 16, e.g. self-attention value head dim 12). */
__global__ void k_gemm_f32_nn16_legacy(const float* __restrict__ A0, int lda,
                               const float* __restrict__ B0, int ldb, int boff,
                               float* __restrict__ C0, int ldc, int coff, int m, int n, int k,
                               int abatch_off, int bbatch_off, int cbatch_off,
                               const float* __restrict__ mul, int mul_stride, int mul_off) {
    __shared__ float sA[64 * 17];
    __shared__ float sB[16 * 17];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off;
    const float* B = B0;
    float* C = C0;
    int colboff = boff + h * bbatch_off;
    int colcoff = coff + h * cbatch_off;
    int tid = threadIdx.x; /* 0..127 */
    int tx = tid & 3;      /* 0..3 -> 4 cols each = 16 */
    int ty = tid >> 2;     /* 0..31 -> 2 rows each = 64 */
    int bm = blockIdx.y * 64;
    int rbase = ty * 2;
    int cbase = tx * 4;
    float acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    for (int kk0 = 0; kk0 < k; kk0 += 16) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = tid * 8 + e;
            int lr = idx >> 4;
            int lc = idx & 15;
            int ga = bm + lr;
            int gk = kk0 + lc;
            sA[lr * 17 + lc] = (ga < m && gk < k) ? A[(long long)ga * lda + gk] : 0.0f;
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid * 2 + e;
            int lr = idx >> 4;
            int lc = idx & 15;
            int gk = kk0 + lr;
            sB[lr * 17 + lc] = (gk < k && lc < n) ? B[(long long)gk * ldb + colboff + lc] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float av[2], bv[4];
#pragma unroll
            for (int r = 0; r < 2; ++r) av[r] = sA[(rbase + r) * 17 + kk];
#pragma unroll
            for (int q = 0; q < 4; ++q) bv[q] = sB[kk * 17 + cbase + q];
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[r][q] = __fmaf_rn(av[r], bv[q], acc[r][q]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (mul) v = __fmul_rn(v, mul[(long long)row * mul_stride + mul_off + col]);
            C[(long long)row * ldc + colcoff + col] = v;
        }
    }
}

/* Transposed-shared f32 GEMMs: 64x64 tile, BK=32, 2-stage double buffer, 256 threads.
 * Shared layout is [k][row] with stride 68 floats (16B aligned); the global row-major tile
 * is transposed in registers with warp shuffles before a 16B store, and reads use LDS.128. */
__device__ __forceinline__ void f32_load_row4(const float* __restrict__ base, int lda, int rows,
                                              int k, int gr, int kcol, float4& o) {
    if (gr < rows && kcol < k) {
        const float* p = base + (long long)gr * lda + kcol;
        if (kcol + 4 <= k) {
            o = *reinterpret_cast<const float4*>(p);
        } else {
            o.x = p[0];
            o.y = (kcol + 1 < k) ? p[1] : 0.0f;
            o.z = (kcol + 2 < k) ? p[2] : 0.0f;
            o.w = (kcol + 3 < k) ? p[3] : 0.0f;
        }
    } else {
        o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__device__ __forceinline__ void f32_transpose4(float4& x, int b0, int b1) {
    float s0 = b0 ? x.x : x.y;
    float r0 = __shfl_xor_sync(0xffffffffu, s0, 8);
    if (b0) x.x = r0; else x.y = r0;
    float s2 = b0 ? x.z : x.w;
    float r2 = __shfl_xor_sync(0xffffffffu, s2, 8);
    if (b0) x.z = r2; else x.w = r2;
    float t0 = b1 ? x.x : x.z;
    float u0 = __shfl_xor_sync(0xffffffffu, t0, 16);
    if (b1) x.x = u0; else x.z = u0;
    float t1 = b1 ? x.y : x.w;
    float u1 = __shfl_xor_sync(0xffffffffu, t1, 16);
    if (b1) x.y = u1; else x.w = u1;
}

template <int ACT, bool RES>
__global__ void __launch_bounds__(256) k_gemm_f32_nt(
    const float* __restrict__ A0, int lda, int aoff, const float* __restrict__ B0, int ldb, int boff,
    const float* __restrict__ bias, float* __restrict__ C0, int ldc, int coff, int m, int n, int k,
    const float* __restrict__ residual, int abatch_off, int bbatch_off, long long c_batch_stride) {
    constexpr int BM = 64, BN = 64, BK = 32, SP = 68;
    __shared__ __align__(16) float sA[2][BK * SP];
    __shared__ __align__(16) float sB[2][BK * SP];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off + aoff;
    const float* B = B0 + (long long)h * bbatch_off + boff;
    float* C = C0 + (long long)h * c_batch_stride;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int lane = tid & 31;
    int warp = tid >> 5;
    int rr = lane >> 3; /* 0..3 */
    int cc = lane & 7;  /* 0..7 */
    int b0 = rr & 1, b1 = rr >> 1;
    int kcol = cc * 4;
    int rbase = ty * 4;
    int cbase = tx * 4;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int arow0 = bm + warp * 4 + rr;
    int arow1 = bm + 32 + warp * 4 + rr;
    int brow0 = bn + warp * 4 + rr;
    int brow1 = bn + 32 + warp * 4 + rr;
    int nchunks = (k + BK - 1) / BK;

    float4 pA0, pA1, pB0, pB1;
    f32_load_row4(A, lda, m, k, arow0, kcol, pA0);
    f32_load_row4(A, lda, m, k, arow1, kcol, pA1);
    f32_load_row4(B, ldb, n, k, brow0, kcol, pB0);
    f32_load_row4(B, ldb, n, k, brow1, kcol, pB1);
    f32_transpose4(pA0, b0, b1);
    f32_transpose4(pA1, b0, b1);
    f32_transpose4(pB0, b0, b1);
    f32_transpose4(pB1, b0, b1);
    int krow = kcol + rr;
    *reinterpret_cast<float4*>(&sA[0][krow * SP + warp * 4]) = pA0;
    *reinterpret_cast<float4*>(&sA[0][krow * SP + 32 + warp * 4]) = pA1;
    *reinterpret_cast<float4*>(&sB[0][krow * SP + warp * 4]) = pB0;
    *reinterpret_cast<float4*>(&sB[0][krow * SP + 32 + warp * 4]) = pB1;
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            acc[r][q] = (bias && col < n) ? bias[col] : 0.0f;
        }
    int stage = 0;
    for (int ci = 0; ci < nchunks; ++ci) {
        bool hasnext = ci + 1 < nchunks;
        float4 nA0, nA1, nB0, nB1;
        if (hasnext) {
            int kb = (ci + 1) * BK + kcol;
            f32_load_row4(A, lda, m, k, arow0, kb, nA0);
            f32_load_row4(A, lda, m, k, arow1, kb, nA1);
            f32_load_row4(B, ldb, n, k, brow0, kb, nB0);
            f32_load_row4(B, ldb, n, k, brow1, kb, nB1);
        }
        const float* pa = sA[stage];
        const float* pb = sB[stage];
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float4 av = *reinterpret_cast<const float4*>(&pa[kk * SP + rbase]);
            float4 bv = *reinterpret_cast<const float4*>(&pb[kk * SP + cbase]);
            acc[0][0] = __fmaf_rn(av.x, bv.x, acc[0][0]);
            acc[0][1] = __fmaf_rn(av.x, bv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(av.x, bv.z, acc[0][2]);
            acc[0][3] = __fmaf_rn(av.x, bv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(av.y, bv.x, acc[1][0]);
            acc[1][1] = __fmaf_rn(av.y, bv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(av.y, bv.z, acc[1][2]);
            acc[1][3] = __fmaf_rn(av.y, bv.w, acc[1][3]);
            acc[2][0] = __fmaf_rn(av.z, bv.x, acc[2][0]);
            acc[2][1] = __fmaf_rn(av.z, bv.y, acc[2][1]);
            acc[2][2] = __fmaf_rn(av.z, bv.z, acc[2][2]);
            acc[2][3] = __fmaf_rn(av.z, bv.w, acc[2][3]);
            acc[3][0] = __fmaf_rn(av.w, bv.x, acc[3][0]);
            acc[3][1] = __fmaf_rn(av.w, bv.y, acc[3][1]);
            acc[3][2] = __fmaf_rn(av.w, bv.z, acc[3][2]);
            acc[3][3] = __fmaf_rn(av.w, bv.w, acc[3][3]);
        }
        if (hasnext) {
            int ns = stage ^ 1;
            f32_transpose4(nA0, b0, b1);
            f32_transpose4(nA1, b0, b1);
            f32_transpose4(nB0, b0, b1);
            f32_transpose4(nB1, b0, b1);
            *reinterpret_cast<float4*>(&sA[ns][krow * SP + warp * 4]) = nA0;
            *reinterpret_cast<float4*>(&sA[ns][krow * SP + 32 + warp * 4]) = nA1;
            *reinterpret_cast<float4*>(&sB[ns][krow * SP + warp * 4]) = nB0;
            *reinterpret_cast<float4*>(&sB[ns][krow * SP + 32 + warp * 4]) = nB1;
            __syncthreads();
            stage = ns;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (ACT == 1) v = d_swoosh_l(v);
            else if (ACT == 2) v = d_swoosh_r(v);
            if (RES) v = __fadd_rn(residual[(long long)row * ldc + coff + col], v);
            C[(long long)row * ldc + coff + col] = v;
        }
    }
}

template <bool HASMUL>
__global__ void __launch_bounds__(256) k_gemm_f32_nn(
    const float* __restrict__ A0, int lda, const float* __restrict__ B0, int ldb, int boff,
    float* __restrict__ C0, int ldc, int coff, int m, int n, int k, int abatch_off,
    int bbatch_off, int cbatch_off, const float* __restrict__ mul, int mul_stride, int mul_off) {
    constexpr int BM = 64, BN = 64, BK = 32, SP = 68;
    __shared__ __align__(16) float sA[2][BK * SP];
    __shared__ __align__(16) float sB[2][BK * SP];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off;
    const float* B = B0;
    float* C = C0;
    int colboff = boff + h * bbatch_off;
    int colcoff = coff + h * cbatch_off;
    const float* Bb = B + colboff;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int lane = tid & 31;
    int warp = tid >> 5;
    int rr = lane >> 3;
    int cc = lane & 7;
    int b0 = rr & 1, b1 = rr >> 1;
    int kcol = cc * 4;
    int rbase = ty * 4;
    int cbase = tx * 4;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int arow0 = bm + warp * 4 + rr;
    int arow1 = bm + 32 + warp * 4 + rr;
    int nchunks = (k + BK - 1) / BK;

    /* B is row-major [k][n]: thread covers two 16B chunks along n for rows tid>>4 / +16. */
    int bkr0 = tid >> 4;
    int bcol4 = (tid & 15) * 4;
    int bkr1 = (tid + 256) >> 4;
    int bcol8 = ((tid + 256) & 15) * 4;

    float4 pA0, pA1, pB0, pB1;
    f32_load_row4(A, lda, m, k, arow0, kcol, pA0);
    f32_load_row4(A, lda, m, k, arow1, kcol, pA1);
    f32_load_row4(Bb, ldb, k, n, bkr0, bn + bcol4, pB0);
    f32_load_row4(Bb, ldb, k, n, bkr1, bn + bcol8, pB1);
    f32_transpose4(pA0, b0, b1);
    f32_transpose4(pA1, b0, b1);
    int krow = kcol + rr;
    *reinterpret_cast<float4*>(&sA[0][krow * SP + warp * 4]) = pA0;
    *reinterpret_cast<float4*>(&sA[0][krow * SP + 32 + warp * 4]) = pA1;
    *reinterpret_cast<float4*>(&sB[0][bkr0 * SP + bcol4]) = pB0;
    *reinterpret_cast<float4*>(&sB[0][bkr1 * SP + bcol8]) = pB1;
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    int stage = 0;
    for (int ci = 0; ci < nchunks; ++ci) {
        bool hasnext = ci + 1 < nchunks;
        float4 nA0, nA1, nB0, nB1;
        if (hasnext) {
            int kb = (ci + 1) * BK + kcol;
            int gkb = (ci + 1) * BK;
            f32_load_row4(A, lda, m, k, arow0, kb, nA0);
            f32_load_row4(A, lda, m, k, arow1, kb, nA1);
            f32_load_row4(Bb + (long long)gkb * ldb, ldb, k - gkb, n, bkr0, bn + bcol4, nB0);
            f32_load_row4(Bb + (long long)gkb * ldb, ldb, k - gkb, n, bkr1, bn + bcol8, nB1);
        }
        const float* pa = sA[stage];
        const float* pb = sB[stage];
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float4 av = *reinterpret_cast<const float4*>(&pa[kk * SP + rbase]);
            float4 bv = *reinterpret_cast<const float4*>(&pb[kk * SP + cbase]);
            acc[0][0] = __fmaf_rn(av.x, bv.x, acc[0][0]);
            acc[0][1] = __fmaf_rn(av.x, bv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(av.x, bv.z, acc[0][2]);
            acc[0][3] = __fmaf_rn(av.x, bv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(av.y, bv.x, acc[1][0]);
            acc[1][1] = __fmaf_rn(av.y, bv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(av.y, bv.z, acc[1][2]);
            acc[1][3] = __fmaf_rn(av.y, bv.w, acc[1][3]);
            acc[2][0] = __fmaf_rn(av.z, bv.x, acc[2][0]);
            acc[2][1] = __fmaf_rn(av.z, bv.y, acc[2][1]);
            acc[2][2] = __fmaf_rn(av.z, bv.z, acc[2][2]);
            acc[2][3] = __fmaf_rn(av.z, bv.w, acc[2][3]);
            acc[3][0] = __fmaf_rn(av.w, bv.x, acc[3][0]);
            acc[3][1] = __fmaf_rn(av.w, bv.y, acc[3][1]);
            acc[3][2] = __fmaf_rn(av.w, bv.z, acc[3][2]);
            acc[3][3] = __fmaf_rn(av.w, bv.w, acc[3][3]);
        }
        if (hasnext) {
            int ns = stage ^ 1;
            f32_transpose4(nA0, b0, b1);
            f32_transpose4(nA1, b0, b1);
            *reinterpret_cast<float4*>(&sA[ns][krow * SP + warp * 4]) = nA0;
            *reinterpret_cast<float4*>(&sA[ns][krow * SP + 32 + warp * 4]) = nA1;
            *reinterpret_cast<float4*>(&sB[ns][bkr0 * SP + bcol4]) = nB0;
            *reinterpret_cast<float4*>(&sB[ns][bkr1 * SP + bcol8]) = nB1;
            __syncthreads();
            stage = ns;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (HASMUL) v = __fmul_rn(v, mul[(long long)row * mul_stride + mul_off + col]);
            C[(long long)row * ldc + colcoff + col] = v;
        }
    }
}

template <int ACT, bool RES>
__global__ void __launch_bounds__(128) k_gemm_f32_nt32(
    const float* __restrict__ A0, int lda, int aoff, const float* __restrict__ B0, int ldb, int boff,
    const float* __restrict__ bias, float* __restrict__ C0, int ldc, int coff, int m, int n, int k,
    const float* __restrict__ residual, int abatch_off, int bbatch_off, long long c_batch_stride) {
    constexpr int BM = 64, BN = 32, BK = 32, SPA = 68, SPB = 36;
    __shared__ __align__(16) float sA[2][BK * SPA];
    __shared__ __align__(16) float sB[2][BK * SPB];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off + aoff;
    const float* B = B0 + (long long)h * bbatch_off + boff;
    float* C = C0 + (long long)h * c_batch_stride;
    int tx = threadIdx.x; /* 0..7 */
    int ty = threadIdx.y; /* 0..15 */
    int tid = ty * 8 + tx; /* 0..127 */
    int lane = tid & 31;
    int warp = tid >> 5;
    int rr = lane >> 3;
    int cc = lane & 7;
    int b0 = rr & 1, b1 = rr >> 1;
    int kcol = cc * 4;
    int rbase = ty * 4;
    int cbase = tx * 4;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int nchunks = (k + BK - 1) / BK;
    int gbA[4], gbB[2];
#pragma unroll
    for (int s = 0; s < 4; ++s) gbA[s] = warp * 4 + s * 16;
#pragma unroll
    for (int s = 0; s < 2; ++s) gbB[s] = warp * 4 + s * 16;

    float4 pa[4], pb[2];
#pragma unroll
    for (int s = 0; s < 4; ++s)
        f32_load_row4(A, lda, m, k, bm + gbA[s] + rr, kcol, pa[s]);
#pragma unroll
    for (int s = 0; s < 2; ++s)
        f32_load_row4(B, ldb, n, k, bn + gbB[s] + rr, kcol, pb[s]);
    int krow = kcol + rr;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        f32_transpose4(pa[s], b0, b1);
        *reinterpret_cast<float4*>(&sA[0][krow * SPA + gbA[s]]) = pa[s];
    }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        f32_transpose4(pb[s], b0, b1);
        *reinterpret_cast<float4*>(&sB[0][krow * SPB + gbB[s]]) = pb[s];
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            acc[r][q] = (bias && col < n) ? bias[col] : 0.0f;
        }
    int stage = 0;
    for (int ci = 0; ci < nchunks; ++ci) {
        bool hasnext = ci + 1 < nchunks;
        float4 na[4], nb[2];
        if (hasnext) {
            int kb = (ci + 1) * BK + kcol;
#pragma unroll
            for (int s = 0; s < 4; ++s)
                f32_load_row4(A, lda, m, k, bm + gbA[s] + rr, kb, na[s]);
#pragma unroll
            for (int s = 0; s < 2; ++s)
                f32_load_row4(B, ldb, n, k, bn + gbB[s] + rr, kb, nb[s]);
        }
        const float* pa_s = sA[stage];
        const float* pb_s = sB[stage];
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float4 av = *reinterpret_cast<const float4*>(&pa_s[kk * SPA + rbase]);
            float4 bv = *reinterpret_cast<const float4*>(&pb_s[kk * SPB + cbase]);
            acc[0][0] = __fmaf_rn(av.x, bv.x, acc[0][0]);
            acc[0][1] = __fmaf_rn(av.x, bv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(av.x, bv.z, acc[0][2]);
            acc[0][3] = __fmaf_rn(av.x, bv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(av.y, bv.x, acc[1][0]);
            acc[1][1] = __fmaf_rn(av.y, bv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(av.y, bv.z, acc[1][2]);
            acc[1][3] = __fmaf_rn(av.y, bv.w, acc[1][3]);
            acc[2][0] = __fmaf_rn(av.z, bv.x, acc[2][0]);
            acc[2][1] = __fmaf_rn(av.z, bv.y, acc[2][1]);
            acc[2][2] = __fmaf_rn(av.z, bv.z, acc[2][2]);
            acc[2][3] = __fmaf_rn(av.z, bv.w, acc[2][3]);
            acc[3][0] = __fmaf_rn(av.w, bv.x, acc[3][0]);
            acc[3][1] = __fmaf_rn(av.w, bv.y, acc[3][1]);
            acc[3][2] = __fmaf_rn(av.w, bv.z, acc[3][2]);
            acc[3][3] = __fmaf_rn(av.w, bv.w, acc[3][3]);
        }
        if (hasnext) {
            int ns = stage ^ 1;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                f32_transpose4(na[s], b0, b1);
                *reinterpret_cast<float4*>(&sA[ns][krow * SPA + gbA[s]]) = na[s];
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                f32_transpose4(nb[s], b0, b1);
                *reinterpret_cast<float4*>(&sB[ns][krow * SPB + gbB[s]]) = nb[s];
            }
            __syncthreads();
            stage = ns;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (ACT == 1) v = d_swoosh_l(v);
            else if (ACT == 2) v = d_swoosh_r(v);
            if (RES) v = __fadd_rn(residual[(long long)row * ldc + coff + col], v);
            C[(long long)row * ldc + coff + col] = v;
        }
    }
}

template <bool HASMUL>
__global__ void __launch_bounds__(128) k_gemm_f32_nn32(
    const float* __restrict__ A0, int lda, const float* __restrict__ B0, int ldb, int boff,
    float* __restrict__ C0, int ldc, int coff, int m, int n, int k, int abatch_off,
    int bbatch_off, int cbatch_off, const float* __restrict__ mul, int mul_stride, int mul_off) {
    constexpr int BM = 64, BN = 32, BK = 32, SPA = 68, SPB = 36;
    __shared__ __align__(16) float sA[2][BK * SPA];
    __shared__ __align__(16) float sB[2][BK * SPB];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off;
    const float* Bb = B0 + boff + h * bbatch_off;
    float* C = C0;
    int colcoff = coff + h * cbatch_off;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 8 + tx;
    int lane = tid & 31;
    int warp = tid >> 5;
    int rr = lane >> 3;
    int cc = lane & 7;
    int b0 = rr & 1, b1 = rr >> 1;
    int kcol = cc * 4;
    int rbase = ty * 4;
    int cbase = tx * 4;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int nchunks = (k + BK - 1) / BK;
    int gbA[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) gbA[s] = warp * 4 + s * 16;
    int bkr0 = ty;
    int bkr1 = 16 + ty;
    int bcol4 = tx * 4;

    float4 pa[4], pb[2];
#pragma unroll
    for (int s = 0; s < 4; ++s)
        f32_load_row4(A, lda, m, k, bm + gbA[s] + rr, kcol, pa[s]);
    f32_load_row4(Bb, ldb, k, n, bkr0, bn + bcol4, pb[0]);
    f32_load_row4(Bb, ldb, k, n, bkr1, bn + bcol4, pb[1]);
    int krow = kcol + rr;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        f32_transpose4(pa[s], b0, b1);
        *reinterpret_cast<float4*>(&sA[0][krow * SPA + gbA[s]]) = pa[s];
    }
    *reinterpret_cast<float4*>(&sB[0][bkr0 * SPB + bcol4]) = pb[0];
    *reinterpret_cast<float4*>(&sB[0][bkr1 * SPB + bcol4]) = pb[1];
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    int stage = 0;
    for (int ci = 0; ci < nchunks; ++ci) {
        bool hasnext = ci + 1 < nchunks;
        float4 na[4], nb[2];
        if (hasnext) {
            int kb = (ci + 1) * BK;
#pragma unroll
            for (int s = 0; s < 4; ++s)
                f32_load_row4(A, lda, m, k, bm + gbA[s] + rr, kb + kcol, na[s]);
            f32_load_row4(Bb, ldb, k, n, kb + bkr0, bn + bcol4, nb[0]);
            f32_load_row4(Bb, ldb, k, n, kb + bkr1, bn + bcol4, nb[1]);
        }
        const float* pa_s = sA[stage];
        const float* pb_s = sB[stage];
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float4 av = *reinterpret_cast<const float4*>(&pa_s[kk * SPA + rbase]);
            float4 bv = *reinterpret_cast<const float4*>(&pb_s[kk * SPB + cbase]);
            acc[0][0] = __fmaf_rn(av.x, bv.x, acc[0][0]);
            acc[0][1] = __fmaf_rn(av.x, bv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(av.x, bv.z, acc[0][2]);
            acc[0][3] = __fmaf_rn(av.x, bv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(av.y, bv.x, acc[1][0]);
            acc[1][1] = __fmaf_rn(av.y, bv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(av.y, bv.z, acc[1][2]);
            acc[1][3] = __fmaf_rn(av.y, bv.w, acc[1][3]);
            acc[2][0] = __fmaf_rn(av.z, bv.x, acc[2][0]);
            acc[2][1] = __fmaf_rn(av.z, bv.y, acc[2][1]);
            acc[2][2] = __fmaf_rn(av.z, bv.z, acc[2][2]);
            acc[2][3] = __fmaf_rn(av.z, bv.w, acc[2][3]);
            acc[3][0] = __fmaf_rn(av.w, bv.x, acc[3][0]);
            acc[3][1] = __fmaf_rn(av.w, bv.y, acc[3][1]);
            acc[3][2] = __fmaf_rn(av.w, bv.z, acc[3][2]);
            acc[3][3] = __fmaf_rn(av.w, bv.w, acc[3][3]);
        }
        if (hasnext) {
            int ns = stage ^ 1;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                f32_transpose4(na[s], b0, b1);
                *reinterpret_cast<float4*>(&sA[ns][krow * SPA + gbA[s]]) = na[s];
            }
            *reinterpret_cast<float4*>(&sB[ns][bkr0 * SPB + bcol4]) = nb[0];
            *reinterpret_cast<float4*>(&sB[ns][bkr1 * SPB + bcol4]) = nb[1];
            __syncthreads();
            stage = ns;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = bn + cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (HASMUL) v = __fmul_rn(v, mul[(long long)row * mul_stride + mul_off + col]);
            C[(long long)row * ldc + colcoff + col] = v;
        }
    }
}

/* Self-attention value product for small head dim (n <= 16): 64x16 tile, BK=32, 128 threads. */
__global__ void __launch_bounds__(128) k_gemm_f32_nn16(
    const float* __restrict__ A0, int lda, const float* __restrict__ B0, int ldb, int boff,
    float* __restrict__ C0, int ldc, int coff, int m, int n, int k, int abatch_off,
    int bbatch_off, int cbatch_off, const float* __restrict__ mul, int mul_stride, int mul_off) {
    constexpr int BM = 64, BK = 64, SPA = 68, SPB = 20;
    __shared__ __align__(16) float sA[2][BK * SPA];
    __shared__ __align__(16) float sB[2][BK * SPB];
    int h = blockIdx.z;
    const float* A = A0 + (long long)h * abatch_off;
    const float* Bb = B0 + boff + h * bbatch_off;
    float* C = C0;
    int colcoff = coff + h * cbatch_off;
    int tid = threadIdx.x; /* 0..127 */
    int lane = tid & 31;
    int warp = tid >> 5; /* 0..3 */
    int rr = lane >> 3;
    int cc = lane & 7;
    int b0 = rr & 1, b1 = rr >> 1;
    int bm = blockIdx.y * BM;
    int nchunks = (k + BK - 1) / BK;
    int tx = tid & 3;
    int ty = tid >> 2;
    int rbase = ty * 2;
    int cbase = tx * 4;
    int bkrow = tid >> 2;         /* 0..31 */
    int bcol4 = (tid & 3) * 4;    /* 0..12 */

    float4 pa[8];
    float4 pb[2];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int gb = s * 16 + warp * 4;
        f32_load_row4(A, lda, m, k, bm + gb + rr, cc * 4, pa[s]);
        f32_load_row4(A, lda, m, k, bm + gb + rr, 32 + cc * 4, pa[4 + s]);
    }
    f32_load_row4(Bb, ldb, k, n, bkrow, bcol4, pb[0]);
    f32_load_row4(Bb, ldb, k, n, bkrow + 32, bcol4, pb[1]);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int gb = s * 16 + warp * 4;
        f32_transpose4(pa[s], b0, b1);
        f32_transpose4(pa[4 + s], b0, b1);
        *reinterpret_cast<float4*>(&sA[0][(cc * 4 + rr) * SPA + gb]) = pa[s];
        *reinterpret_cast<float4*>(&sA[0][(32 + cc * 4 + rr) * SPA + gb]) = pa[4 + s];
    }
    *reinterpret_cast<float4*>(&sB[0][bkrow * SPB + bcol4]) = pb[0];
    *reinterpret_cast<float4*>(&sB[0][(bkrow + 32) * SPB + bcol4]) = pb[1];
    __syncthreads();

    float acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    int stage = 0;
    for (int ci = 0; ci < nchunks; ++ci) {
        bool hasnext = ci + 1 < nchunks;
        float4 na[8];
        float4 nb[2];
        if (hasnext) {
            int kb = (ci + 1) * BK;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int gb = s * 16 + warp * 4;
                f32_load_row4(A, lda, m, k, bm + gb + rr, kb + cc * 4, na[s]);
                f32_load_row4(A, lda, m, k, bm + gb + rr, kb + 32 + cc * 4, na[4 + s]);
            }
            f32_load_row4(Bb, ldb, k, n, kb + bkrow, bcol4, nb[0]);
            f32_load_row4(Bb, ldb, k, n, kb + bkrow + 32, bcol4, nb[1]);
        }
        const float* pa_s = sA[stage];
        const float* pb_s = sB[stage];
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float2 av = *reinterpret_cast<const float2*>(&pa_s[kk * SPA + rbase]);
            float4 bv = *reinterpret_cast<const float4*>(&pb_s[kk * SPB + cbase]);
            acc[0][0] = __fmaf_rn(av.x, bv.x, acc[0][0]);
            acc[0][1] = __fmaf_rn(av.x, bv.y, acc[0][1]);
            acc[0][2] = __fmaf_rn(av.x, bv.z, acc[0][2]);
            acc[0][3] = __fmaf_rn(av.x, bv.w, acc[0][3]);
            acc[1][0] = __fmaf_rn(av.y, bv.x, acc[1][0]);
            acc[1][1] = __fmaf_rn(av.y, bv.y, acc[1][1]);
            acc[1][2] = __fmaf_rn(av.y, bv.z, acc[1][2]);
            acc[1][3] = __fmaf_rn(av.y, bv.w, acc[1][3]);
        }
        if (hasnext) {
            int ns = stage ^ 1;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int gb = s * 16 + warp * 4;
                f32_transpose4(na[s], b0, b1);
                f32_transpose4(na[4 + s], b0, b1);
                *reinterpret_cast<float4*>(&sA[ns][(cc * 4 + rr) * SPA + gb]) = na[s];
                *reinterpret_cast<float4*>(&sA[ns][(32 + cc * 4 + rr) * SPA + gb]) = na[4 + s];
            }
            *reinterpret_cast<float4*>(&sB[ns][bkrow * SPB + bcol4]) = nb[0];
            *reinterpret_cast<float4*>(&sB[ns][(bkrow + 32) * SPB + bcol4]) = nb[1];
            __syncthreads();
            stage = ns;
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = bm + rbase + r;
        if (row >= m) continue;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = cbase + q;
            if (col >= n) continue;
            float v = acc[r][q];
            if (mul) v = __fmul_rn(v, mul[(long long)row * mul_stride + mul_off + col]);
            C[(long long)row * ldc + colcoff + col] = v;
        }
    }
}

/* Direct 3x3 front-end convolution for the 1x80 input -> 8 channels + swoosh_r. */
__global__ void __launch_bounds__(256) k_conv3_c0(const float* __restrict__ x,
                                                  const float* __restrict__ w,
                                                  const float* __restrict__ bias, int t, int to,
                                                  float* __restrict__ out) {
    __shared__ float sw[80];
    int tid = threadIdx.x;
    if (tid < 72)
        sw[tid] = w[tid];
    else if (tid < 80)
        sw[tid] = bias ? bias[tid - 72] : 0.0f;
    __syncthreads();
    long long p = (long long)blockIdx.x * blockDim.x + tid;
    int pixels = to * 80;
    if (p >= pixels) return;
    int i = (int)(p / 80);
    int j = (int)(p % 80);
    float xv[9];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            int ff = j + b - 1;
            xv[a * 3 + b] = (ff >= 0 && ff < 80) ? x[(long long)(i + a) * 80 + ff] : 0.0f;
        }
    }
    float o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float acc = sw[72 + c];
#pragma unroll
        for (int kk = 0; kk < 9; ++kk) acc = __fmaf_rn(xv[kk], sw[c * 9 + kk], acc);
        o[c] = d_swoosh_r(acc);
    }
    long long base = p * 8;
    *reinterpret_cast<float4*>(out + base) = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(out + base + 4) = make_float4(o[4], o[5], o[6], o[7]);
}

/* Fused im2col + per-row int8 quantization for the 32-channel 3x3 conv projection. */
__global__ void __launch_bounds__(128) k_im2col_quant_c32(const float* __restrict__ x, int t, int f,
                                                          int st, int sf, int fp, int to, int fo,
                                                          int rows, int8_t* __restrict__ q,
                                                          float* __restrict__ s) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row = (int)blockIdx.x * 4 + warp;
    if (row >= rows) return;
    int i = row / fo;
    int j = row - i * fo;
    float vals[9];
    float mx = 0.0f;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            int tt = i * st + a;
            int ff = j * sf + b - fp;
            float v = (tt < t && ff >= 0 && ff < f)
                          ? x[((long long)tt * f + ff) * 32 + lane]
                          : 0.0f;
            vals[a * 3 + b] = v;
            float av = fabsf(v);
            if (av > mx) mx = av;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, mx, off);
        if (o > mx) mx = o;
    }
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float inv = mx > 0.0f ? __fdiv_rn(127.0f, mx) : 0.0f;
    long long base = (long long)row * 288 + lane;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        float r = __fmul_rn(vals[k], inv);
        unsigned int rb = __float_as_uint(r);
        float half = __uint_as_float((rb & 0x80000000u) | 0x3f000000u);
        float y = __fadd_rn(r, half);
        q[base + k * 32] = (int8_t)(int)y;
    }
    if (lane == 0) s[row] = __fdiv_rn(mx, 127.0f);
}

__global__ void k_add_inplace(float* x, const float* y, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fadd_rn(x[i], y[i]);
}
__global__ void k_copy_f32(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
__global__ void k_swoosh_l(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_swoosh_l(x[i]);
}
__global__ void k_swoosh_r(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_swoosh_r(x[i]);
}
__global__ void k_lang_add(float* x, const float* lv, int rows, int d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)rows * d;
    if (i < n) x[i] = __fadd_rn(x[i], lv[i % d]);
}
__global__ void k_bypass_inplace(float* x, const float* orig, const float* scale, int rows, int d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)rows * d;
    if (i < n) {
        float o = orig[i];
        float s = scale[i % d];
        x[i] = __fadd_rn(o, __fmul_rn(__fsub_rn(x[i], o), s));
    }
}
__global__ void k_channel_convert(float* dst, const float* src, int rows, int cd, int dim) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)rows * dim;
    if (i < n) {
        int r = (int)(i / dim);
        int c = (int)(i % dim);
        int m = cd < dim ? cd : dim;
        dst[i] = c < m ? src[(long long)r * cd + c] : 0.0f;
    }
}
__global__ void k_copy_2d(float* dst, int dstride, int dcol, const float* src, int sstride,
                          int scol, int cols, int rows) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)rows * cols;
    if (i < n) {
        int r = (int)(i / cols);
        int c = (int)(i % cols);
        dst[(long long)r * dstride + dcol + c] = src[(long long)r * sstride + scol + c];
    }
}
__global__ void k_downsample(const float* x, int t, int d, const float* w, int ds, float* out, int dt) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)dt * d;
    if (i >= n) return;
    int j = (int)(i / d);
    int c = (int)(i % d);
    float acc = 0.0f;
    for (int k = 0; k < ds; ++k) {
        int s = j * ds + k;
        if (s >= t) s = t - 1;
        acc = __fadd_rn(acc, __fmul_rn(w[k], x[(long long)s * d + c]));
    }
    out[i] = acc;
}
__global__ void k_upsample_bypass(const float* orig, const float* y, const float* combine,
                                  float* out, int t, int d, int ds) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)t * d;
    if (i >= n) return;
    int r = (int)(i / d);
    int c = (int)(i % d);
    float o = orig[i];
    float yn = y[(long long)(r / ds) * d + c];
    out[i] = __fadd_rn(o, __fmul_rn(__fsub_rn(yn, o), combine[c]));
}
__global__ void k_biasnorm(float* x, const float* bias, int rows, int d, float scale) {
    extern __shared__ float sh[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    float* row = x + (long long)r * d;
    float sum = 0.0f;
    for (int c = tid; c < d; c += blockDim.x) {
        float diff = __fsub_rn(row[c], bias[c]);
        sum = __fadd_rn(sum, __fmul_rn(diff, diff));
    }
    sh[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = __fadd_rn(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    float ms = __fmul_rn(sh[0], __fdiv_rn(1.0f, (float)d));
    float s = __fdiv_rn(scale, __fsqrt_rn(ms));
    for (int c = tid; c < d; c += blockDim.x) row[c] = __fmul_rn(row[c], s);
}
__global__ void k_biasnorm_bypass(const float* x, const float* bias, int rows, int d, float scale,
                                  const float* orig, const float* bypass, float* out) {
    extern __shared__ float sh[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const float* row = x + (long long)r * d;
    const float* orow = orig + (long long)r * d;
    float* ow = out + (long long)r * d;
    float sum = 0.0f;
    for (int c = tid; c < d; c += blockDim.x) {
        float diff = __fsub_rn(row[c], bias[c]);
        sum = __fadd_rn(sum, __fmul_rn(diff, diff));
    }
    sh[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = __fadd_rn(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    float ms = __fmul_rn(sh[0], __fdiv_rn(1.0f, (float)d));
    float s = __fdiv_rn(scale, __fsqrt_rn(ms));
    for (int c = tid; c < d; c += blockDim.x) {
        float nv = __fmul_rn(row[c], s);
        float o = orow[c];
        ow[c] = __fadd_rn(o, __fmul_rn(__fsub_rn(nv, o), bypass[c]));
    }
}
__global__ void k_biasnorm_lang(float* x, const float* bias, int rows, int d, float scale,
                                const float* lang) {
    extern __shared__ float sh[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    float* row = x + (long long)r * d;
    float sum = 0.0f;
    for (int c = tid; c < d; c += blockDim.x) {
        float diff = __fsub_rn(row[c], bias[c]);
        sum = __fadd_rn(sum, __fmul_rn(diff, diff));
    }
    sh[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = __fadd_rn(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    float ms = __fmul_rn(sh[0], __fdiv_rn(1.0f, (float)d));
    float s = __fdiv_rn(scale, __fsqrt_rn(ms));
    for (int c = tid; c < d; c += blockDim.x) {
        float v = __fmul_rn(row[c], s);
        row[c] = __fadd_rn(v, lang[c]);
    }
}
__global__ void k_gate_pad(const float* z, int t, int d, int lp, float* pad) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)(t + 2 * lp) * d;
    if (i >= n) return;
    int rr = (int)(i / d);
    int c = (int)(i % d);
    if (rr < lp || rr >= lp + t) {
        pad[i] = 0.0f;
        return;
    }
    int r = rr - lp;
    const float* zr = z + (long long)r * 2 * d;
    pad[i] = __fmul_rn(zr[c], d_sigmoid(zr[d + c]));
}
__global__ void k_conv_dw_swoosh(const float* pad, int t, int d, int kernel, int lp,
                                 const float* causal_w, const float* causal_b,
                                 const float* chunk_w, const float* chunk_b, const float* scale,
                                 float* out) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)t * d;
    if (i >= n) return;
    int r = (int)(i / d);
    int c = (int)(i % d);
    int half = lp + 1;
    float a = causal_b[c];
    for (int u = 0; u < half; ++u)
        a = __fadd_rn(a, __fmul_rn(causal_w[(long long)u * d + c],
                                    pad[(long long)(r + u) * d + c]));
    float b = chunk_b[c];
    int u0 = lp > r ? lp - r : 0;
    int u1 = kernel < (t + lp - r) ? kernel : (t + lp - r);
    for (int u = u0; u < u1; ++u)
        b = __fadd_rn(b, __fmul_rn(chunk_w[(long long)u * d + c],
                                   pad[(long long)(r + u) * d + c]));
    int l = (t < kernel) ? r : (r < kernel ? r : -1);
    int rr = (t < kernel) ? (kernel - t + r) : (r >= t - kernel ? r - (t - kernel) : -1);
    float factor = 1.0f;
    if (l >= 0) factor = __fadd_rn(factor, scale[(long long)(0 * kernel + l) * d + c]);
    if (rr >= 0) factor = __fadd_rn(factor, scale[(long long)(1 * kernel + rr) * d + c]);
    float v = __fadd_rn(a, __fmul_rn(b, factor));
    out[i] = d_swoosh_r(v);
}
/* Specialised kernel for the standard cnn_module_kernel=31 with 4-channel vector loads.
 * pad has lp zero rows on both ends, so all taps are always in range and fully unrolled. */
template <int LP>
__global__ void k_conv_dw_swoosh_fast(const float* __restrict__ pad, int t, int d,
                                      const float* __restrict__ causal_w,
                                      const float* __restrict__ causal_b,
                                      const float* __restrict__ chunk_w,
                                      const float* __restrict__ chunk_b,
                                      const float* __restrict__ scale, float* __restrict__ out) {
    constexpr int K = 2 * LP + 1;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int c4 = d >> 2;
    long long n = (long long)t * c4;
    if (idx >= n) return;
    int r = (int)(idx / c4);
    int c = (int)(idx % c4) * 4;
    float4 a = *reinterpret_cast<const float4*>(causal_b + c);
    float4 b = *reinterpret_cast<const float4*>(chunk_b + c);
#pragma unroll
    for (int u = 0; u <= LP; ++u) {
        float4 w = *reinterpret_cast<const float4*>(causal_w + (long long)u * d + c);
        float4 v = *reinterpret_cast<const float4*>(pad + (long long)(r + u) * d + c);
        a.x = __fadd_rn(a.x, __fmul_rn(w.x, v.x));
        a.y = __fadd_rn(a.y, __fmul_rn(w.y, v.y));
        a.z = __fadd_rn(a.z, __fmul_rn(w.z, v.z));
        a.w = __fadd_rn(a.w, __fmul_rn(w.w, v.w));
    }
#pragma unroll
    for (int u = 0; u < K; ++u) {
        float4 w = *reinterpret_cast<const float4*>(chunk_w + (long long)u * d + c);
        float4 v = *reinterpret_cast<const float4*>(pad + (long long)(r + u) * d + c);
        b.x = __fadd_rn(b.x, __fmul_rn(w.x, v.x));
        b.y = __fadd_rn(b.y, __fmul_rn(w.y, v.y));
        b.z = __fadd_rn(b.z, __fmul_rn(w.z, v.z));
        b.w = __fadd_rn(b.w, __fmul_rn(w.w, v.w));
    }
    int l = (t < K) ? r : (r < K ? r : -1);
    int rrx = (t < K) ? (K - t + r) : (r >= t - K ? r - (t - K) : -1);
    float4 factor = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (l >= 0) {
        float4 s = *reinterpret_cast<const float4*>(scale + (long long)l * d + c);
        factor.x = __fadd_rn(factor.x, s.x);
        factor.y = __fadd_rn(factor.y, s.y);
        factor.z = __fadd_rn(factor.z, s.z);
        factor.w = __fadd_rn(factor.w, s.w);
    }
    if (rrx >= 0) {
        float4 s = *reinterpret_cast<const float4*>(scale + (long long)(K + rrx) * d + c);
        factor.x = __fadd_rn(factor.x, s.x);
        factor.y = __fadd_rn(factor.y, s.y);
        factor.z = __fadd_rn(factor.z, s.z);
        factor.w = __fadd_rn(factor.w, s.w);
    }
    float4 o;
    o.x = d_swoosh_r(__fadd_rn(a.x, __fmul_rn(b.x, factor.x)));
    o.y = d_swoosh_r(__fadd_rn(a.y, __fmul_rn(b.y, factor.y)));
    o.z = d_swoosh_r(__fadd_rn(a.z, __fmul_rn(b.z, factor.z)));
    o.w = d_swoosh_r(__fadd_rn(a.w, __fmul_rn(b.w, factor.w)));
    *reinterpret_cast<float4*>(out + (long long)r * d + c) = o;
}
/* 2-channel vector variant for small time/channel shapes where 4-channel blocks under-fill the GPU. */
template <int LP>
__global__ void k_conv_dw_swoosh_fast2(const float* __restrict__ pad, int t, int d,
                                       const float* __restrict__ causal_w,
                                       const float* __restrict__ causal_b,
                                       const float* __restrict__ chunk_w,
                                       const float* __restrict__ chunk_b,
                                       const float* __restrict__ scale, float* __restrict__ out) {
    constexpr int K = 2 * LP + 1;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int c2 = d >> 1;
    long long n = (long long)t * c2;
    if (idx >= n) return;
    int r = (int)(idx / c2);
    int c = (int)(idx % c2) * 2;
    float2 a = *reinterpret_cast<const float2*>(causal_b + c);
    float2 b = *reinterpret_cast<const float2*>(chunk_b + c);
#pragma unroll
    for (int u = 0; u <= LP; ++u) {
        float2 w = *reinterpret_cast<const float2*>(causal_w + (long long)u * d + c);
        float2 v = *reinterpret_cast<const float2*>(pad + (long long)(r + u) * d + c);
        a.x = __fadd_rn(a.x, __fmul_rn(w.x, v.x));
        a.y = __fadd_rn(a.y, __fmul_rn(w.y, v.y));
    }
#pragma unroll
    for (int u = 0; u < K; ++u) {
        float2 w = *reinterpret_cast<const float2*>(chunk_w + (long long)u * d + c);
        float2 v = *reinterpret_cast<const float2*>(pad + (long long)(r + u) * d + c);
        b.x = __fadd_rn(b.x, __fmul_rn(w.x, v.x));
        b.y = __fadd_rn(b.y, __fmul_rn(w.y, v.y));
    }
    int l = (t < K) ? r : (r < K ? r : -1);
    int rrx = (t < K) ? (K - t + r) : (r >= t - K ? r - (t - K) : -1);
    float2 factor = make_float2(1.0f, 1.0f);
    if (l >= 0) {
        float2 s = *reinterpret_cast<const float2*>(scale + (long long)l * d + c);
        factor.x = __fadd_rn(factor.x, s.x);
        factor.y = __fadd_rn(factor.y, s.y);
    }
    if (rrx >= 0) {
        float2 s = *reinterpret_cast<const float2*>(scale + (long long)(K + rrx) * d + c);
        factor.x = __fadd_rn(factor.x, s.x);
        factor.y = __fadd_rn(factor.y, s.y);
    }
    float2 o;
    o.x = d_swoosh_r(__fadd_rn(a.x, __fmul_rn(b.x, factor.x)));
    o.y = d_swoosh_r(__fadd_rn(a.y, __fmul_rn(b.y, factor.y)));
    *reinterpret_cast<float2*>(out + (long long)r * d + c) = o;
}
__global__ void k_convnext_dw(const float* rows, int t, const float* dw_w, const float* dw_b,
                              float* out) {
    /* One thread owns all 19 frequency bins for one (time, channel): each input row is read once
       per dt and reused across all frequency taps. */
    int tid = threadIdx.x;
    int c = tid & 127;
    int i = (int)blockIdx.x * 2 + (tid >> 7);
    if (i >= t) return;
    float acc[19];
#pragma unroll
    for (int f = 0; f < 19; ++f) acc[f] = dw_b[c];
    for (int dt = 0; dt < 7; ++dt) {
        float x[19];
        const float* rp = rows + (long long)((i + dt) * 19) * 128 + c;
#pragma unroll
        for (int f = 0; f < 19; ++f) x[f] = rp[f * 128];
        float w[7];
#pragma unroll
        for (int df = 0; df < 7; ++df) w[df] = dw_w[(dt * 7 + df) * 128 + c];
#pragma unroll
        for (int f = 0; f < 19; ++f) {
#pragma unroll
            for (int df = 0; df < 7; ++df) {
                int ff = f + df - 3;
                if (ff >= 0 && ff < 19)
                    acc[f] = __fadd_rn(acc[f], __fmul_rn(w[df], x[ff]));
            }
        }
    }
    float* op = out + (long long)i * (19 * 128) + c;
#pragma unroll
    for (int f = 0; f < 19; ++f) op[f * 128] = acc[f];
}
__global__ void k_im2col_conv3(const float* x, int t, int f, int cin, int st, int sf, int pf,
                               int to, int fo, float* col) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long cols = (long long)9 * cin;
    long long n = (long long)to * fo * cols;
    if (idx >= n) return;
    int row = (int)(idx / cols);
    int colidx = (int)(idx % cols);
    int i = row / fo;
    int j = row % fo;
    int tap = colidx / cin;
    int ci = colidx % cin;
    int a = tap / 3;
    int b = tap % 3;
    int tt = i * st + a;
    int ff = j * sf + b - pf;
    float v = 0.0f;
    if (ff >= 0 && ff < f && tt >= 0 && tt < t) {
        v = x[((long long)tt * f + ff) * cin + ci];
    }
    col[idx] = v;
}
__global__ void k_attn_pos_softmax(float* wts, const float* y, int wstride, int qdim, int heads,
                                   int pd, int t, int tk, int wsstride, const float* p, int np) {
    extern __shared__ float sh[];
    int rowid = blockIdx.x;
    int h = rowid / t;
    int i = rowid % t;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    float* row = wts + (long long)rowid * wsstride;
    const float* yrow = y + (long long)i * wstride;
    const float* pq = yrow + 2 * qdim + h * pd;
    for (int j = tid; j < tk; j += bdim) {
        float v = row[j];
        int n = t - 1 - i + j;
        const float* pn = p + (long long)n * (heads * pd) + h * pd;
        for (int c = 0; c < pd; ++c) v = __fadd_rn(v, __fmul_rn(pq[c], pn[c]));
        row[j] = v;
    }
    __syncthreads();
    float mx = -3.402823466e+38f;
    for (int j = tid; j < tk; j += bdim) {
        float v = row[j];
        if (v > mx) mx = v;
    }
    sh[tid] = mx;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float o = sh[tid + s];
            if (o > sh[tid]) sh[tid] = o;
        }
        __syncthreads();
    }
    float maxv = sh[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j < tk; j += bdim) {
        float e = d_fexp(__fsub_rn(row[j], maxv));
        row[j] = e;
        sum = __fadd_rn(sum, e);
    }
    sh[tid] = sum;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = __fadd_rn(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    float inv = __fdiv_rn(1.0f, sh[0]);
    for (int j = tid; j < tk; j += bdim) row[j] = __fmul_rn(row[j], inv);
}
template <int MAXE>
__global__ void __launch_bounds__(128) k_attn_pos_softmax_fast(
    float* __restrict__ wts, const float* __restrict__ y, int wstride, int qdim, int heads,
    int pd, int t, int tk, int wsstride, const float* __restrict__ p, int np) {
    __shared__ float sh[128];
    __shared__ float shm[4];
    int rowid = blockIdx.x;
    int h = rowid / t;
    int i = rowid - h * t;
    int tid = threadIdx.x;
    float* row = wts + (long long)rowid * wsstride;
    const float* yrow = y + (long long)i * wstride;
    const float* pq = yrow + 2 * qdim + h * pd;
    float v[MAXE];
    float mx = -3.402823466e+38f;
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int j = tid + e * 128;
        if (j < tk) {
            float x = row[j];
            int n = t - 1 - i + j;
            const float* pn = p + (long long)n * (heads * pd) + h * pd;
            for (int c = 0; c < pd; ++c) x = __fadd_rn(x, __fmul_rn(pq[c], pn[c]));
            v[e] = x;
            if (x > mx) mx = x;
        }
    }
    float wm = mx;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, wm, off);
        if (o > wm) wm = o;
    }
    if ((tid & 31) == 0) shm[tid >> 5] = wm;
    __syncthreads();
    float maxv = shm[0];
    if (shm[1] > maxv) maxv = shm[1];
    if (shm[2] > maxv) maxv = shm[2];
    if (shm[3] > maxv) maxv = shm[3];
    float sum = 0.0f;
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int j = tid + e * 128;
        if (j < tk) {
            float ev = d_fexp(__fsub_rn(v[e], maxv));
            v[e] = ev;
            sum = __fadd_rn(sum, ev);
        }
    }
    sh[tid] = sum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = __fadd_rn(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    float inv = __fdiv_rn(1.0f, sh[0]);
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int j = tid + e * 128;
        if (j < tk) row[j] = __fmul_rn(v[e], inv);
    }
}
/* Long-context cached variant (2048 < tk <= 4096) ported from the Vulkan
 * 256-thread attn_pos_softmax256 shader, using CUDA warp-shuffle reductions. */
template <int MAXE>
__global__ void __launch_bounds__(256) k_attn_pos_softmax_fast256(
    float* __restrict__ wts, const float* __restrict__ y, int wstride, int qdim, int heads,
    int pd, int t, int tk, int wsstride, const float* __restrict__ p, int np) {
    __shared__ float shm[8];
    __shared__ float shs[8];
    int rowid = blockIdx.x;
    int h = rowid / t;
    int i = rowid - h * t;
    int tid = threadIdx.x;
    float* row = wts + (long long)rowid * wsstride;
    const float* yrow = y + (long long)i * wstride;
    const float* pq = yrow + 2 * qdim + h * pd;
    float v[MAXE];
    float mx = -3.402823466e+38f;
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int j = tid + e * 256;
        if (j < tk) {
            float x = row[j];
            int n = t - 1 - i + j;
            const float* pn = p + (long long)n * (heads * pd) + h * pd;
            for (int c = 0; c < pd; ++c) x = __fadd_rn(x, __fmul_rn(pq[c], pn[c]));
            v[e] = x;
            if (x > mx) mx = x;
        }
    }
    float wm = mx;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, wm, off);
        if (o > wm) wm = o;
    }
    if ((tid & 31) == 0) shm[tid >> 5] = wm;
    __syncthreads();
    float maxv = shm[0];
#pragma unroll
    for (int k = 1; k < 8; ++k)
        if (shm[k] > maxv) maxv = shm[k];
    float sum = 0.0f;
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int j = tid + e * 256;
        if (j < tk) {
            float ev = d_fexp(__fsub_rn(v[e], maxv));
            v[e] = ev;
            sum = __fadd_rn(sum, ev);
        }
    }
    float ws = sum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ws = __fadd_rn(ws, __shfl_down_sync(0xffffffffu, ws, off));
    if ((tid & 31) == 0) shs[tid >> 5] = ws;
    __syncthreads();
    float tot = shs[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) tot = __fadd_rn(tot, shs[k]);
    float inv = __fdiv_rn(1.0f, tot);
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int j = tid + e * 256;
        if (j < tk) row[j] = __fmul_rn(v[e], inv);
    }
}
__global__ void k_nonlin_gate(const float* z, int t, int hid, float* xs) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)t * hid;
    if (idx >= n) return;
    int i = (int)(idx / hid);
    int c = (int)(idx % hid);
    const float* zr = z + (long long)i * 3 * hid;
    xs[idx] = __fmul_rn(zr[hid + c], d_tanh(zr[c]));
}
__global__ void k_nonlin_gate_tail(float* o, const float* z, int t, int hid) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)t * hid;
    if (idx >= n) return;
    int i = (int)(idx / hid);
    int c = (int)(idx % hid);
    const float* zr = z + (long long)i * 3 * hid;
    o[idx] = __fmul_rn(o[idx], zr[2 * hid + c]);
}

/* --------------------------------------------------------------------------------------------- */
/* host structures                                                                                */

struct DLinear {
    int kind = 0;
    int n = 0, k = 0, group = 0;
    const int8_t* wq = nullptr;
    const float* wf = nullptr;
    const float* ws = nullptr;
    const float* bias = nullptr;
};
struct DAttn {
    DLinear in_proj, pos;
    int heads = 0, qd = 0, pd = 0;
};
struct DFF {
    DLinear inp, out;
};
struct DSelfAttn {
    DLinear inp, out;
    int heads = 0;
};
struct DNonlin {
    DLinear inp, out;
    int hid = 0;
};
struct DConv {
    DLinear inp, out;
    int dim = 0, kernel = 0;
    const float *causal_w = nullptr, *causal_b = nullptr, *chunk_w = nullptr, *chunk_b = nullptr,
                *scale = nullptr;
};
struct DLayer {
    DAttn attn;
    DFF ff1, ff2, ff3;
    DNonlin nonlin;
    DSelfAttn sa1, sa2;
    DConv conv1, conv2;
    const float* norm_bias = nullptr;
    float norm_scale = 1.0f;
    const float *bypass = nullptr, *bypass_mid = nullptr;
};
struct DStack {
    int dim = 0, ds = 1;
    const float* down = nullptr;
    int down_len = 0;
    const float* combine = nullptr;
    Vec<DLayer> layers;
};
struct DEmbed {
    DLinear c0, c1, c2, pw1, pw2, out;
    const float *dw_w = nullptr, *dw_b = nullptr, *norm_bias = nullptr;
    float norm_scale = 1.0f;
};

struct Arena {
    char* base = nullptr;
    size_t cap = 0, used = 0;
};

struct Encoder {
    DEmbed embed;
    bool has_embed = false;
    Vec<DStack*> stacks;
    int d0 = 0, pos_dim = 0, n_langs = 0, enc_dim = 0, out_down_len = 0;
    const float* lang_vec = nullptr;
    const float* out_down = nullptr;
    Vec<void*> allocs;
    Arena arena;
    Vec<float> out_host;
    int scratch_m = 0, scratch_ng = 0, scratch_k = 0;
    int8_t* scratch_q = nullptr;
    float* scratch_s = nullptr;
    size_t scratch_cap_q = 0, scratch_cap_s = 0;
    float* pin = nullptr;
    size_t pin_cap = 0;
    cudaEvent_t done_ev = nullptr;
    float* async_out = nullptr;
    int async_out_t = 0, async_out_d = 0;
    bool async_pending = false;
    /* Repeated (t, lang) encodes replay a captured CUDA graph, mirroring the
       Vulkan backend's recorded command-graph cache. */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    int graph_t = -1, graph_lang = -1;
    bool graph_ready = false;
    float* graph_out = nullptr;
    int graph_out_t = 0, graph_out_d = 0;
};

static cudaStream_t g_stream = nullptr;

static bool graph_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("TINYASR_CUDA_GRAPH");
        v = !(e && e[0] == '0');
    }
    return v != 0;
}

static float* ensure_pin(Encoder* e, size_t floats) {
    if (floats > e->pin_cap) {
        size_t cap = e->pin_cap ? e->pin_cap : (4u << 20);
        while (cap < floats) cap *= 2;
        if (e->pin) cudaFreeHost(e->pin);
        CK(cudaHostAlloc((void**)&e->pin, cap * sizeof(float), cudaHostAllocDefault));
        e->pin_cap = cap;
    }
    return e->pin;
}

template <typename T>
static T* dev_alloc(Encoder* e, size_t count, bool track = true) {
    T* p = nullptr;
    CK(cudaMalloc((void**)&p, count * sizeof(T)));
    if (track) e->allocs.push(p);
    return p;
}

template <typename T>
static T* dev_upload(Encoder* e, const T* src, size_t count) {
    T* p = dev_alloc<T>(e, count > 0 ? count : 1);
    if (count > 0) CK(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

static DLinear upload_linear(Encoder* e, const GpuLinearDesc& d) {
    DLinear l;
    l.kind = d.kind;
    l.n = d.n;
    l.k = d.k;
    l.group = d.group;
    if (d.kind == 0) {
        if (d.n <= 0 || d.k <= 0) throw CudaError{"bad f32 linear dims"};
        l.wf = dev_upload(e, d.wf, (size_t)d.n * d.k);
    } else {
        if (d.n <= 0 || d.k <= 0 || d.group <= 0 || d.k % d.group != 0)
            throw CudaError{"bad quant linear dims"};
        if (d.group % 32 != 0) throw CudaError{"quant group must be a multiple of 32"};
        l.wq = dev_upload(e, d.wq, (size_t)d.n * d.k);
        l.ws = dev_upload(e, d.ws, (size_t)d.n * (d.k / d.group));
    }
    if (d.bias) l.bias = dev_upload(e, d.bias, (size_t)d.n);
    return l;
}

static DFF upload_ff(Encoder* e, const GpuFFDesc& d) {
    DFF f;
    f.inp = upload_linear(e, d.inp);
    f.out = upload_linear(e, d.out);
    return f;
}
static DSelfAttn upload_sa(Encoder* e, const GpuSelfAttnDesc& d) {
    DSelfAttn s;
    s.inp = upload_linear(e, d.inp);
    s.out = upload_linear(e, d.out);
    s.heads = d.heads;
    return s;
}
static DAttn upload_attn(Encoder* e, const GpuAttnDesc& d) {
    DAttn a;
    a.in_proj = upload_linear(e, d.in_proj);
    a.pos = upload_linear(e, d.pos);
    a.heads = d.heads;
    a.qd = d.qd;
    a.pd = d.pd;
    return a;
}
static DNonlin upload_nonlin(Encoder* e, const GpuNonlinDesc& d) {
    DNonlin n;
    n.inp = upload_linear(e, d.inp);
    n.out = upload_linear(e, d.out);
    n.hid = d.hid;
    return n;
}
static DConv upload_conv(Encoder* e, const GpuConvDesc& d) {
    DConv c;
    c.inp = upload_linear(e, d.inp);
    c.out = upload_linear(e, d.out);
    c.dim = d.dim;
    c.kernel = d.kernel;
    c.causal_w = dev_upload(e, d.causal_w, (size_t)(d.kernel / 2 + 1) * d.dim);
    c.causal_b = dev_upload(e, d.causal_b, (size_t)d.dim);
    c.chunk_w = dev_upload(e, d.chunk_w, (size_t)d.kernel * d.dim);
    c.chunk_b = dev_upload(e, d.chunk_b, (size_t)d.dim);
    c.scale = dev_upload(e, d.scale, (size_t)2 * d.kernel * d.dim);
    return c;
}

static void* arena_alloc(Arena& a, size_t bytes) {
    size_t m = (a.used + 255) & ~(size_t)255;
    if (m + bytes > a.cap) {
        throw CudaError{"cuda workspace exhausted"};
    }
    void* p = a.base + m;
    a.used = m + bytes;
    return p;
}

/* --------------------------------------------------------------------------------------------- */
/* encode helpers                                                                                 */

template <int ACT, bool RES>
static void launch_gemm_f32_nt(const float* A, int lda, int aoff, const float* B, int ldb, int boff,
                               const float* bias, float* C, int ldc, int coff, int m, int n, int k,
                               const float* residual, int abatch_off, int bbatch_off,
                               long long c_batch_stride, bool batch_on, int batch) {
    int mb = (m + 63) / 64;
    int nb64 = (n + 63) / 64;
    bool aligned = ((lda | ldb | aoff | boff | abatch_off | bbatch_off) & 3) == 0;
    if (aligned) {
        bool use32 = n <= 32 || ((long long)nb64 * mb * (batch_on ? batch : 1) < 36);
        if (use32) {
            dim3 g((n + 31) / 32, mb, batch);
            k_gemm_f32_nt32<ACT, RES><<<g, dim3(8, 16), 0, g_stream>>>(
                A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off,
                bbatch_off, c_batch_stride);
        } else {
            dim3 g(nb64, mb, batch);
            k_gemm_f32_nt<ACT, RES><<<g, dim3(16, 16), 0, g_stream>>>(
                A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off,
                bbatch_off, c_batch_stride);
        }
    } else {
        dim3 g(nb64, mb, batch);
        k_gemm_f32_nt_legacy<ACT, RES><<<g, dim3(16, 16), 0, g_stream>>>(
            A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off,
            bbatch_off, c_batch_stride);
    }
    CK(cudaGetLastError());
}
static void run_gemm_f32_nt(const float* A, int lda, int aoff, const float* B, int ldb, int boff,
                            const float* bias, float* C, int ldc, int coff, int m, int n, int k,
                            const float* residual = nullptr, int act = 0, int batch = 1,
                            int abatch_off = 0, int bbatch_off = 0, long long c_batch_stride = 0) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    bool batch_on = batch > 1;
    if (residual) launch_gemm_f32_nt<0, true>(A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off, bbatch_off, c_batch_stride, batch_on, batch);
    else if (act == 1) launch_gemm_f32_nt<1, false>(A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off, bbatch_off, c_batch_stride, batch_on, batch);
    else if (act == 2) launch_gemm_f32_nt<2, false>(A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off, bbatch_off, c_batch_stride, batch_on, batch);
    else launch_gemm_f32_nt<0, false>(A, lda, aoff, B, ldb, boff, bias, C, ldc, coff, m, n, k, residual, abatch_off, bbatch_off, c_batch_stride, batch_on, batch);
}
static void run_gemm_f32_nn(const float* A, int lda, const float* B, int ldb, int boff, float* C,
                            int ldc, int coff, int m, int n, int k, int batch = 1,
                            int abatch_off = 0, int bbatch_off = 0, int cbatch_off = 0,
                            const float* mul = nullptr, int mul_stride = 0, int mul_off = 0) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    int mb = (m + 63) / 64;
    int nb64 = (n + 63) / 64;
    bool aligned = ((lda | ldb | boff | abatch_off | bbatch_off) & 3) == 0;
    if (aligned) {
        bool use32 = n <= 32 || ((long long)nb64 * mb * batch < 36);
        if (use32) {
            dim3 g((n + 31) / 32, mb, batch);
            if (mul)
                k_gemm_f32_nn32<true><<<g, dim3(8, 16), 0, g_stream>>>(
                    A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off, bbatch_off,
                    cbatch_off, mul, mul_stride, mul_off);
            else
                k_gemm_f32_nn32<false><<<g, dim3(8, 16), 0, g_stream>>>(
                    A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off, bbatch_off,
                    cbatch_off, mul, mul_stride, mul_off);
        } else {
            dim3 g(nb64, mb, batch);
            if (mul)
                k_gemm_f32_nn<true><<<g, dim3(16, 16), 0, g_stream>>>(
                    A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off, bbatch_off,
                    cbatch_off, mul, mul_stride, mul_off);
            else
                k_gemm_f32_nn<false><<<g, dim3(16, 16), 0, g_stream>>>(
                    A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off, bbatch_off,
                    cbatch_off, mul, mul_stride, mul_off);
        }
    } else if (mul) {
        dim3 g(nb64, mb, batch);
        k_gemm_f32_nn_legacy<true><<<g, dim3(16, 16), 0, g_stream>>>(
            A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off, bbatch_off, cbatch_off,
            mul, mul_stride, mul_off);
    } else {
        dim3 g(nb64, mb, batch);
        k_gemm_f32_nn_legacy<false><<<g, dim3(16, 16), 0, g_stream>>>(
            A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off, bbatch_off, cbatch_off,
            mul, mul_stride, mul_off);
    }
    CK(cudaGetLastError());
}
static void run_gemm_f32_nn16(const float* A, int lda, const float* B, int ldb, int boff, float* C,
                              int ldc, int coff, int m, int n, int k, int batch = 1,
                              int abatch_off = 0, int bbatch_off = 0, int cbatch_off = 0) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    dim3 grid(1, (m + 63) / 64, batch);
    bool aligned = ((lda | ldb | boff | abatch_off | bbatch_off) & 3) == 0;
    if (aligned)
        k_gemm_f32_nn16<<<grid, 128, 0, g_stream>>>(A, lda, B, ldb, boff, C, ldc, coff, m, n, k, abatch_off,
                                       bbatch_off, cbatch_off, nullptr, 0, 0);
    else
        k_gemm_f32_nn16_legacy<<<grid, 128, 0, g_stream>>>(A, lda, B, ldb, boff, C, ldc, coff, m, n, k,
                                              abatch_off, bbatch_off, cbatch_off, nullptr, 0, 0);
    CK(cudaGetLastError());
}

template <int BN, int TILE_N, int MT, int STAGES, int MINB, int ACT, bool RES, bool BYPASS>
static void launch_quant_gemm(dim3 grid, const int8_t* aq, const float* as, const DLinear& L,
                              int m, const float* residual, const float* orig, const float* bypass,
                              float* out) {
    constexpr int NTHREADS = (64 / (16 * MT)) * (BN / TILE_N) * 32;
    int ng = L.k / L.group;
    size_t smem = (size_t)STAGES * (QG_BM + BN) * QG_STRIDE +
                  (size_t)(QG_BM + BN) * ng * sizeof(float);
    if (smem > 48 * 1024) {
        static size_t configured = 0;
        if (smem > configured) {
            CK(cudaFuncSetAttribute(k_quant_gemm<BN, TILE_N, MT, STAGES, MINB, ACT, RES, BYPASS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
            configured = smem;
        }
    }
    k_quant_gemm<BN, TILE_N, MT, STAGES, MINB, ACT, RES, BYPASS><<<grid, NTHREADS, smem, g_stream>>>(
        aq, as, L.wq, L.ws, L.bias, m, L.n, L.k, L.group, residual, orig, bypass, out);
    CK(cudaGetLastError());
}

template <int BN, int TILE_N, int MT, int STAGES, int MINB>
static void dispatch_quant_gemm_mt(dim3 grid, const int8_t* aq, const float* as, const DLinear& L,
                                   int m, const float* residual, int act, float* out,
                                   const float* orig, const float* bypass) {
    if (bypass)
        launch_quant_gemm<BN, TILE_N, MT, STAGES, MINB, 0, true, true>(grid, aq, as, L, m, residual,
                                                                     orig, bypass, out);
    else if (residual)
        launch_quant_gemm<BN, TILE_N, MT, STAGES, MINB, 0, true, false>(grid, aq, as, L, m,
                                                                      residual, orig, bypass, out);
    else if (act == 1)
        launch_quant_gemm<BN, TILE_N, MT, STAGES, MINB, 1, false, false>(grid, aq, as, L, m,
                                                                       residual, orig, bypass, out);
    else if (act == 2)
        launch_quant_gemm<BN, TILE_N, MT, STAGES, MINB, 2, false, false>(grid, aq, as, L, m,
                                                                       residual, orig, bypass, out);
    else
        launch_quant_gemm<BN, TILE_N, MT, STAGES, MINB, 0, false, false>(grid, aq, as, L, m,
                                                                       residual, orig, bypass, out);
}

template <int BN, int TILE_N, int MINB>
static void dispatch_quant_gemm(dim3 grid, const int8_t* aq, const float* as, const DLinear& L,
                                int m, const float* residual, int act, float* out,
                                const float* orig = nullptr, const float* bypass = nullptr) {
    constexpr int MT = 1;
    constexpr int NTH = (64 / 16) * (BN / TILE_N) * 32;
    constexpr int MB1 = NTH >= 512 ? 1 : 2;
    int ng = L.k / L.group;
    if (BN <= 32 && (size_t)8 * (64 + BN) * QG_STRIDE + (size_t)(64 + BN) * ng * 4 <= 48 * 1024)
        dispatch_quant_gemm_mt<BN, TILE_N, MT, 8, MB1>(grid, aq, as, L, m, residual, act, out, orig,
                                                       bypass);
    else
        dispatch_quant_gemm_mt<BN, TILE_N, MT, 4, MB1>(grid, aq, as, L, m, residual, act, out, orig,
                                                       bypass);
}

static int qg_thresh() { return 32; }

static float* quant_gemm_apply(Encoder* e, Arena& A, const DLinear& L, int m, const int8_t* aq,
                               const float* as, const float* residual, int act, float* out_override,
                               const float* orig, const float* bypass) {
    float* out = out_override ? out_override
                              : (float*)arena_alloc(A, (size_t)m * L.n * sizeof(float));
    int mb = (m + QG_BM - 1) / QG_BM;
    int nb64 = (L.n + 63) / 64;
    int nb128 = (L.n + 127) / 128;
    bool use128 = L.n >= 128 && nb128 * 192 < nb64 * 128 && mb * nb128 >= 32;
    if (use128) {
        dim3 grid(nb128, mb);
        dispatch_quant_gemm<128, 32, 2>(grid, aq, as, L, m, residual, act, out, orig, bypass);
    } else if (mb * nb64 >= qg_thresh()) {
        dim3 grid(nb64, mb);
        dispatch_quant_gemm<64, 16, 2>(grid, aq, as, L, m, residual, act, out, orig, bypass);
    } else if (mb * ((L.n + 31) / 32) >= qg_thresh()) {
        dim3 grid((L.n + 31) / 32, mb);
        dispatch_quant_gemm<32, 16, 4>(grid, aq, as, L, m, residual, act, out, orig, bypass);
    } else {
        dim3 grid((L.n + 15) / 16, mb);
        dispatch_quant_gemm<16, 8, 4>(grid, aq, as, L, m, residual, act, out, orig, bypass);
    }
    return out;
}

static float* linear_apply_ex(Encoder* e, Arena& A, const DLinear& L, const float* x, int m,
                              float* out_override, const float* residual, int act,
                              const float* orig = nullptr, const float* bypass = nullptr) {
    float* out = out_override ? out_override
                              : (float*)arena_alloc(A, (size_t)m * L.n * sizeof(float));
    if (L.kind == 0) {
        run_gemm_f32_nt(x, L.k, 0, L.wf, L.k, 0, L.bias, out, L.n, 0, m, L.n, L.k,
                        residual, act);
        return out;
    }
    int ng = L.k / L.group;
    size_t need_q = (size_t)m * L.k;
    size_t need_s = (size_t)m * ng;
    if (need_q > e->scratch_cap_q || need_s > e->scratch_cap_s)
        throw CudaError{"quant scratch buffer too small"};
    int blocks = (m * ng + 3) / 4;
    switch (L.group) {
        case 32: k_quant_act_fixed<1><<<blocks, 128, 0, g_stream>>>(x, m, L.k, L.group, ng, e->scratch_q, e->scratch_s); break;
        case 64: k_quant_act_fixed<2><<<blocks, 128, 0, g_stream>>>(x, m, L.k, L.group, ng, e->scratch_q, e->scratch_s); break;
        case 128: k_quant_act_fixed<4><<<blocks, 128, 0, g_stream>>>(x, m, L.k, L.group, ng, e->scratch_q, e->scratch_s); break;
        case 288: k_quant_act_fixed<9><<<blocks, 128, 0, g_stream>>>(x, m, L.k, L.group, ng, e->scratch_q, e->scratch_s); break;
        case 384: k_quant_act_fixed<12><<<blocks, 128, 0, g_stream>>>(x, m, L.k, L.group, ng, e->scratch_q, e->scratch_s); break;
        default: k_quant_act<<<blocks, 128, 0, g_stream>>>(x, m, L.k, L.group, ng, e->scratch_q, e->scratch_s); break;
    }
    CK(cudaGetLastError());
    return quant_gemm_apply(e, A, L, m, e->scratch_q, e->scratch_s, residual, act, out, orig,
                            bypass);
}

static float* linear_apply(Encoder* e, Arena& A, const DLinear& L, const float* x, int m) {
    return linear_apply_ex(e, A, L, x, m, nullptr, nullptr, 0);
}
static float* linear_apply_pos(Encoder* e, Arena& A, const DLinear& L, const float* x, int m) {
    return linear_apply(e, A, L, x, m);
}

static void run_layer(Encoder* e, Arena& A, const DLayer& L, float* xin, int t, const float* pe,
                      int pos_dim) {
    size_t mark = A.used;
    bool pf = cprof_on();
    double pt0 = 0;
    if (pf) { CK(cudaDeviceSynchronize()); pt0 = cnow_ms(); }
    int dim = L.ff1.inp.k;
    const float* orig = xin;
    float* x = xin;

    /* attention */
    const DAttn& at = L.attn;
    int heads = at.heads;
    int qd = at.qd;
    int pd = at.pd;
    int qdim = heads * qd;
    int wstride = 2 * qdim + heads * pd;
    float* y = linear_apply(e, A, at.in_proj, x, t);
    int tk = t;
    int wpad = (tk + 3) & ~3;
    int np = 2 * t - 1;
    float* wts = (float*)arena_alloc(A, (size_t)heads * t * wpad * sizeof(float));
    run_gemm_f32_nt(y, wstride, 0, y, wstride, qdim, nullptr, wts, wpad, 0, t, tk, qd, nullptr, 0,
                    heads, qd, qd, (long long)t * wpad);
    float* p = linear_apply_pos(e, A, at.pos, pe, np);
    {
        int nrow = heads * t;
        int maxe = (tk + 127) / 128;
        if (maxe <= 16) {
            if (maxe <= 1)
                k_attn_pos_softmax_fast<1><<<nrow, 128, 0, g_stream>>>(wts, y, wstride, qdim, heads, pd, t, tk,
                                                          wpad, p, np);
            else if (maxe <= 2)
                k_attn_pos_softmax_fast<2><<<nrow, 128, 0, g_stream>>>(wts, y, wstride, qdim, heads, pd, t, tk,
                                                          wpad, p, np);
            else if (maxe <= 4)
                k_attn_pos_softmax_fast<4><<<nrow, 128, 0, g_stream>>>(wts, y, wstride, qdim, heads, pd, t, tk,
                                                          wpad, p, np);
            else if (maxe <= 8)
                k_attn_pos_softmax_fast<8><<<nrow, 128, 0, g_stream>>>(wts, y, wstride, qdim, heads, pd, t, tk,
                                                          wpad, p, np);
            else
                k_attn_pos_softmax_fast<16><<<nrow, 128, 0, g_stream>>>(wts, y, wstride, qdim, heads, pd, t, tk,
                                                           wpad, p, np);
        } else if (tk <= 4096) {
            int maxe256 = (tk + 255) / 256;
            if (maxe256 <= 10)
                k_attn_pos_softmax_fast256<10><<<nrow, 256, 0, g_stream>>>(
                    wts, y, wstride, qdim, heads, pd, t, tk, wpad, p, np);
            else if (maxe256 <= 12)
                k_attn_pos_softmax_fast256<12><<<nrow, 256, 0, g_stream>>>(
                    wts, y, wstride, qdim, heads, pd, t, tk, wpad, p, np);
            else
                k_attn_pos_softmax_fast256<16><<<nrow, 256, 0, g_stream>>>(
                    wts, y, wstride, qdim, heads, pd, t, tk, wpad, p, np);
        } else {
            dim3 grid(nrow);
            int bdim = 128;
            k_attn_pos_softmax<<<grid, bdim, bdim * sizeof(float), g_stream>>>(
                wts, y, wstride, qdim, heads, pd, t, tk, wpad, p, np);
        }
        CK(cudaGetLastError());
    }
    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[0] += tn - pt0; pt0 = tn; }

    /* ff1: in_proj + swoosh_l fused in epilogue, out_proj + residual add fused */
    {
        float* h = linear_apply_ex(e, A, L.ff1.inp, x, t, nullptr, nullptr, 1);
        x = linear_apply_ex(e, A, L.ff1.out, h, t, nullptr, x, 0);
    }

    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[1] += tn - pt0; pt0 = tn; }

    /* nonlinear attention */
    {
        int hid = L.nonlin.hid;
        float* z = linear_apply(e, A, L.nonlin.inp, x, t);
        float* xs = (float*)arena_alloc(A, (size_t)tk * hid * sizeof(float));
        k_nonlin_gate<<<((t * hid + 255) / 256), 256, 0, g_stream>>>(z, t, hid, xs);
        CK(cudaGetLastError());
        float* o = (float*)arena_alloc(A, (size_t)t * hid * sizeof(float));
        run_gemm_f32_nn(wts, wpad, xs, hid, 0, o, hid, 0, t, hid, tk, 1, 0, 0, 0, z, 3 * hid,
                        2 * hid);
        x = linear_apply_ex(e, A, L.nonlin.out, o, t, nullptr, x, 0);
    }

    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[2] += tn - pt0; pt0 = tn; }

    /* self attention 1 */
    {
        const DSelfAttn& sa = L.sa1;
        int hv = sa.inp.n;
        int d = hv / sa.heads;
        float* v = linear_apply(e, A, sa.inp, x, t);
        float* o = (float*)arena_alloc(A, (size_t)t * hv * sizeof(float));
        if (d <= 16)
            run_gemm_f32_nn16(wts, wpad, v, hv, 0, o, hv, 0, t, d, tk, sa.heads, t * wpad, d, d);
        else
            run_gemm_f32_nn(wts, wpad, v, hv, 0, o, hv, 0, t, d, tk, sa.heads, t * wpad, d, d);
        x = linear_apply_ex(e, A, sa.out, o, t, nullptr, x, 0);
    }

    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[3] += tn - pt0; pt0 = tn; }

    /* conv1 */
    auto conv_add = [&](const DConv& cv) {
        int d = cv.dim;
        int k = cv.kernel;
        int lp = k / 2;
        float* z = linear_apply(e, A, cv.inp, x, t);
        float* pad = (float*)arena_alloc(A, (size_t)(t + 2 * lp) * d * sizeof(float));
        k_gate_pad<<<(((long long)(t + 2 * lp) * d + 255) / 256), 256, 0, g_stream>>>(z, t, d, lp, pad);
        CK(cudaGetLastError());
        float* yo = (float*)arena_alloc(A, (size_t)t * d * sizeof(float));
        if (k == 31 && (d & 3) == 0) {
            long long thr = (long long)t * (d >> 2);
            k_conv_dw_swoosh_fast<15><<<((thr + 255) / 256), 256, 0, g_stream>>>(
                pad, t, d, cv.causal_w, cv.causal_b, cv.chunk_w, cv.chunk_b, cv.scale, yo);
        } else if (k == 15 && (d & 1) == 0) {
            long long thr = (long long)t * (d >> 1);
            k_conv_dw_swoosh_fast2<7><<<((thr + 255) / 256), 256, 0, g_stream>>>(
                pad, t, d, cv.causal_w, cv.causal_b, cv.chunk_w, cv.chunk_b, cv.scale, yo);
        } else {
            k_conv_dw_swoosh<<<((t * d + 255) / 256), 256, 0, g_stream>>>(pad, t, d, k, lp, cv.causal_w,
                                                             cv.causal_b, cv.chunk_w, cv.chunk_b,
                                                             cv.scale, yo);
        }
        CK(cudaGetLastError());
        x = linear_apply_ex(e, A, cv.out, yo, t, nullptr, x, 0);
    };
    conv_add(L.conv1);

    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[4] += tn - pt0; pt0 = tn; }

    /* ff2, fused with the mid bypass when the output projection is quantized */
    {
        float* h = linear_apply_ex(e, A, L.ff2.inp, x, t, nullptr, nullptr, 1);
        if (L.ff2.out.kind == 1) {
            x = linear_apply_ex(e, A, L.ff2.out, h, t, nullptr, x, 0, xin, L.bypass_mid);
        } else {
            x = linear_apply_ex(e, A, L.ff2.out, h, t, nullptr, x, 0);
            k_bypass_inplace<<<((t * dim + 255) / 256), 256, 0, g_stream>>>(x, xin, L.bypass_mid, t, dim);
            CK(cudaGetLastError());
        }
    }

    /* self attention 2 */
    {
        const DSelfAttn& sa = L.sa2;
        int hv = sa.inp.n;
        int d = hv / sa.heads;
        float* v = linear_apply(e, A, sa.inp, x, t);
        float* o = (float*)arena_alloc(A, (size_t)t * hv * sizeof(float));
        if (d <= 16)
            run_gemm_f32_nn16(wts, wpad, v, hv, 0, o, hv, 0, t, d, tk, sa.heads, t * wpad, d, d);
        else
            run_gemm_f32_nn(wts, wpad, v, hv, 0, o, hv, 0, t, d, tk, sa.heads, t * wpad, d, d);
        x = linear_apply_ex(e, A, sa.out, o, t, nullptr, x, 0);
    }

    conv_add(L.conv2);

    /* ff3 */
    {
        float* h = linear_apply_ex(e, A, L.ff3.inp, x, t, nullptr, nullptr, 1);
        x = linear_apply_ex(e, A, L.ff3.out, h, t, nullptr, x, 0);
    }

    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[5] += tn - pt0; pt0 = tn; }

    /* fused BiasNorm + final bypass, written straight back to the layer buffer */
    k_biasnorm_bypass<<<t, 128, 128 * sizeof(float), g_stream>>>(x, L.norm_bias, t, dim, L.norm_scale, orig,
                                                       L.bypass, xin);
    CK(cudaGetLastError());
    if (pf) { CK(cudaDeviceSynchronize()); double tn = cnow_ms(); g_prof_t[6] += tn - pt0; }
    A.used = mark;
    (void)pos_dim;
}

static bool conv3(Encoder* e, Arena& A, const float* x, int t, int f, int cin, const DLinear& lin,
                  int st, int sf, int pf, int pad, float*& out, int& to_out, int& fo_out, int& nrows) {
    if (t < 3) return false;
    int to = (t - 3) / st + 1;
    int fo = (f + 2 * pf - 3) / sf + 1;
    if (to <= 0 || fo <= 0) return false;
    long long rows = (long long)to * fo;
    int full_rows = to + 2 * pad;
    long long total = (long long)full_rows * fo * lin.n;
    float* padded = (float*)arena_alloc(A, (size_t)total * sizeof(float));
    if (pad > 0) {
        CK(cudaMemsetAsync(padded, 0, (size_t)pad * fo * lin.n * sizeof(float), g_stream));
        CK(cudaMemsetAsync(padded + (size_t)(pad + to) * fo * lin.n, 0,
                           (size_t)pad * fo * lin.n * sizeof(float), g_stream));
    }
    if (lin.kind == 1 && cin == 32 && lin.k == 288 && lin.group == 288) {
        if ((size_t)rows * 288 > e->scratch_cap_q || (size_t)rows > e->scratch_cap_s)
            throw CudaError{"quant scratch buffer too small"};
        k_im2col_quant_c32<<<((int)rows + 3) / 4, 128, 0, g_stream>>>(x, t, f, st, sf, pf, to, fo, (int)rows,
                                                         e->scratch_q, e->scratch_s);
        CK(cudaGetLastError());
        quant_gemm_apply(e, A, lin, (int)rows, e->scratch_q, e->scratch_s, nullptr, 2,
                         padded + (size_t)pad * fo * lin.n, nullptr, nullptr);
    } else {
        int cols = 9 * cin;
        float* col = (float*)arena_alloc(A, (size_t)rows * cols * sizeof(float));
        long long ncol = rows * cols;
        k_im2col_conv3<<<((ncol + 255) / 256), 256, 0, g_stream>>>(x, t, f, cin, st, sf, pf, to, fo, col);
        CK(cudaGetLastError());
        /* linear + swoosh_r fused in epilogue, written straight into the computed rows */
        linear_apply_ex(e, A, lin, col, (int)rows, padded + (size_t)pad * fo * lin.n, nullptr, 2);
    }
    out = padded;
    to_out = to;
    fo_out = fo;
    nrows = full_rows;
    return true;
}

/* --------------------------------------------------------------------------------------------- */
/* C API                                                                                          */

extern "C" {

const char* tinyasr_gpu_last_error(void) { return g_err; }

void* tinyasr_gpu_new(void) {
    try {
        Encoder* e = new Encoder();
        size_t cap = (size_t)768 << 20;
        CK(cudaMalloc((void**)&e->arena.base, cap));
        if (!g_stream) CK(cudaStreamCreate(&g_stream));
        CK(cudaEventCreateWithFlags(&e->done_ev, cudaEventDisableTiming));
        e->arena.cap = cap;
        e->arena.used = 0;
        size_t pincap = (size_t)4 << 20;
        CK(cudaHostAlloc((void**)&e->pin, pincap * sizeof(float), cudaHostAllocDefault));
        e->pin_cap = pincap;
        return (void*)e;
    } catch (const CudaError& ex) {
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return nullptr;
    }
}

void tinyasr_gpu_free(void* enc) {
    if (!enc) return;
    Encoder* e = (Encoder*)enc;
    if (e->done_ev) {
        cudaEventSynchronize(e->done_ev);
        cudaEventDestroy(e->done_ev);
    }
    if (e->graph_exec) cudaGraphExecDestroy(e->graph_exec);
    if (e->graph) cudaGraphDestroy(e->graph);
    for (int i = 0; i < e->allocs.size(); ++i) cudaFree(e->allocs[i]);
    if (e->pin) cudaFreeHost(e->pin);
    if (e->arena.base) cudaFree(e->arena.base);
    for (int i = 0; i < e->stacks.size(); ++i) delete e->stacks[i];
    delete e;
}

int tinyasr_gpu_set_meta(void* enc, int d0, int pos_dim, int n_langs, int enc_dim, int out_down_len,
                         const float* lang_vec, const float* out_down) {
    try {
        Encoder* e = (Encoder*)enc;
        e->d0 = d0;
        e->pos_dim = pos_dim;
        e->n_langs = n_langs;
        e->enc_dim = enc_dim;
        e->out_down_len = out_down_len;
        e->lang_vec = dev_upload(e, lang_vec, (size_t)n_langs * d0);
        e->out_down = dev_upload(e, out_down, (size_t)out_down_len);
        return 1;
    } catch (const CudaError& ex) {
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return 0;
    }
}

int tinyasr_gpu_set_embed(void* enc, const GpuEmbedDesc* d) {
    try {
        Encoder* e = (Encoder*)enc;
        DEmbed& m = e->embed;
        m.c0 = upload_linear(e, d->c0);
        m.c1 = upload_linear(e, d->c1);
        m.c2 = upload_linear(e, d->c2);
        m.dw_w = dev_upload(e, d->dw_w, (size_t)7 * 7 * 128);
        m.dw_b = dev_upload(e, d->dw_b, (size_t)128);
        m.pw1 = upload_linear(e, d->pw1);
        m.pw2 = upload_linear(e, d->pw2);
        m.out = upload_linear(e, d->out);
        m.norm_bias = dev_upload(e, d->norm_bias, (size_t)e->d0);
        m.norm_scale = d->norm_scale;
        e->has_embed = true;
        return 1;
    } catch (const CudaError& ex) {
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return 0;
    }
}

void* tinyasr_gpu_add_stack(void* enc, int dim, int ds, const float* down, int down_len,
                            const float* combine) {
    try {
        Encoder* e = (Encoder*)enc;
        DStack* s = new DStack();
        s->dim = dim;
        s->ds = ds;
        s->down_len = down_len;
        s->down = down_len > 0 ? dev_upload(e, down, (size_t)down_len) : nullptr;
        s->combine = ds > 1 ? dev_upload(e, combine, (size_t)dim) : nullptr;
        e->stacks.push(s);
        return (void*)s;
    } catch (const CudaError& ex) {
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return nullptr;
    }
}

int tinyasr_gpu_stack_add_layer(void* enc, void* stack, const GpuLayerDesc* d) {
    try {
        Encoder* e = (Encoder*)enc;
        DStack* s = (DStack*)stack;
        DLayer l;
        l.attn = upload_attn(e, d->attn);
        l.ff1 = upload_ff(e, d->ff1);
        l.ff2 = upload_ff(e, d->ff2);
        l.ff3 = upload_ff(e, d->ff3);
        l.nonlin = upload_nonlin(e, d->nonlin);
        l.sa1 = upload_sa(e, d->sa1);
        l.sa2 = upload_sa(e, d->sa2);
        l.conv1 = upload_conv(e, d->conv1);
        l.conv2 = upload_conv(e, d->conv2);
        int dim = l.ff1.inp.k;
        l.norm_bias = dev_upload(e, d->norm_bias, (size_t)dim);
        l.norm_scale = d->norm_scale;
        l.bypass = dev_upload(e, d->bypass, (size_t)dim);
        l.bypass_mid = dev_upload(e, d->bypass_mid, (size_t)dim);
        s->layers.push(l);
        return 1;
    } catch (const CudaError& ex) {
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return 0;
    }
}

static int conv_embed_t2(int t_feats) {
    if (t_feats < 3) return 0;
    int to0 = t_feats - 2;
    if (to0 < 3) return 0;
    int to1 = (to0 - 3) / 2 + 1;
    if (to1 < 3) return 0;
    return to1 - 2;
}

static void scratch_bounds(const Encoder* e, int t_feats, int tc, size_t* need_q, size_t* need_s) {
    size_t nq = 1, ns = 1;
    auto consider = [&](const DLinear& L, long long rows) {
        if (L.kind == 1 && rows > 0) {
            size_t q = (size_t)rows * (size_t)L.k;
            size_t s = (size_t)rows * (size_t)(L.k / L.group);
            if (q > nq) nq = q;
            if (s > ns) ns = s;
        }
    };
    if (t_feats >= 3) {
        int to0 = t_feats - 2;
        int fo0 = 80;
        int to1 = to0 >= 3 ? (to0 - 3) / 2 + 1 : 0;
        int fo1 = (fo0 - 3) / 2 + 1;
        int to2 = to1 >= 3 ? to1 - 2 : 0;
        int fo2 = (fo1 - 3) / 2 + 1;
        const DEmbed& em = e->embed;
        consider(em.c0, (long long)to0 * fo0);
        consider(em.c1, (long long)to1 * fo1);
        consider(em.c2, (long long)to2 * fo2);
        long long m19 = (long long)to2 * 19;
        consider(em.pw1, m19);
        consider(em.pw2, m19);
        consider(em.out, to2);
        int tc_ = tc > 0 ? tc : to2;
        for (int si = 0; si < e->stacks.size(); ++si) {
            const DStack* st = e->stacks[si];
            int ds = st->ds;
            long long tl = ds == 1 ? tc_ : (tc_ + ds - 1) / ds;
            if (tl <= 0) continue;
            for (int li = 0; li < st->layers.size(); ++li) {
                const DLayer& l = st->layers[li];
                consider(l.attn.in_proj, tl);
                consider(l.attn.pos, 2 * tl - 1);
                consider(l.ff1.inp, tl);
                consider(l.ff1.out, tl);
                consider(l.ff2.inp, tl);
                consider(l.ff2.out, tl);
                consider(l.ff3.inp, tl);
                consider(l.ff3.out, tl);
                consider(l.nonlin.inp, tl);
                consider(l.nonlin.out, tl);
                consider(l.sa1.inp, tl);
                consider(l.sa1.out, tl);
                consider(l.sa2.inp, tl);
                consider(l.sa2.out, tl);
                consider(l.conv1.inp, tl);
                consider(l.conv1.out, tl);
                consider(l.conv2.inp, tl);
                consider(l.conv2.out, tl);
            }
        }
    }
    *need_q = nq;
    *need_s = ns;
}

static int gpu_encode_async(Encoder* e, const float* feats, int t_feats, int lang,
                            const float* const* pe_by_stack, int n_stacks) {
    try {
        if (!e->has_embed) throw CudaError{"encoder has no embed"};
        if (lang < 0 || lang >= e->n_langs) throw CudaError{"bad language index"};
        if ((int)e->stacks.size() != n_stacks) throw CudaError{"stack count mismatch"};
        if (e->async_pending) {
            CK(cudaEventSynchronize(e->done_ev));
            e->async_pending = false;
        }
        bool pf = cprof_on();
        bool use_graph = graph_enabled() && !pf;
        if (!use_graph || e->graph_t != t_feats || e->graph_lang != lang) {
            if (e->graph_exec) { cudaGraphExecDestroy(e->graph_exec); e->graph_exec = nullptr; }
            if (e->graph) { cudaGraphDestroy(e->graph); e->graph = nullptr; }
            e->graph_t = t_feats;
            e->graph_lang = lang;
            e->graph_ready = false;
        }
        int p_t2 = conv_embed_t2(t_feats);
        size_t feats_n = (size_t)t_feats * 80;
        if (use_graph && e->graph_exec) {
            /* Replay captured graph; only refresh the pinned upload staging bytes. */
            Vec<int> st_np, ufirst;
            Vec<size_t> uoff;
            size_t pe_floats = 0;
            for (int s = 0; s < n_stacks; ++s) {
                int ds = e->stacks[s]->ds;
                int tl = ds == 1 ? p_t2 : (p_t2 + ds - 1) / ds;
                int np = tl > 0 ? 2 * tl - 1 : 0;
                st_np.push(np);
                int f = -1;
                for (int j = 0; j < s; ++j)
                    if (pe_by_stack[j] == pe_by_stack[s] && st_np[j] == np) { f = j; break; }
                if (f >= 0) { ufirst.push(f); uoff.push(0); }
                else { ufirst.push(s); uoff.push(pe_floats); pe_floats += (size_t)np * e->pos_dim; }
            }
            float* pin = ensure_pin(e, feats_n + pe_floats);
            memcpy(pin, feats, feats_n * sizeof(float));
            for (int s = 0; s < n_stacks; ++s) {
                if (ufirst[s] == s) {
                    size_t bytes = (size_t)st_np[s] * e->pos_dim * sizeof(float);
                    if (bytes > 0 && pe_by_stack[s])
                        memcpy(pin + feats_n + uoff[s], pe_by_stack[s], bytes);
                }
            }
            CK(cudaGraphLaunch(e->graph_exec, g_stream));
            CK(cudaEventRecord(e->done_ev, g_stream));
            e->async_out = e->graph_out;
            e->async_out_t = e->graph_out_t;
            e->async_out_d = e->graph_out_d;
            e->async_pending = true;
            return 1;
        }
        bool want_capture = use_graph;
        e->arena.used = 0;
        Arena& A = e->arena;
        double pe_t0 = 0, p_emb = 0, p_stacks = 0, p_conc = 0, p_pe = 0;
        if (pf) { CK(cudaDeviceSynchronize()); pe_t0 = cnow_ms(); }

        size_t need_q = 0, need_s = 0;
        scratch_bounds(e, t_feats, p_t2, &need_q, &need_s);
        need_q += need_q / 8 + 256;
        need_s += need_s / 8 + 64;
        e->scratch_q = (int8_t*)arena_alloc(A, need_q);
        e->scratch_s = (float*)arena_alloc(A, need_s * sizeof(float));
        e->scratch_cap_q = need_q;
        e->scratch_cap_s = need_s;

        /* Plan positional-encoding staging (deduplicated by pointer). */
        Vec<int> st_np;
        Vec<int> ufirst;
        Vec<size_t> uoff;
        size_t pe_floats = 0;
        for (int s = 0; s < n_stacks; ++s) {
            int ds = e->stacks[s]->ds;
            int tl = ds == 1 ? p_t2 : (p_t2 + ds - 1) / ds;
            int np = tl > 0 ? 2 * tl - 1 : 0;
            st_np.push(np);
            int f = -1;
            for (int j = 0; j < s; ++j)
                if (pe_by_stack[j] == pe_by_stack[s] && st_np[j] == np) { f = j; break; }
            if (f >= 0) {
                ufirst.push(f);
                uoff.push(0);
            } else {
                ufirst.push(s);
                uoff.push(pe_floats);
                pe_floats += (size_t)np * e->pos_dim;
            }
        }
        float* pin = ensure_pin(e, feats_n + pe_floats);
        memcpy(pin, feats, feats_n * sizeof(float));
        float* df = (float*)arena_alloc(A, feats_n * sizeof(float));
        if (want_capture) CK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(df, pin, feats_n * sizeof(float), cudaMemcpyHostToDevice, g_stream));

        /* embed */
        const DEmbed& em = e->embed;
        float *x0 = nullptr, *x1 = nullptr, *x2 = nullptr;
        int t0 = 0, f0 = 0, r0 = 0, t1 = 0, f1 = 0, r1 = 0, t2 = 0, f2 = 0, r2 = 0;
        if (em.c0.kind == 0 && em.c0.k == 9 && em.c0.n == 8 && t_feats >= 3) {
            int to0 = t_feats - 2;
            if (to0 <= 0) throw CudaError{"conv0 failed"};
            x0 = (float*)arena_alloc(A, (size_t)to0 * 80 * 8 * sizeof(float));
            int pixels = to0 * 80;
            k_conv3_c0<<<((pixels + 255) / 256), 256, 0, g_stream>>>(df, em.c0.wf, em.c0.bias, t_feats, to0, x0);
            CK(cudaGetLastError());
            t0 = to0;
            f0 = 80;
            r0 = to0;
        } else if (!conv3(e, A, df, t_feats, 80, 1, em.c0, 1, 1, 1, 0, x0, t0, f0, r0))
            throw CudaError{"conv0 failed"};
        if (!conv3(e, A, x0, t0, f0, 8, em.c1, 2, 2, 0, 0, x1, t1, f1, r1))
            throw CudaError{"conv1 failed"};
        if (!conv3(e, A, x1, t1, f1, 32, em.c2, 1, 2, 0, 3, x2, t2, f2, r2))
            throw CudaError{"conv2 failed"};
        /* x2 is (t2+6) x 19 x 128 */
        int t_in = t2 + 6;
        long long y_elems = (long long)t2 * 19 * 128;
        float* y = (float*)arena_alloc(A, (size_t)y_elems * sizeof(float));
        k_convnext_dw<<<((t2 + 1) / 2), 256, 0, g_stream>>>(x2, t2, em.dw_w, em.dw_b, y);
        CK(cudaGetLastError());
        int m19 = t2 * 19;
        float* h = linear_apply_ex(e, A, em.pw1, y, m19, nullptr, nullptr, 1);
        float* zb = linear_apply_ex(e, A, em.pw2, h, m19, nullptr, x2 + (size_t)3 * 19 * 128, 0);
        float* fin = linear_apply(e, A, em.out, zb, t2);
        k_biasnorm_lang<<<t2, 128, 128 * sizeof(float), g_stream>>>(fin, em.norm_bias, t2, e->d0,
                                                          em.norm_scale,
                                                          e->lang_vec + (size_t)lang * e->d0);
        CK(cudaGetLastError());
        (void)t_in;
        (void)r0;
        (void)r1;
        (void)r2;
        (void)f0;
        (void)f1;
        (void)f2;

        if (pf) { CK(cudaDeviceSynchronize()); p_emb = cnow_ms() - pe_t0; pe_t0 = cnow_ms(); }
        int tc = t2;
        if (tc != p_t2) throw CudaError{"embed shape mismatch"};
        /* Copy positional encodings to device via pinned async staging (persist below layer marks). */
        for (int s = 0; s < n_stacks; ++s) {
            if (ufirst[s] == s) {
                size_t bytes = (size_t)st_np[s] * e->pos_dim * sizeof(float);
                if (bytes > 0) memcpy(pin + feats_n + uoff[s], pe_by_stack[s], bytes);
            }
        }
        Vec<float*> pe_dev;
        for (int s = 0; s < n_stacks; ++s) {
            if (ufirst[s] != s) {
                pe_dev.push(pe_dev[ufirst[s]]);
            } else {
                size_t bytes = (size_t)st_np[s] * e->pos_dim * sizeof(float);
                float* dp = (float*)arena_alloc(A, bytes > 0 ? bytes : sizeof(float));
                if (bytes > 0)
                    CK(cudaMemcpyAsync(dp, pin + feats_n + uoff[s], bytes,
                                       cudaMemcpyHostToDevice, g_stream));
                pe_dev.push(dp);
            }
        }

        if (pf) { CK(cudaDeviceSynchronize()); p_pe = cnow_ms() - pe_t0; pe_t0 = cnow_ms(); }
        float* cur = fin;
        int cd = e->stacks[0]->dim;
        /* first stack channel conversion if needed: CPU starts cd = stacks[0].dim; the embed output
         * width is d0 == stacks[0].dim, checked by the model loader. */
        Vec<float*> outs;
        for (int si = 0; si < n_stacks; ++si) {
            DStack* st = e->stacks[si];
            if (st->dim != cd) {
                float* y2 = (float*)arena_alloc(A, (size_t)tc * st->dim * sizeof(float));
                k_channel_convert<<<((tc * st->dim + 255) / 256), 256, 0, g_stream>>>(y2, cur, tc, cd, st->dim);
                CK(cudaGetLastError());
                cur = y2;
                cd = st->dim;
            }
            int ds = st->ds;
            if (ds == 1) {
                for (int li = 0; li < st->layers.size(); ++li)
                    run_layer(e, A, st->layers[li], cur, tc, pe_dev[si], e->pos_dim);
            } else {
                int dt = (tc + ds - 1) / ds;
                float* orig = (float*)arena_alloc(A, (size_t)tc * st->dim * sizeof(float));
                k_copy_f32<<<((tc * st->dim + 255) / 256), 256, 0, g_stream>>>(orig, cur, (long long)tc * st->dim);
                CK(cudaGetLastError());
                float* yd = (float*)arena_alloc(A, (size_t)dt * st->dim * sizeof(float));
                k_downsample<<<((dt * st->dim + 255) / 256), 256, 0, g_stream>>>(cur, tc, st->dim, st->down,
                                                                    st->down_len, yd, dt);
                CK(cudaGetLastError());
                for (int li = 0; li < st->layers.size(); ++li)
                    run_layer(e, A, st->layers[li], yd, dt, pe_dev[si], e->pos_dim);
                float* up = (float*)arena_alloc(A, (size_t)tc * st->dim * sizeof(float));
                k_upsample_bypass<<<((tc * st->dim + 255) / 256), 256, 0, g_stream>>>(orig, yd, st->combine, up,
                                                                         tc, st->dim, ds);
                CK(cudaGetLastError());
                cur = up;
            }
            float* oc = (float*)arena_alloc(A, (size_t)tc * st->dim * sizeof(float));
            k_copy_f32<<<((tc * st->dim + 255) / 256), 256, 0, g_stream>>>(oc, cur, (long long)tc * st->dim);
            CK(cudaGetLastError());
            outs.push(oc);
        }

        if (pf) { CK(cudaDeviceSynchronize()); p_stacks = cnow_ms() - pe_t0; pe_t0 = cnow_ms(); }
        /* full-dimensional concat as in Model::encode */
        struct Piece {
            int s, a, b;
        };
        Vec<Piece> pieces;
        int last = n_stacks - 1;
        Piece p0{last, 0, e->stacks[last]->dim};
        pieces.push(p0);
        int od = e->stacks[last]->dim;
        for (int i = last - 1; i >= 0; --i) {
            int d = e->stacks[i]->dim;
            if (d > od) {
                Piece pc{i, od, d};
                pieces.push(pc);
                od = d;
            }
        }
        float* full = (float*)arena_alloc(A, (size_t)tc * od * sizeof(float));
        int ooff = 0;
        for (int pi = 0; pi < pieces.size(); ++pi) {
            const Piece& pc = pieces[pi];
            int w = pc.b - pc.a;
            k_copy_2d<<<((tc * w + 255) / 256), 256, 0, g_stream>>>(full, od, ooff, outs[pc.s],
                                                       e->stacks[pc.s]->dim, pc.a, w, tc);
            CK(cudaGetLastError());
            ooff += w;
        }
        int te = (tc + e->out_down_len - 1) / e->out_down_len;
        float* final_out = (float*)arena_alloc(A, (size_t)te * od * sizeof(float));
        k_downsample<<<((te * od + 255) / 256), 256, 0, g_stream>>>(full, tc, od, e->out_down, e->out_down_len,
                                                       final_out, te);
        CK(cudaGetLastError());
        e->async_out = final_out;
        e->async_out_t = te;
        e->async_out_d = od;
        if (want_capture) {
            cudaGraph_t g = nullptr;
            CK(cudaStreamEndCapture(g_stream, &g));
            CK(cudaGraphInstantiate(&e->graph_exec, g, 0));
            cudaGraphDestroy(g);
            e->graph = nullptr;
            e->graph_out = final_out;
            e->graph_out_t = te;
            e->graph_out_d = od;
            CK(cudaGraphLaunch(e->graph_exec, g_stream));
        }
        CK(cudaEventRecord(e->done_ev, g_stream));
        e->async_pending = true;
        if (pf) {
            CK(cudaDeviceSynchronize());
            p_conc = cnow_ms() - pe_t0;
            g_prof_calls++;
            fprintf(stderr,
                    "gpu_enc t=%d embed=%.3f pe=%.3f stacks=%.3f conc=%.3f | layer attn=%.3f ff=%.3f nonlin=%.3f sa=%.3f conv=%.3f ff2+sa2+conv2+ff3=%.3f norm=%.3f (ms)\n",
                    t_feats, p_emb, p_pe, p_stacks, p_conc, g_prof_t[0], g_prof_t[1], g_prof_t[2],
                    g_prof_t[3], g_prof_t[4], g_prof_t[5], g_prof_t[6]);
            for (int i = 0; i < 8; ++i) g_prof_t[i] = 0;
        }
        return 1;
    } catch (const CudaError& ex) {
        cudaDeviceSynchronize();
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return 0;
    }
}

int tinyasr_gpu_encode_begin(void* enc, const float* feats, int t_feats, int lang,
                             const float* const* pe_by_stack, int n_stacks) {
    return gpu_encode_async((Encoder*)enc, feats, t_feats, lang, pe_by_stack, n_stacks);
}

/* 1: done, 0: still running, -1: error. */
int tinyasr_gpu_ready(void* enc) {
    Encoder* e = (Encoder*)enc;
    if (!e || !e->async_pending) return 1;
    cudaError_t r = cudaEventQuery(e->done_ev);
    if (r == cudaSuccess) return 1;
    if (r == cudaErrorNotReady) {
        cudaGetLastError();
        return 0;
    }
    snprintf(g_err, sizeof g_err, "%s", cudaGetErrorString(r));
    return -1;
}

int tinyasr_gpu_encode_end(void* enc, const float** out_ptr, int* out_t) {
    try {
        Encoder* e = (Encoder*)enc;
        if (!e || !e->async_pending) throw CudaError{"no pending encode"};
        CK(cudaEventSynchronize(e->done_ev));
        e->out_host.resize(e->async_out_t * e->async_out_d);
        CK(cudaMemcpy(e->out_host.p, e->async_out,
                      (size_t)e->async_out_t * e->async_out_d * sizeof(float),
                      cudaMemcpyDeviceToHost));
        *out_ptr = e->out_host.p;
        *out_t = e->async_out_t;
        e->async_pending = false;
        return 1;
    } catch (const CudaError& ex) {
        snprintf(g_err, sizeof g_err, "%s", ex.msg);
        return 0;
    }
}

int tinyasr_gpu_encode(void* enc, const float* feats, int t_feats, int lang,
                       const float* const* pe_by_stack, int n_stacks, const float** out_ptr,
                       int* out_t) {
    if (!tinyasr_gpu_encode_begin(enc, feats, t_feats, lang, pe_by_stack, n_stacks)) return 0;
    return tinyasr_gpu_encode_end(enc, out_ptr, out_t);
}

}  // extern "C"
