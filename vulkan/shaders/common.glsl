// Shared math for the Vulkan compute backend. Mirrors the CUDA device math
// (which itself mirrors the CPU kernels.rs x86 float path).
layout(push_constant) uniform PC { int v[32]; } pc;

float d_fexp(float x) {
    float t = x * 1.4426950408889634;
    t = clamp(t, -126.0, 126.0);
    float i = floor(t);
    float f = t - i;
    float p = 0.001333355;
    p = f * p + 0.009618129;
    p = f * p + 0.05550411;
    p = f * p + 0.2402265;
    p = f * p + 0.6931472;
    p = f * p + 1.0;
    int ii = int(i);
    float pow2 = intBitsToFloat((ii + 127) << 23);
    return pow2 * p;
}

float d_fln(float x) {
    uint b = floatBitsToUint(x);
    int e = (int(b - 0x3f3504f3u)) >> 23;
    float m = uintBitsToFloat(b - (uint(e) << 23));
    float s = (m - 1.0) / (m + 1.0);
    float z = s * s;
    float p = 0.1818182;
    p = z * p + 0.2222222;
    p = z * p + 0.2857143;
    p = z * p + 0.4;
    p = z * p + 0.6666667;
    p = z * p + 2.0;
    float a = float(e) * 0.6931472;
    return a + s * p;
}

float d_softplus(float x) {
    float pos = x > 0.0 ? x : 0.0;
    return pos + d_fln(1.0 + d_fexp(-abs(x)));
}

float d_swoosh_l(float v) {
    return (d_softplus(v - 4.0) - 0.08 * v) - 0.035;
}

float d_swoosh_r(float v) {
    return (d_softplus(v - 1.0) - 0.08 * v) - 0.3132617;
}

float d_sigmoid(float x) {
    return 1.0 / (1.0 + d_fexp(-x));
}

float d_tanh(float x) {
    return 1.0 - 2.0 / (d_fexp(2.0 * x) + 1.0);
}

int quant_round(float r) {
    uint rb = floatBitsToUint(r);
    float hval = uintBitsToFloat((rb & 0x80000000u) | 0x3f000000u);
    float y = r + hval;
    return int(y);
}

float act_apply(int act, float v) {
    if (act == 1) return d_swoosh_l(v);
    if (act == 2) return d_swoosh_r(v);
    return v;
}
