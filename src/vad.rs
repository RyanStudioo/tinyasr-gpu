//! Silero VAD v5 / v6 (16 kHz branch of silero_vad.onnx): speech probability per 512-sample chunk.
//!
//! STFT as a convolution (256-sample window, hop 128) -> magnitude -> 4 convolutions (k=3) with ReLU -> LSTM cell
//! (128) -> ReLU -> linear -> sigmoid. The model sees 64 samples of the previous chunk before each chunk.

use alloc::vec;
use alloc::vec::Vec;

use crate::kernels::{Packed, gemm_fma, gemm_fma_into, sigmoid, tanh};

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;
use crate::onnx::Graph;

pub const CHUNK: usize = 512;
const CTX: usize = 64;
const H: usize = 128;

struct Conv {
    w: Packed, // out x (in * 3), [in channel][tap]
    b: Vec<f32>,
    stride: usize,
}

pub struct Vad {
    basis: Packed, // 258 x 256: rows 0..129 real, 129..258 imaginary
    win: Vec<f32>, // STFT window (basis row 0, 256 values)
    tw: Vec<(f32, f32)>,
    swaps: Vec<(u16, u16)>,
    convs: Vec<Conv>,
    w_ih: Packed,
    w_hh: Packed,
    b: Vec<f32>, // b_ih + b_hh
    out_w: Vec<f32>,
    out_b: f32,
}

/// The running state of one audio stream.
#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    ctx: Vec<f32>,
}

impl VadState {
    pub fn new() -> VadState {
        VadState { h: vec![0.0; H], c: vec![0.0; H], ctx: vec![0.0; CTX] }
    }
}

impl Default for VadState {
    fn default() -> VadState {
        VadState::new()
    }
}

impl Vad {
    #[cold]
    pub fn from_onnx(b: &[u8]) -> Result<Vad, &'static str> {
        let g = Graph::parse(b)?;
        // weights of the 16 kHz branch: v6 prefixes them with "16k/", v5 with "If_0_then_branch__Inline_0__"
        let pfx = if g.tensor("16k/stft.forward_basis_buffer").is_ok() {
            "16k/"
        } else {
            "If_0_then_branch__Inline_0__"
        };
        let w = |name: &str| -> Result<Vec<f32>, &'static str> {
            let mut key = alloc::string::String::from(pfx);
            key.push_str(name);
            Ok(g.tensor(&key).map_err(|_| "silero_vad.onnx: weights not found (Silero VAD v5 or v6 expected)")?.f32s())
        };
        // a weight of exactly n values
        let wn = |name: &str, n: usize| -> Result<Vec<f32>, &'static str> {
            let v = w(name)?;
            if v.len() == n { Ok(v) } else { Err("silero_vad.onnx: a weight has an unexpected size (Silero VAD v5 or v6 expected)") }
        };
        let basis = wn("stft.forward_basis_buffer", 258 * 256)?;
        let win = basis[..256].to_vec();
        let tw: Vec<(f32, f32)> = (0..128)
            .map(|k| {
                let a = -2.0 * core::f64::consts::PI * k as f64 / 256.0;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let mut swaps = Vec::new();
        {
            const H: usize = 256;
            let mut j = 0;
            for i in 1..H {
                let mut bit = H >> 1;
                while j & bit != 0 {
                    j ^= bit;
                    bit >>= 1;
                }
                j |= bit;
                if i < j {
                    swaps.push((i as u16, j as u16));
                }
            }
        }
        let mut convs = Vec::new();
        for (i, (cin, cout, stride)) in [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].into_iter().enumerate() {
            let wt = wn(&crate::compat::cat_idx("encoder.", i, ".reparam_conv.weight"), cout * cin * 3)?;
            // tap-major columns: [tap][channel] so im2col copies each tap as one contiguous slice
            let mut wt2 = vec![0f32; wt.len()];
            for o in 0..cout {
                let src = &wt[o * cin * 3..(o + 1) * cin * 3];
                let dst = &mut wt2[o * cin * 3..(o + 1) * cin * 3];
                for ci in 0..cin {
                    dst[ci] = src[ci * 3];
                    dst[cin + ci] = src[ci * 3 + 1];
                    dst[2 * cin + ci] = src[ci * 3 + 2];
                }
            }
            convs.push(Conv { w: Packed::from_rows(&wt2, cout, cin * 3), b: wn(&crate::compat::cat_idx("encoder.", i, ".reparam_conv.bias"), cout)?, stride });
        }
        let (bi, bh) = (wn("decoder.rnn.bias_ih", 4 * H)?, wn("decoder.rnn.bias_hh", 4 * H)?);
        Ok(Vad {
            basis: Packed::from_rows(&basis, 258, 256),
            win,
            tw,
            swaps,
            convs,
            w_ih: Packed::from_rows(&wn("decoder.rnn.weight_ih", 4 * H * H)?, 4 * H, H),
            w_hh: Packed::from_rows(&wn("decoder.rnn.weight_hh", 4 * H * H)?, 4 * H, H),
            b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: wn("decoder.decoder.2.weight", H)?,
            out_b: wn("decoder.decoder.2.bias", 1)?[0],
        })
    }

    /// STFT magnitudes (frames x 129) of `nframes` 256-sample frames in `frames` (rows padded to a multiple of 8
    /// must be readable in `frames`); on x86 AVX2 a real-input FFT is used, otherwise the dense basis product.
    fn stft_mag(&self, frames: &[f32], nframes: usize) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::x86() >= crate::kernels::X86::Avx2 && self.win.len() == 256 {
            let rows = nframes.div_ceil(8) * 8;
            let mut out = crate::pool::any(rows * 129);
            #[allow(unsafe_code)]
            // SAFETY: frames has rows * 256 values (caller pads), out has rows * 129; AVX2 detected on this CPU.
            unsafe { self.stft_mag_avx2(frames, rows, &mut out) };
            return out;
        }
        let spec = gemm_fma(&frames[..nframes * 256], nframes, &self.basis, None);
        let mut h: Vec<f32> = crate::pool::any(nframes * 129);
        crate::kernels::vector(#[inline(always)] || {
            for (r, o) in spec.chunks_exact(258).zip(h.chunks_exact_mut(129)) {
                for k in 0..129 {
                    o[k] = (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt();
                }
            }
        });
        crate::pool::give(spec);
        h
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_code)]
    unsafe fn stft_mag_avx2(&self, frames: &[f32], rows: usize, out: &mut [f32]) {
        use core::arch::x86_64::*;
        const N: usize = 256;
        // SAFETY: caller's frames has rows x 256 (rows multiple of 8), out rows x 129; AVX2 enabled.
        unsafe {
            let zero = _mm256_setzero_ps();
            let idx = _mm256_setr_epi32(0, 256, 512, 768, 1024, 1280, 1536, 1792);
            let fp = frames.as_ptr();
            for f0 in (0..rows).step_by(8) {
                let mut re = [zero; N];
                let mut im = [zero; N];
                let base = fp.add(f0 * 256);
                for j in 0..N {
                    let v = _mm256_i32gather_ps::<4>(base.add(j), idx);
                    re[j] = _mm256_mul_ps(v, _mm256_set1_ps(self.win[j]));
                }
                for &(i, j) in &self.swaps {
                    let (i, j) = (i as usize, j as usize);
                    let t = re[i];
                    re[i] = re[j];
                    re[j] = t;
                    let t = im[i];
                    im[i] = im[j];
                    im[j] = t;
                }
                let mut len = 2;
                while len <= N {
                    let step = N / len;
                    for s in (0..N).step_by(len) {
                        for k in 0..len / 2 {
                            let (c, d) = self.tw[k * step];
                            let (vc, vd) = (_mm256_set1_ps(c), _mm256_set1_ps(d));
                            let (a, b) = (s + k, s + k + len / 2);
                            let (rb, ib) = (re[b], im[b]);
                            let xr = _mm256_sub_ps(_mm256_mul_ps(rb, vc), _mm256_mul_ps(ib, vd));
                            let xi = _mm256_add_ps(_mm256_mul_ps(rb, vd), _mm256_mul_ps(ib, vc));
                            re[b] = _mm256_sub_ps(re[a], xr);
                            im[b] = _mm256_sub_ps(im[a], xi);
                            re[a] = _mm256_add_ps(re[a], xr);
                            im[a] = _mm256_add_ps(im[a], xi);
                        }
                    }
                    len <<= 1;
                }
                for k in 0..129 {
                    let m2 = _mm256_add_ps(_mm256_mul_ps(re[k], re[k]), _mm256_mul_ps(im[k], im[k]));
                    let mag = _mm256_sqrt_ps(m2);
                    let mut vals = [0f32; 8];
                    _mm256_storeu_ps(vals.as_mut_ptr(), mag);
                    for l in 0..8 {
                        out[(f0 + l) * 129 + k] = vals[l];
                    }
                }
            }
        }
    }

    /// Speech probabilities for `pcm.len() / CHUNK` consecutive 512-sample chunks, with the same result as
    /// calling `chunk` on each of them in order. The STFT and convolution stages are batched across chunks so
    /// their weights are read once; only the small LSTM recurrence stays sequential.
    pub fn chunks(&self, st: &mut VadState, pcm: &[f32]) -> Vec<f32> {
        #[cfg(feature = "std")]
        let _p = crate::prof::Timer::start(5);
        let nchunks = pcm.len() / CHUNK;
        let mut probs = Vec::with_capacity(nchunks);
        if nchunks == 0 {
            return probs;
        }
        #[cfg(feature = "std")]
        let _pf = crate::prof::Timer::start(14);
        const A_LEN: usize = 640; // CTX + CHUNK + 64 reflect
        const FRAMES: usize = 4; // (640 - 256) / 128 + 1
        let rows = (nchunks * FRAMES).div_ceil(8) * 8;
        let mut frames = crate::pool::any(rows * 256);
        let mut a = [0f32; A_LEN];
        let mut ctx = [0f32; CTX];
        ctx.copy_from_slice(&st.ctx);
        for i in 0..nchunks {
            let x = &pcm[i * CHUNK..(i + 1) * CHUNK];
            a[..CTX].copy_from_slice(&ctx);
            a[CTX..CTX + CHUNK].copy_from_slice(x);
            for k in 0..64 {
                a[CTX + CHUNK + k] = a[CTX + CHUNK - 2 - k];
            }
            for f in 0..FRAMES {
                frames[(i * FRAMES + f) * 256..(i * FRAMES + f + 1) * 256]
                    .copy_from_slice(&a[f * 128..f * 128 + 256]);
            }
            ctx.copy_from_slice(&x[CHUNK - CTX..]);
        }
        st.ctx.copy_from_slice(&ctx);

        let mut h = self.stft_mag(&frames, nchunks * FRAMES);
        crate::pool::give(frames);
        let (mut tf, mut ch) = (FRAMES, 129usize);
        for c in &self.convs {
            let out_t = (tf - 1) / c.stride + 1;
            let mut col = crate::pool::any(nchunks * out_t * ch * 3);
            for i in 0..nchunks {
                let hs = &h[i * tf * ch..(i + 1) * tf * ch];
                let cs = &mut col[i * out_t * ch * 3..(i + 1) * out_t * ch * 3];
                im2col_chunk(hs, tf, ch, c.stride, cs);
            }
            let nh = gemm_fma(&col, nchunks * out_t, &c.w, Some(&c.b));
            crate::pool::give(col);
            crate::pool::give(h);
            h = nh;
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            (tf, ch) = (out_t, c.w.n);
        }
        // h is now nchunks rows of H (tf == 1, ch == H)
        let gi = gemm_fma(&h, nchunks, &self.w_ih, Some(&self.b));
        crate::pool::give(h);
        #[cfg(feature = "std")]
        drop(_pf);
        #[cfg(feature = "std")]
        let _pl = crate::prof::Timer::start(15);
        let stride = 4 * H;
        let mut gh = [0f32; 4 * H];
        for i in 0..nchunks {
            gemm_fma_into(&st.h, 1, &self.w_hh, None, &mut gh);
            let row = &gi[i * stride..(i + 1) * stride];
            crate::kernels::lstm_update(&mut st.h, &mut st.c, row, &gh, H);
            let z: f32 = st.h.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
            probs.push(sigmoid(z));
        }
        crate::pool::give(gi);
        probs
    }

    /// Speech probability of the next 512 samples.
    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        #[cfg(feature = "std")]
        let _p = crate::prof::Timer::start(5);
        assert_eq!(x.len(), CHUNK);
        // context + chunk, reflect-padded by 64 on the right
        let n = CTX + CHUNK;
        let mut a = vec![0.0; n + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        // STFT magnitudes: 4 frames x 129 bins (time-major)
        let t = (a.len() - 256) / 128 + 1;
        let rows = t.div_ceil(8) * 8;
        let mut frames = crate::pool::any(rows * 256);
        for (i, f) in frames[..t * 256].chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let mut h = self.stft_mag(&frames, t);
        let (mut frames, mut ch) = (t, 129);
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            let col = im2col(&h, frames, ch, out_t, c.stride);
            h = gemm_fma(&col, out_t, &c.w, Some(&c.b));
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            (frames, ch) = (out_t, c.w.n);
        }
        // one frame of 128 left: LSTM cell (gates i, f, g, o)
        let gi = gemm_fma(&h[..H], 1, &self.w_ih, Some(&self.b));
        let gh = gemm_fma(&st.h, 1, &self.w_hh, None);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 = st.h.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
        sigmoid(z)
    }
}

/// Tap-major im2col rows for one chunk of `out_t` frames: fixed-size copies for the three channel widths used.
fn im2col_chunk(hs: &[f32], tf: usize, ch: usize, stride: usize, cs: &mut [f32]) {
    match ch {
        129 => im2col_chunk_c::<129>(hs, tf, stride, cs),
        128 => im2col_chunk_c::<128>(hs, tf, stride, cs),
        64 => im2col_chunk_c::<64>(hs, tf, stride, cs),
        _ => {
            for (t, row) in cs.chunks_exact_mut(ch * 3).enumerate() {
                for j in 0..3 {
                    let src = (t * stride + j) as isize - 1;
                    let dst = &mut row[j * ch..(j + 1) * ch];
                    if src < 0 || src as usize >= tf {
                        dst.fill(0.0);
                    } else {
                        let s0 = src as usize * ch;
                        dst.copy_from_slice(&hs[s0..s0 + ch]);
                    }
                }
            }
        }
    }
}

fn im2col_chunk_c<const CH: usize>(hs: &[f32], tf: usize, stride: usize, cs: &mut [f32]) {
    for (t, row) in cs.chunks_exact_mut(CH * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            let dst: &mut [f32; CH] = (&mut row[j * CH..(j + 1) * CH]).try_into().unwrap();
            if src < 0 || src as usize >= tf {
                dst.fill(0.0);
            } else {
                let s0 = src as usize * CH;
                let s: &[f32; CH] = (&hs[s0..s0 + CH]).try_into().unwrap();
                *dst = *s;
            }
        }
    }
}

/// Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch).
pub fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = crate::pool::any(out_frames * ch * 3);
    im2col_chunk(x, frames, ch, stride, &mut col);
    col
}

#[cfg(all(test, feature = "std"))]
mod vad_tests {
    use super::*;
    #[test]
    fn chunks_match_single() {
        let path = std::env::var("TINYASR_TEST_VAD").unwrap_or_else(|_| "/tmp/opencode/silero_vad.onnx".to_string());
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("skipping VAD equivalence test: {path} not found");
            return;
        };
        let vad = Vad::from_onnx(&bytes).unwrap();
        let n = 512 * 40;
        let mut pcm = vec![0f32; n];
        let mut s = 123456789u64;
        for (i, v) in pcm.iter_mut().enumerate() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (((s >> 33) as f32) / ((1u64 << 30) as f32) - 1.0) * (0.2 + 0.15 * ((i / 3000) % 5) as f32);
        }
        let mut st1 = VadState::new();
        let mut single = Vec::new();
        for c in pcm.chunks(CHUNK) {
            single.push(vad.chunk(&mut st1, c));
        }
        for bs in [2usize, 3, 7, 8, 17, 40] {
            let mut st2 = VadState::new();
            let mut got = Vec::new();
            for block in pcm.chunks(CHUNK * bs) {
                got.extend(vad.chunks(&mut st2, block));
            }
            let mut maxd = 0f32;
            for (a, b) in single.iter().zip(&got) { maxd = maxd.max((a - b).abs()); }
            println!("bs={} maxdiff={:.8} eq={}", bs, maxd, single == got);
            assert!(maxd < 1e-5, "bs={bs} maxdiff {maxd}");
        }
    }
}

