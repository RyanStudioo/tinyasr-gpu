//! Kaldi log-mel filterbank as sherpa-onnx computes it for Zipformer models (kaldi-native-fbank defaults):
//! 25 ms povey window every 10 ms, DC offset removed, pre-emphasis 0.97, 512-point power spectrum, 80 mel bins
//! between 20 Hz and 7600 Hz, no dither, `snip_edges = false` (frame i is centred on sample 160 i + 80, samples
//! before the start are mirrored). Streaming: frames come out as soon as their window is complete.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
use crate::compat::{F32Ext, F64Ext};

pub const BINS: usize = 80;
const LEN: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;

struct Mel {
    first: usize,
    w: Vec<f32>,
}

pub struct Fbank {
    window: Vec<f32>,
    mel: Vec<Mel>,
    tw: Vec<(f32, f32)>,
    swaps: Vec<(u16, u16)>,
}

fn mel_scale(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

impl Fbank {
    pub fn new() -> Fbank {
        let window = (0..LEN)
            .map(|i| (0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / (LEN - 1) as f64).cos()).powf(0.85) as f32)
            .collect();
        let (lo, hi) = (mel_scale(20.0), mel_scale(8000.0 - 400.0));
        let delta = (hi - lo) / (BINS + 1) as f64;
        let mel = (0..BINS)
            .map(|b| {
                let (l, c, r) = (lo + b as f64 * delta, lo + (b + 1) as f64 * delta, lo + (b + 2) as f64 * delta);
                let mut first = usize::MAX;
                let mut w = Vec::new();
                for i in 0..FFT / 2 {
                    let m = mel_scale(i as f64 * 16000.0 / FFT as f64);
                    if m > l && m < r {
                        if first == usize::MAX {
                            first = i;
                        }
                        w.push(if m <= c { (m - l) / (c - l) } else { (r - m) / (r - c) } as f32);
                    }
                }
                Mel { first, w }
            })
            .collect();
        let tw = (0..FFT / 2)
            .map(|k| {
                let a = -2.0 * core::f64::consts::PI * k as f64 / FFT as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let mut swaps = Vec::new();
        {
            const H: usize = FFT / 2;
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
        Fbank { window, mel, tw, swaps }
    }

    /// Number of frames for `n` samples once the input is complete.
    pub fn num_frames(n: usize) -> usize {
        (n + SHIFT / 2) / SHIFT
    }

    /// Frames that only need samples already received (streaming: the last few wait for more audio).
    pub fn num_ready(n: usize) -> usize {
        // frame i covers [160 i - 120, 160 i + 280)
        if n < 280 { 0 } else { (n - 280) / SHIFT + 1 }
    }

    /// Frame `i` of the audio whose samples from `off` on are `x` (n = off + x.len() samples so far; mirrored past
    /// either end as Kaldi does). Reads samples from 160 i - 120 on (frame 0: from 0).
    pub fn frame(&self, x: &[f32], off: usize, i: usize, out: &mut [f32]) {
        let n = (off + x.len()) as isize;
        let start = (i * SHIFT) as isize + (SHIFT / 2) as isize - (LEN / 2) as isize;
        let mut w = [0f32; LEN];
        if start >= off as isize && (start as usize + LEN) <= off + x.len() {
            let s0 = start as usize - off;
            w.copy_from_slice(&x[s0..s0 + LEN]);
        } else {
            for (j, v) in w.iter_mut().enumerate() {
                let mut s = start + j as isize;
                while s < 0 || s >= n {
                    s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
                }
                *v = x[s as usize - off];
            }
        }
        let mean = w.iter().sum::<f32>() / LEN as f32;
        w.iter_mut().for_each(|v| *v -= mean);
        for j in (1..LEN).rev() {
            w[j] -= 0.97 * w[j - 1];
        }
        w[0] -= 0.97 * w[0];
        // Real 512-point FFT via 256-point complex FFT: pack even samples in re, odd samples in im.
        const H: usize = FFT / 2;
        let mut re = [0f32; H];
        let mut im = [0f32; H];
        for k in 0..LEN / 2 {
            re[k] = w[2 * k] * self.window[2 * k];
            im[k] = w[2 * k + 1] * self.window[2 * k + 1];
        }
        self.fft_half(&mut re, &mut im);
        let mut pow = [0f32; H];
        let x0 = re[0] + im[0];
        pow[0] = x0 * x0;
        for k in 1..H / 2 {
            let nk = H - k;
            let (zr, zi) = (re[k], im[k]);
            let (znr, zni) = (re[nk], im[nk]);
            let (er, ei) = (0.5 * (zr + znr), 0.5 * (zi - zni));
            let (or, oi) = (0.5 * (zi + zni), 0.5 * (znr - zr));
            let (c, s) = self.tw[k];
            let (tr, ti) = (or * c - oi * s, or * s + oi * c);
            let (ar, ai) = (er + tr, ei + ti);
            let (br, bi) = (er - tr, ti - ei);
            pow[k] = ar * ar + ai * ai;
            pow[nk] = br * br + bi * bi;
        }
        let q = H / 2;
        pow[q] = re[q] * re[q] + im[q] * im[q];
        for (o, m) in out.iter_mut().zip(&self.mel) {
            let e: f32 = m.w.iter().zip(&pow[m.first..]).map(|(a, b)| a * b).sum();
            *o = e.max(f32::EPSILON).ln();
        }
    }

    /// Frames lo..hi of `x` (BINS each).
    pub fn frames(&self, x: &[f32], lo: usize, hi: usize) -> Vec<f32> {
        self.frames_at(x, 0, lo, hi)
    }

    /// Frames lo..hi of the audio whose samples from `off` on are `x` (see `frame`).
    #[allow(unsafe_code)]
    pub fn frames_at(&self, x: &[f32], off: usize, lo: usize, hi: usize) -> Vec<f32> {
        let mut out = vec![0.0; (hi - lo) * BINS];
        // frames are independent: blocks of 32, one task each (~10k operations a frame)
        crate::par::chunks_mut(&mut out, 32 * BINS, (hi - lo) * 10_000, |b, o| {
            let nf = o.len() / BINS;
            let mut j = 0usize;
            #[cfg(target_arch = "x86_64")]
            let avx2 = crate::kernels::x86() >= crate::kernels::X86::Avx2;
            #[cfg(not(target_arch = "x86_64"))]
            let avx2 = false;
            if avx2 {
                while j + 8 <= nf {
                    let f0 = lo + b * 32 + j;
                    let start0 = (f0 * SHIFT) as isize + (SHIFT / 2) as isize - (LEN / 2) as isize;
                    let end = start0 + 7 * SHIFT as isize + LEN as isize;
                    if start0 >= off as isize && end <= (off + x.len()) as isize {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: x and o slices are in bounds (checked); AVX2 detected on this CPU.
                        unsafe {
                            self.frames8_avx2(x, off, f0, &mut o[j * BINS..(j + 8) * BINS]);
                        }
                        j += 8;
                        continue;
                    }
                    self.frame(x, off, f0, &mut o[j * BINS..(j + 1) * BINS]);
                    j += 1;
                }
            }
            while j < nf {
                self.frame(x, off, lo + b * 32 + j, &mut o[j * BINS..(j + 1) * BINS]);
                j += 1;
            }
        });
        out
    }

    /// 8 consecutive frames at once on AVX2: the same operations per frame in the same order as `frame`.
    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2")]
    unsafe fn frames8_avx2(&self, x: &[f32], off: usize, f0: usize, out: &mut [f32]) {
        use core::arch::x86_64::*;
        const H: usize = FFT / 2;
        const HALF: usize = LEN / 2;
        // SAFETY: caller guarantees x covers the 8 frames and out has 8 * BINS values; AVX2 enabled.
        unsafe {
            let zero = _mm256_setzero_ps();
            let start0 = (f0 * SHIFT) as isize + (SHIFT / 2) as isize - (LEN / 2) as isize;
            let base = x.as_ptr().add((start0 - off as isize) as usize);
            let idx = _mm256_setr_epi32(0, SHIFT as i32, 2 * SHIFT as i32, 3 * SHIFT as i32, 4 * SHIFT as i32, 5 * SHIFT as i32, 6 * SHIFT as i32, 7 * SHIFT as i32);
            let mut w = [zero; LEN];
            let mut sum = zero;
            for j in 0..LEN {
                let v = _mm256_i32gather_ps::<4>(base.add(j), idx);
                w[j] = v;
                sum = _mm256_add_ps(sum, v);
            }
            let mean = _mm256_div_ps(sum, _mm256_set1_ps(LEN as f32));
            for v in w.iter_mut() {
                *v = _mm256_sub_ps(*v, mean);
            }
            let em = _mm256_set1_ps(0.97);
            for j in (1..LEN).rev() {
                w[j] = _mm256_sub_ps(w[j], _mm256_mul_ps(em, w[j - 1]));
            }
            w[0] = _mm256_sub_ps(w[0], _mm256_mul_ps(em, w[0]));
            let mut re = [zero; H];
            let mut im = [zero; H];
            for k in 0..HALF {
                re[k] = _mm256_mul_ps(w[2 * k], _mm256_set1_ps(self.window[2 * k]));
                im[k] = _mm256_mul_ps(w[2 * k + 1], _mm256_set1_ps(self.window[2 * k + 1]));
            }
            for &(i, j) in &self.swaps {
                let (i, j) = (i as usize, j as usize);
                let (a, b) = (re[i], re[j]);
                re[i] = b;
                re[j] = a;
                let (a, b) = (im[i], im[j]);
                im[i] = b;
                im[j] = a;
            }
            let mut len = 2;
            while len <= H {
                let step = FFT / len;
                for s in (0..H).step_by(len) {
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
            // power spectrum stored over `re` in place (each index is read before it is overwritten)
            let x0 = _mm256_add_ps(re[0], im[0]);
            re[0] = _mm256_mul_ps(x0, x0);
            for k in 1..H / 2 {
                let nk = H - k;
                let (zr, zi, znr, zni) = (re[k], im[k], re[nk], im[nk]);
                let er = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(zr, znr));
                let ei = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_sub_ps(zi, zni));
                let or = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(zi, zni));
                let oi = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_sub_ps(znr, zr));
                let (c, s) = self.tw[k];
                let (vc, vs) = (_mm256_set1_ps(c), _mm256_set1_ps(s));
                let tr = _mm256_sub_ps(_mm256_mul_ps(or, vc), _mm256_mul_ps(oi, vs));
                let ti = _mm256_add_ps(_mm256_mul_ps(or, vs), _mm256_mul_ps(oi, vc));
                let ar = _mm256_add_ps(er, tr);
                let ai = _mm256_add_ps(ei, ti);
                let br = _mm256_sub_ps(er, tr);
                let bi = _mm256_sub_ps(ti, ei);
                re[k] = _mm256_add_ps(_mm256_mul_ps(ar, ar), _mm256_mul_ps(ai, ai));
                re[nk] = _mm256_add_ps(_mm256_mul_ps(br, br), _mm256_mul_ps(bi, bi));
            }
            let q = H / 2;
            re[q] = _mm256_add_ps(_mm256_mul_ps(re[q], re[q]), _mm256_mul_ps(im[q], im[q]));
            let eps = _mm256_set1_ps(f32::EPSILON);
            for (m, mel) in self.mel.iter().enumerate() {
                let mut acc = zero;
                for (i, &wv) in mel.w.iter().enumerate() {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(wv), re[mel.first + i]));
                }
                acc = _mm256_max_ps(acc, eps);
                let mut vals = [0f32; 8];
                _mm256_storeu_ps(vals.as_mut_ptr(), acc);
                for l in 0..8 {
                    out[l * BINS + m] = vals[l].ln();
                }
            }
        }
    }

    /// In-place radix-2 FFT of length FFT / 2 (256), reusing even-indexed twiddles from `self.tw`.
    fn fft_half(&self, re: &mut [f32; FFT / 2], im: &mut [f32; FFT / 2]) {
        const H: usize = FFT / 2;
        for &(i, j) in &self.swaps {
            let (i, j) = (i as usize, j as usize);
            re.swap(i, j);
            im.swap(i, j);
        }
        let mut len = 2;
        while len <= H {
            let step = FFT / len;
            for s in (0..H).step_by(len) {
                for k in 0..len / 2 {
                    let (c, d) = self.tw[k * step];
                    let (a, b) = (s + k, s + k + len / 2);
                    let (xr, xi) = (re[b] * c - im[b] * d, re[b] * d + im[b] * c);
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
            len <<= 1;
        }
    }
}

