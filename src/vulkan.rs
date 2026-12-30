//! Experimental Vulkan backend for the Zipformer2 full-context encoder.
//!
//! Weight upload and all encoder math live in `vulkan/tinyasr_vulkan.cpp`
//! (Vulkan 1.0 compute, SPIR-V shaders in `vulkan/shaders/`). This module
//! only translates loaded model structures into FFI descriptors and computes
//! the relative positional encodings on the CPU (bit-identical to the CPU path).
#![allow(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::{c_char, c_void, CStr};

use crate::kernels::Linear;
use crate::model::{AttnWeights, Conv, Embed, Layer, Model, NonlinAttn, SelfAttn};

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuLinearDesc {
    kind: i32,
    n: i32,
    k: i32,
    group: i32,
    wq: *const i8,
    wf: *const f32,
    ws: *const f32,
    bias: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuEmbedDesc {
    c0: GpuLinearDesc,
    c1: GpuLinearDesc,
    c2: GpuLinearDesc,
    dw_w: *const f32,
    dw_b: *const f32,
    pw1: GpuLinearDesc,
    pw2: GpuLinearDesc,
    out: GpuLinearDesc,
    norm_bias: *const f32,
    norm_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuAttnDesc {
    in_proj: GpuLinearDesc,
    pos: GpuLinearDesc,
    heads: i32,
    qd: i32,
    pd: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuFFDesc {
    inp: GpuLinearDesc,
    out: GpuLinearDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuSelfAttnDesc {
    inp: GpuLinearDesc,
    out: GpuLinearDesc,
    heads: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuNonlinDesc {
    inp: GpuLinearDesc,
    out: GpuLinearDesc,
    hid: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuConvDesc {
    inp: GpuLinearDesc,
    out: GpuLinearDesc,
    dim: i32,
    kernel: i32,
    causal_w: *const f32,
    causal_b: *const f32,
    chunk_w: *const f32,
    chunk_b: *const f32,
    scale: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuLayerDesc {
    attn: GpuAttnDesc,
    ff1: GpuFFDesc,
    ff2: GpuFFDesc,
    ff3: GpuFFDesc,
    nonlin: GpuNonlinDesc,
    sa1: GpuSelfAttnDesc,
    sa2: GpuSelfAttnDesc,
    conv1: GpuConvDesc,
    conv2: GpuConvDesc,
    norm_bias: *const f32,
    norm_scale: f32,
    bypass: *const f32,
    bypass_mid: *const f32,
}

unsafe extern "C" {
    fn tinyasr_vulkan_new() -> *mut c_void;
    fn tinyasr_vulkan_free(enc: *mut c_void);
    fn tinyasr_vulkan_last_error() -> *const c_char;
    fn tinyasr_vulkan_set_meta(
        enc: *mut c_void,
        d0: i32,
        pos_dim: i32,
        n_langs: i32,
        enc_dim: i32,
        out_down_len: i32,
        lang_vec: *const f32,
        out_down: *const f32,
    ) -> i32;
    fn tinyasr_vulkan_set_embed(enc: *mut c_void, desc: *const GpuEmbedDesc) -> i32;
    fn tinyasr_vulkan_add_stack(
        enc: *mut c_void,
        dim: i32,
        ds: i32,
        down: *const f32,
        down_len: i32,
        combine: *const f32,
    ) -> *mut c_void;
    fn tinyasr_vulkan_stack_add_layer(
        enc: *mut c_void,
        stack: *mut c_void,
        desc: *const GpuLayerDesc,
    ) -> i32;
    fn tinyasr_vulkan_encode_begin(
        enc: *mut c_void,
        feats: *const f32,
        t: i32,
        lang: i32,
        pe_by_stack: *const *const f32,
        n_stacks: i32,
    ) -> i32;
    fn tinyasr_vulkan_ready(enc: *mut c_void) -> i32;
    fn tinyasr_vulkan_encode_end(
        enc: *mut c_void,
        out_ptr: *mut *const f32,
        out_t: *mut i32,
    ) -> i32;
}

fn gpu_error() -> String {
    unsafe {
        let p = tinyasr_vulkan_last_error();
        if p.is_null() {
            "unknown Vulkan error".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn debug_enabled() -> bool {
    matches!(std::env::var("TINYASR_VULKAN_DEBUG").as_deref(), Ok("1"))
}

/// Host copy of one linear layer's uploaded weights (kept alive until the FFI call returns).
struct HostLin {
    kind: i32,
    n: i32,
    k: i32,
    group: i32,
    wq: Vec<i8>,
    wf: Vec<f32>,
    ws: Vec<f32>,
    bias: Vec<f32>,
}

fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        core::ptr::null()
    } else {
        v.as_ptr()
    }
}

impl HostLin {
    fn from(l: &Linear) -> HostLin {
        let (kind, n, k, group, wq, wf, ws) = match &l.w {
            crate::kernels::Weight::F32(p) => (
                0,
                p.n as i32,
                p.k as i32,
                0,
                Vec::new(),
                p.export_rowmajor(),
                Vec::new(),
            ),
            crate::kernels::Weight::Int(q) => {
                let (w, s) = q.export_cuda();
                // The GPU GEMM reads weight scales in transposed [group][n] layout.
                let ng = q.k / q.group();
                let mut st = vec![0f32; s.len()];
                for row in 0..q.n {
                    for c in 0..ng {
                        st[c * q.n + row] = s[row * ng + c];
                    }
                }
                // kind 1: raw int8 row-major; kind 2: row-major int4, two codes per byte
                // (low nibble = even k, high nibble = odd k, each two's complement).
                if q.is_int4() {
                    let mut packed = vec![0i8; w.len() / 2];
                    for i in 0..packed.len() {
                        let lo = ((w[2 * i] as u8) >> 4) & 0x0f;
                        let hi = ((w[2 * i + 1] as u8) >> 4) & 0x0f;
                        packed[i] = (lo | (hi << 4)) as i8;
                    }
                    (
                        2,
                        q.n as i32,
                        q.k as i32,
                        q.group() as i32,
                        packed,
                        Vec::new(),
                        st,
                    )
                } else {
                    (
                        1,
                        q.n as i32,
                        q.k as i32,
                        q.group() as i32,
                        w,
                        Vec::new(),
                        st,
                    )
                }
            }
            crate::kernels::Weight::I8(q) => (
                0,
                q.n as i32,
                q.k as i32,
                0,
                Vec::new(),
                q.export_rowmajor(),
                Vec::new(),
            ),
        };
        let bias = l.b.clone().unwrap_or_default();
        HostLin { kind, n, k, group, wq, wf, ws, bias }
    }

    fn desc(&self) -> GpuLinearDesc {
        GpuLinearDesc {
            kind: self.kind,
            n: self.n,
            k: self.k,
            group: self.group,
            wq: ptr_or_null(&self.wq),
            wf: ptr_or_null(&self.wf),
            ws: ptr_or_null(&self.ws),
            bias: ptr_or_null(&self.bias),
        }
    }
}

fn attn_desc(a: &AttnWeights, in_proj: &HostLin, pos: &HostLin) -> GpuAttnDesc {
    GpuAttnDesc {
        in_proj: in_proj.desc(),
        pos: pos.desc(),
        heads: a.heads as i32,
        qd: a.qd as i32,
        pd: a.pd as i32,
    }
}

fn ff_desc(inp: &HostLin, out: &HostLin) -> GpuFFDesc {
    GpuFFDesc { inp: inp.desc(), out: out.desc() }
}

fn sa_desc(s: &SelfAttn, inp: &HostLin, out: &HostLin) -> GpuSelfAttnDesc {
    GpuSelfAttnDesc { inp: inp.desc(), out: out.desc(), heads: s.heads as i32 }
}

fn nonlin_desc(n: &NonlinAttn, inp: &HostLin, out: &HostLin) -> GpuNonlinDesc {
    GpuNonlinDesc { inp: inp.desc(), out: out.desc(), hid: n.hid as i32 }
}

fn conv_desc(c: &Conv, inp: &HostLin, out: &HostLin) -> GpuConvDesc {
    GpuConvDesc {
        inp: inp.desc(),
        out: out.desc(),
        dim: c.dim as i32,
        kernel: c.kernel as i32,
        causal_w: c.causal_w.as_ptr(),
        causal_b: c.causal_b.as_ptr(),
        chunk_w: c.chunk_w.as_ptr(),
        chunk_b: c.chunk_b.as_ptr(),
        scale: c.scale.as_ptr(),
    }
}

pub(crate) struct GpuEncoder {
    ptr: *mut c_void,
    enc_dim: usize,
    d0: usize,
    pos_dim: usize,
    /// Relative positional encodings by signed integer offset `-cap..=cap`, rows of `pos_dim`.
    /// Every encode of any length reuses these rows run-length-contiguous (same `rel_pe(v)` values).
    pe: std::sync::Mutex<PeCache>,
}

struct PeCache {
    cap: usize,
    rows: Vec<f32>,
}

impl PeCache {
    fn ensure(&mut self, need: usize, pos_dim: usize) {
        if need <= self.cap && !self.rows.is_empty() {
            return;
        }
        // First call covers every encode length the file/stream paths use (a few seconds to tens of seconds),
        // so later, slightly different probe lengths never reallocate or retrigger the table build.
        let cap = need.max(2048).max(self.cap.saturating_mul(2));
        let mut rows = vec![0f32; (2 * cap + 1) * pos_dim];
        let total = 2 * cap + 1;
        crate::par::chunks_mut(&mut rows, 64 * pos_dim, total * pos_dim * 16, |b, o| {
            for (i, row) in o.chunks_exact_mut(pos_dim).enumerate() {
                crate::model::rel_pe((b * 64 + i) as f32 - cap as f32, pos_dim, row);
            }
        });
        self.cap = cap;
        self.rows = rows;
    }
}

// The GPU weights are read-only after construction; encode calls are serialized by the
// caller's single-threaded transcription driver (the C API runs calls on the caller's thread).
unsafe impl Send for GpuEncoder {}
unsafe impl Sync for GpuEncoder {}

impl GpuEncoder {
    pub(crate) fn new(m: &Model) -> Option<GpuEncoder> {
        if matches!(std::env::var("TINYASR_VULKAN").as_deref(), Ok("0")) {
            return None;
        }
        if m.embed.is_none() || m.stacks.is_empty() {
            return None;
        }
        let ptr = unsafe { tinyasr_vulkan_new() };
        if ptr.is_null() {
            if debug_enabled() {
                eprintln!("tinyasr Vulkan: init failed: {}", gpu_error());
            }
            return None;
        }
        let enc_dim = m.stacks.iter().map(|s| s.dim).max().unwrap_or(0);
        let d0 = m.embed.as_ref().map_or(0, |e| e.out.n());
        let mut e = GpuEncoder {
            ptr,
            enc_dim,
            d0,
            pos_dim: m.pos_dim,
            pe: std::sync::Mutex::new(PeCache { cap: 0, rows: Vec::new() }),
        };
        if let Err(msg) = e.build(m) {
            if debug_enabled() {
                eprintln!("tinyasr Vulkan: upload failed: {msg}");
            }
            unsafe { tinyasr_vulkan_free(ptr) };
            return None;
        }
        Some(e)
    }

    fn check(&self, r: i32) -> Result<(), String> {
        if r == 1 {
            Ok(())
        } else {
            Err(gpu_error())
        }
    }

    fn build(&mut self, m: &Model) -> Result<(), String> {
        let embed = m.embed.as_ref().unwrap();
        let n_langs = m.lang_vec.len();
        let mut lang_flat = Vec::with_capacity(n_langs * self.d0);
        for lv in &m.lang_vec {
            lang_flat.extend_from_slice(lv);
        }
        let r = unsafe {
            tinyasr_vulkan_set_meta(
                self.ptr,
                self.d0 as i32,
                m.pos_dim as i32,
                n_langs as i32,
                self.enc_dim as i32,
                m.out_down.len() as i32,
                lang_flat.as_ptr(),
                m.out_down.as_ptr(),
            )
        };
        self.check(r)?;

        self.upload_embed(embed)?;
        for st in &m.stacks {
            let sptr = unsafe {
                tinyasr_vulkan_add_stack(
                    self.ptr,
                    st.dim as i32,
                    st.ds as i32,
                    st.down.as_ptr(),
                    st.down.len() as i32,
                    st.combine.as_ptr(),
                )
            };
            if sptr.is_null() {
                return Err(gpu_error());
            }
            for layer in &st.layers {
                self.upload_layer(sptr, layer)?;
            }
        }
        Ok(())
    }

    fn upload_embed(&mut self, e: &Embed) -> Result<(), String> {
        let c0 = HostLin::from(&e.c0);
        let c1 = HostLin::from(&e.c1);
        let c2 = HostLin::from(&e.c2);
        let pw1 = HostLin::from(&e.pw1);
        let pw2 = HostLin::from(&e.pw2);
        let out = HostLin::from(&e.out);
        let desc = GpuEmbedDesc {
            c0: c0.desc(),
            c1: c1.desc(),
            c2: c2.desc(),
            dw_w: e.dw_w.as_ptr(),
            dw_b: e.dw_b.as_ptr(),
            pw1: pw1.desc(),
            pw2: pw2.desc(),
            out: out.desc(),
            norm_bias: e.norm.bias.as_ptr(),
            norm_scale: e.norm.scale,
        };
        let r = unsafe { tinyasr_vulkan_set_embed(self.ptr, &desc) };
        self.check(r)
    }

    fn upload_layer(&mut self, stack: *mut c_void, l: &Layer) -> Result<(), String> {
        let a_in = HostLin::from(&l.attn.in_proj);
        let a_pos = HostLin::from(&l.attn.pos);
        let ff1_in = HostLin::from(&l.ff1.inp);
        let ff1_out = HostLin::from(&l.ff1.out);
        let ff2_in = HostLin::from(&l.ff2.inp);
        let ff2_out = HostLin::from(&l.ff2.out);
        let ff3_in = HostLin::from(&l.ff3.inp);
        let ff3_out = HostLin::from(&l.ff3.out);
        let nl_in = HostLin::from(&l.nonlin.inp);
        let nl_out = HostLin::from(&l.nonlin.out);
        let sa1_in = HostLin::from(&l.sa1.inp);
        let sa1_out = HostLin::from(&l.sa1.out);
        let sa2_in = HostLin::from(&l.sa2.inp);
        let sa2_out = HostLin::from(&l.sa2.out);
        let c1_in = HostLin::from(&l.conv1.inp);
        let c1_out = HostLin::from(&l.conv1.out);
        let c2_in = HostLin::from(&l.conv2.inp);
        let c2_out = HostLin::from(&l.conv2.out);
        let desc = GpuLayerDesc {
            attn: attn_desc(&l.attn, &a_in, &a_pos),
            ff1: ff_desc(&ff1_in, &ff1_out),
            ff2: ff_desc(&ff2_in, &ff2_out),
            ff3: ff_desc(&ff3_in, &ff3_out),
            nonlin: nonlin_desc(&l.nonlin, &nl_in, &nl_out),
            sa1: sa_desc(&l.sa1, &sa1_in, &sa1_out),
            sa2: sa_desc(&l.sa2, &sa2_in, &sa2_out),
            conv1: conv_desc(&l.conv1, &c1_in, &c1_out),
            conv2: conv_desc(&l.conv2, &c2_in, &c2_out),
            norm_bias: l.norm.bias.as_ptr(),
            norm_scale: l.norm.scale,
            bypass: l.bypass.as_ptr(),
            bypass_mid: l.bypass_mid.as_ptr(),
        };
        let r = unsafe { tinyasr_vulkan_stack_add_layer(self.ptr, stack, &desc) };
        self.check(r)
    }

    /// Shape checks for one encode and pointers into the cached relative-positional-encoding table.
    /// None if the input is too short/invalid.
    fn encode_prepare<'a>(
        &self,
        m: &Model,
        feats: &[f32],
        t: usize,
        lang: usize,
        cache: &'a mut PeCache,
    ) -> Option<Vec<*const f32>> {
        fn conv_len(t: usize, st: usize) -> Option<usize> {
            if t < 3 {
                None
            } else {
                Some((t - 3) / st + 1)
            }
        }
        if feats.len() < t * 80 || lang >= m.lang_vec.len() {
            return None;
        }
        let t0 = conv_len(t, 1)?;
        let t1 = conv_len(t0, 2)?;
        let tc = conv_len(t1, 1)?;
        if tc == 0 {
            return None;
        }
        let pos_dim = self.pos_dim;
        let max_need = m
            .stacks
            .iter()
            .map(|st| {
                let tl = if st.ds == 1 { tc } else { (tc + st.ds - 1) / st.ds };
                tl.saturating_sub(1)
            })
            .max()
            .unwrap_or(0);
        cache.ensure(max_need, pos_dim);
        let cap = cache.cap;
        let base = cache.rows.as_ptr();
        Some(
            m.stacks
                .iter()
                .map(|st| {
                    let tl = if st.ds == 1 { tc } else { (tc + st.ds - 1) / st.ds };
                    // Rows for v = -(tl - 1) ..= tl - 1 start at index cap - (tl - 1).
                    unsafe { base.add((cap - (tl - 1)) * pos_dim) }
                })
                .collect(),
        )
    }

    /// Start an encode asynchronously (the result is fetched with `finish`).
    pub(crate) fn encode_begin(&self, m: &Model, feats: &[f32], t: usize, lang: usize) -> bool {
        let mut cache = self.pe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pe_ptrs) = self.encode_prepare(m, feats, t, lang, &mut cache) else {
            return false;
        };
        let r = unsafe {
            tinyasr_vulkan_encode_begin(
                self.ptr,
                feats.as_ptr(),
                t as i32,
                lang as i32,
                pe_ptrs.as_ptr(),
                m.stacks.len() as i32,
            )
        };
        // `tinyasr_vulkan_encode_begin` copies the positional encodings into the persistent pinned/device staging
        // before returning, so the cache can be reused by the next encode immediately.
        drop(cache);
        if r != 1 {
            if debug_enabled() {
                eprintln!("tinyasr Vulkan: encode begin failed: {}", gpu_error());
            }
            return false;
        }
        true
    }

    pub(crate) fn ready(&self) -> bool {
        let r = unsafe { tinyasr_vulkan_ready(self.ptr) };
        if r < 0 && debug_enabled() {
            eprintln!("tinyasr Vulkan: ready failed: {}", gpu_error());
        }
        r == 1
    }

    pub(crate) fn finish(&self) -> Option<(Vec<f32>, usize)> {
        let mut outp: *const f32 = core::ptr::null();
        let mut out_t: i32 = 0;
        let r = unsafe { tinyasr_vulkan_encode_end(self.ptr, &mut outp, &mut out_t) };
        if r != 1 || outp.is_null() || out_t < 0 {
            if debug_enabled() {
                eprintln!("tinyasr Vulkan: encode end failed: {}", gpu_error());
            }
            return None;
        }
        let n = out_t as usize * self.enc_dim;
        let out = unsafe { core::slice::from_raw_parts(outp, n) }.to_vec();
        Some((out, out_t as usize))
    }

    pub(crate) fn encode(&self, m: &Model, feats: &[f32], t: usize, lang: usize) -> Option<(Vec<f32>, usize)> {
        if !self.encode_begin(m, feats, t, lang) {
            return None;
        }
        self.finish()
    }
}

impl Drop for GpuEncoder {
    fn drop(&mut self) {
        unsafe { tinyasr_vulkan_free(self.ptr) };
    }
}
