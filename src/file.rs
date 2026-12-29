//! A finished recording: only the full-context pass, piece by piece, fed in chunks.
//!
//! Audio is fed via [`Transcription::push`] in arbitrary chunks (and ended with [`Transcription::finish`]). Silero VAD
//! runs incrementally as audio arrives, and already-decoded audio is drained behind a sliding window so long
//! recordings (tens of minutes or hours) use constant RAM (~2–3 MiB). Each piece runs from the end of the last one to
//! the end of the sentence: a pause where the end-of-turn head says the speaker has finished (asked at 0.24 s into
//! each pause, as live), or 3 s of silence; at most 20 s. It is decoded with the live session's pause compression and
//! left context (a piece the head ended: from the encoder output the head read, `next_here`); a piece cut at 20 s
//! keeps its words up to the last . ? ! (else up to its longest pause) and the rest is decoded again with the next
//! piece, as the live session does.

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::{EncodeStart, Token};

use crate::session::{CAP, FR, PAD, SR, close, compress, longest_pause, open_end};
use crate::text::{W, balance_quotes, cap, end_mark, heard_until, is_end, show_quotes, spans, trim_trail, units, words};
use crate::vad::{CHUNK, VadState};
use crate::{Models, Word};

/// Frames of silence that end a sentence.
const LONG: usize = 75;
/// Maximum left context frames a subsequent piece may request (4 s).
const MAX_CTX: usize = (4 * SR / FR) as usize;

/// Recognition of a recording fed in chunks; pull decoded pieces with [`Self::next`] (or `Iterator`).
pub struct Transcription<'m> {
    m: &'m Models,
    audio: Vec<f32>, // sliding window from `base_frame * FR` onward (may end with a partial frame before `finish`)
    vf: Vec<bool>,   // speech flags per frame from `base_frame` onward (as far as needed; see `heard_to`)
    base_frame: usize,
    total_samples: usize, // total samples pushed so far (excluding final zero-padding)
    audio_eof: bool,      // true after `finish()`
    vad: VadState,        // where the VAD is: its state, whether it's in speech, the global samples it has heard
    vad_in: bool,
    vad_done: usize,
    lang: usize, // its place among the model's languages
    beam: usize,
    open0: usize,        // global frame where the next piece starts
    ctx: usize,          // frames of left context for it
    eou_tried_to: usize, // global frame up to which EOU was already checked for the current `open0`
    ended: bool,
    last_end: f64, // end of the last word given out (s)
    para: crate::tinypar::ParaState,
    pending: alloc::collections::VecDeque<Vec<Word>>, // multi-piece lookahead (~4 pieces) when tinypar is bound
    ctx_graph: Option<crate::context::ContextGraph>, // context biasing
    eof: bool,
    job: Option<Job>,
    eou_res: Option<EouRes>,
    open0_min_n: usize, // 0.5 s-grid feed frame count at which `open0` was set (silence-skip lower bound)
    spec_after: Option<(usize, usize, usize)>, // (open0, open0_min_n, tried_to) for a job speculatively started for the next piece
}

enum Job {
    Eou { map: Vec<i64>, b0: usize, x: Vec<f32> },
    EouFull { b0: usize, x: Vec<f32> },
    Piece { map: Vec<i64>, x: Vec<f32>, st: PieceState },
}

struct PieceState {
    b: usize,
    end: bool,
    full: bool,
    last: bool,
    heard: Option<f64>,
    quiet: usize,
}

enum EouRes {
    Share { map: Vec<i64>, enc: Vec<f32>, te: usize, b0: usize },
    Full { b0: usize },
}

/// Frames of buffered audio ahead of `open0` allowed while an encode is in flight (constant RAM).
const AHEAD_CAP: usize = (40 * 16000 / 640) as usize;

impl<'m> Transcription<'m> {
    /// Start a chunked full-context transcription. Feed 16 kHz mono audio with [`Self::push`], call [`Self::finish`]
    /// at end-of-audio, and pull decoded pieces via [`Iterator::next`].
    /// `lang`: the one language to recognize in, as for [`crate::Session::new`] (a list is an error: choose with
    /// [`crate::lid::Model::detect`] first).
    /// `beam`: beam width of the decoding ([`crate::DEFAULT_BEAM`]; 1: greedy, fastest).
    pub fn new(m: &'m Models, lang: &str, beam: usize) -> Result<Transcription<'m>, String> {
        let lang = m.one_lang(lang)?;
        Ok(Transcription {
            m, audio: Vec::new(), vf: Vec::new(), base_frame: 0, total_samples: 0, audio_eof: false,
            vad: VadState::new(), vad_in: false, vad_done: 0,
            lang, beam: beam.max(1), open0: 0, ctx: 0, eou_tried_to: 0, ended: true, last_end: 0.0,
            para: crate::tinypar::ParaState::new(), pending: alloc::collections::VecDeque::new(),
            ctx_graph: None, eof: false, job: None, eou_res: None, open0_min_n: 0, spec_after: None,
        })
    }

    /// Bias beam search toward rare / OOV words automatically extracted from prioritized raw text sources
    /// `(text, weight)` (e.g. chat title = 2.0, video caption = 1.3, chat description/bio = 1.0).
    /// Common words that the model already knows as a single BPE token are filtered out automatically.
    /// Pass `score <= 0.0` for [`crate::DEFAULT_CONTEXT_SCORE`], or empty `sources` to clear biasing.
    pub fn set_context(&mut self, sources: &[(&str, f32)], score: f32) {
        if sources.is_empty() || sources.iter().all(|(s, w)| s.trim().is_empty() || *w <= 0.0) {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context(self.lang, sources, score);
    }

    /// Bias beam search toward explicit hotword phrases. Pass empty `phrases` to clear biasing.
    pub fn set_context_phrases(&mut self, phrases: &[&str], score: f32) {
        if phrases.is_empty() {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context_phrases(self.lang, phrases, score);
    }

    /// Append a chunk of 16 kHz mono f32 samples. Ignored after [`Self::finish`].
    pub fn push(&mut self, pcm: &[f32]) {
        if self.audio_eof || pcm.is_empty() {
            return;
        }
        self.audio.extend_from_slice(pcm);
        self.total_samples += pcm.len();
    }

    /// Mark end-of-audio: pads any trailing partial 40 ms frame with zeros and allows remaining pieces to flush.
    pub fn finish(&mut self) {
        if self.audio_eof {
            return;
        }
        self.audio_eof = true;
        let rem = self.audio.len() % FR as usize;
        if rem != 0 {
            self.audio.resize(self.audio.len() + (FR as usize - rem), 0.0);
        }
    }

    /// Global count of complete 40 ms frames available so far.
    #[inline]
    fn total_frames(&self) -> usize {
        self.base_frame + self.audio.len() / FR as usize
    }

    #[inline]
    fn audio_slice(&self, f0: usize, f1: usize) -> &[f32] {
        let s = f0.saturating_sub(self.base_frame) * FR as usize;
        let e = (f1.saturating_sub(self.base_frame) * FR as usize).min(self.audio.len());
        &self.audio[s.min(e)..e]
    }

    #[inline]
    fn vf_slice(&self, f0: usize, f1: usize) -> &[bool] {
        let s = f0.saturating_sub(self.base_frame);
        let e = f1.saturating_sub(self.base_frame).min(self.vf.len());
        &self.vf[s.min(e)..e]
    }

    #[inline]
    fn vf_at(&self, f: usize) -> bool {
        f.checked_sub(self.base_frame).and_then(|i| self.vf.get(i).copied()).unwrap_or(false)
    }

    /// Drop audio and VAD flags behind the active sliding window, always keeping at least
    /// `MAX_CTX` (4 s) before `open0` so a subsequent cut requesting 4 s of left context never underflows.
    fn drain_old(&mut self) {
        let keep = self.open0.saturating_sub(self.ctx.max(MAX_CTX)).min(self.vad_done / FR as usize);
        if keep > self.base_frame {
            let drop_f = (keep - self.base_frame).min(self.vf.len()).min(self.audio.len() / FR as usize);
            if drop_f > 0 {
                self.audio.drain(..drop_f * FR as usize);
                self.vf.drain(..drop_f);
                self.base_frame += drop_f;
            }
        }
    }

    /// The speech flags (per 40 ms frame, from p > vad_on until p <= vad_off, as live) up to global frame `to`:
    /// the VAD goes on from where it stopped, so they are the same as heard all at once, and a long recording's first
    /// piece doesn't wait for all of it to be heard.
    fn heard_to(&mut self, to: usize) {
        let to = to.min(self.total_frames());
        let (vad_on, vad_off) = (self.m.asr.vad_on, self.m.asr.vad_off);
        let base_samp = self.base_frame * FR as usize;
        let f_start = self.base_frame + self.vf.len();
        if f_start >= to {
            return;
        }
        let end_to = to * FR as usize;
        let off = self.vad_done.saturating_sub(base_samp);
        let mut n_chunks = end_to.saturating_sub(self.vad_done) / CHUNK;
        if off < self.audio.len() {
            n_chunks = n_chunks.min((self.audio.len() - off) / CHUNK);
        } else {
            n_chunks = 0;
        }
        if n_chunks == 0 {
            for _ in f_start..to {
                self.vf.push(self.vad_in);
            }
            return;
        }
        let probs = self.m.vad.chunks(&mut self.vad, &self.audio[off..off + n_chunks * CHUNK]);
        let mut ci = 0usize;
        for f in f_start..to {
            let frame_end = (f + 1) * FR as usize;
            while ci < probs.len() && self.vad_done + CHUNK <= frame_end {
                let p = probs[ci];
                self.vad_in = p > vad_on || (self.vad_in && p > vad_off);
                self.vad_done += CHUNK;
                ci += 1;
            }
            self.vf.push(self.vad_in);
        }
    }

    /// The first global frame of speech from `from` on, if any (heard as far as available).
    fn speech_from(&mut self, from: usize) -> Option<usize> {
        const STEP: usize = 250; // 10 s heard at a time
        let n = self.total_frames();
        let mut i = from;
        while i < n {
            self.heard_to(i + STEP);
            let end = self.base_frame + self.vf.len();
            if let Some(f) = (i..end).find(|&f| self.vf_at(f)) {
                return Some(f);
            }
            i = end;
        }
        None
    }

    /// The transcription's language: the model's own code for the one given.
    pub fn lang(&self) -> &str {
        self.m.code(self.lang)
    }

    /// Audio length fed so far (s).
    pub fn duration(&self) -> f32 {
        let padded = self.total_samples.div_ceil(FR as usize) * FR as usize;
        padded as f32 / SR as f32
    }

    /// Where the next piece starts (s): progress.
    pub fn position(&self) -> f32 {
        (self.open0 as i64 * FR) as f32 / SR as f32
    }

    /// The words out, timed by [`spans`] from the last word given out.
    fn out(&mut self, ws: &[W]) -> Vec<Word> {
        let vf = &self.vf;
        let base = self.base_frame;
        let ws = units(ws.to_vec(), self.m.asr.langs[self.lang].units); // Khmer syllables, Chinese characters
        let sp = spans(&ws, self.last_end, |f| usize::try_from(f).ok().and_then(|i| i.checked_sub(base)).and_then(|i| vf.get(i).copied()));
        if let Some(&(_, e)) = sp.last() {
            self.last_end = e as f64;
        }
        ws.into_iter().zip(sp).map(|(w, (start, end))| Word { text: show_quotes(w.w, &self.m.asr.langs[self.lang]), start, end, join: w.join }).collect()
    }
}

impl Iterator for Transcription<'_> {
    type Item = Vec<Word>;

    fn next(&mut self) -> Option<Vec<Word>> {
        let m = self.m;
        if let Some(ref para) = m.para {
            if self.pending.is_empty() && !self.eof {
                match m.with_threads(|| self.next_here()) {
                    Some(w) => self.pending.push_back(w),
                    None => {
                        if self.audio_eof {
                            self.eof = true;
                        } else {
                            return None;
                        }
                    }
                }
            }
            // a piece tinypar asks nothing about (a recording's first ~300 characters…) reads no lookahead: it's out
            // at once, the same as after the pieces below are decoded
            let ready = self.pending.front().is_some_and(|w| !self.para.reads_lookahead(w));
            // Buffer up to 4 upcoming pieces (~10-16 sentences) so tinypar has rich bidirectional future context!
            while !ready && !self.eof && self.pending.len() < 5 {
                match m.with_threads(|| self.next_here()) {
                    Some(w) => self.pending.push_back(w),
                    None => {
                        if self.audio_eof {
                            self.eof = true;
                        } else {
                            return None;
                        }
                    }
                }
            }
            let cur_w = self.pending.pop_front()?;
            let mut la_words = Vec::new();
            for pw in &self.pending {
                la_words.extend_from_slice(pw);
            }
            let la_sents = crate::tinypar::ParaState::split_texts(&la_words);
            return Some(self.para.format_piece(para, cur_w, &la_sents, m.code(self.lang)));
        }
        m.with_threads(|| self.next_here())
    }
}

/// Silence frames before the end-of-turn head is evaluated: 0.24 s into a pause (6 frames) plus the
/// lookahead needed to confirm it (6 more). Longer waits skip wasted head evaluations on short pauses
/// but use the same audio/head input when they do run (TINYASR_EOU_QUIET overrides; default 24).
fn eou_quiet() -> usize {
    #[cfg(feature = "std")]
    {
        static Q: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *Q.get_or_init(|| std::env::var("TINYASR_EOU_QUIET").ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v >= 12).unwrap_or(24))
    }
    #[cfg(not(feature = "std"))]
    {
        24
    }
}
impl Transcription<'_> {
    fn next_here(&mut self) -> Option<Vec<Word>> {
        while self.job.is_some() {
            // While the GPU encodes, advance the VAD on buffered audio in ~5 s batches (bounded read-ahead).
            let cap = self.open0.saturating_add(AHEAD_CAP);
            let to = self.total_frames().min(cap);
            let heard = self.base_frame + self.vf.len();
            let mut ready = self.audio_eof || self.total_frames() > cap || self.m.asr.encode_audio_ready();
            if !ready {
                if to > heard + 125 {
                    self.heard_to(heard + 125);
                } else if to >= heard + 125 {
                    self.heard_to(to);
                }
                if self.m.asr.encode_audio_ready() || self.audio_eof {
                    ready = true;
                }
            }
            if ready {
                self.heard_to(to);
            } else {
                return None;
            }
            let job = self.job.take().unwrap();
            match job {
                Job::Eou { map, b0, x } => {
                    let enc_res = match self.m.asr.encode_audio_finish() {
                        Some(e) => Some(e),
                        None => self.m.asr.encode_audio(&x, self.lang),
                    };
                    // Speculatively start encoding the next pause candidate while the CPU runs the head on this
                    // one (the GPU would otherwise idle through `head_on`).
                    let mut spec = None;
                    if self.m.asr.has_gpu() && enc_res.is_some() {
                        if let Some(first) = self.speech_from(self.open0) {
                            let cap_end = first + (CAP / FR) as usize;
                            spec = self.try_speculate_eou(first, cap_end, eou_quiet());
                        }
                    }
                    let p = enc_res.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                    if p.is_some_and(|p| p > 0.5) {
                        if let Some((enc, te)) = enc_res {
                            self.eou_res = Some(EouRes::Share { map, enc, te, b0 });
                        }
                        break;
                    } else if let Some(j) = spec {
                        self.job = Some(j);
                        continue;
                    }
                    break;
                }
                Job::EouFull { b0, x } => {
                    let enc_res = match self.m.asr.encode_audio_finish() {
                        Some(e) => Some(e),
                        None => self.m.asr.encode_audio(&x, self.lang),
                    };
                    let mut spec = None;
                    if self.m.asr.has_gpu() && enc_res.is_some() {
                        if let Some(first) = self.speech_from(self.open0) {
                            let cap_end = first + (CAP / FR) as usize;
                            spec = self.try_speculate_eou(first, cap_end, eou_quiet());
                        }
                    }
                    let p = enc_res.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                    if p.is_some_and(|p| p > 0.5) {
                        self.eou_res = Some(EouRes::Full { b0 });
                        break;
                    } else if let Some(j) = spec {
                        self.job = Some(j);
                        continue;
                    }
                    break;
                }
                Job::Piece { map, x, st } => {
                    let enc = self.m.asr.encode_audio_finish();
                    if !st.full {
                        self.speculate_next_piece(st.b);
                    }
                    let cg = self.ctx_graph.as_ref();
                    let tk = match enc {
                        Some((enc, te)) => self.m.asr.search(&enc, te, self.lang, self.beam, false, cg),
                        None => self.m.asr.full(&x, self.lang, self.beam, false, cg),
                    };
                    return self.finish_piece(map, tk, st);
                }
            }
        }
        let n = self.total_frames();
        let tail_pad = (SR / FR) as usize;
        // when the end-of-turn head ends the sentence, the piece is decoded from the encoder output the
        // head has just read: one encoder pass, not two. That audio ends 0.24 s into the pause, with no silence added
        // (the head needs it so: with 0.8 s more silence heard, its P falls from ~0.95 to ~0.4); the words come out
        // the same or better (FLEURS, LibriSpeech, Golos, VOA: WER within +-0.3 of decoding the piece again with the
        // silence added, no last words lost)
        let share = self.m.asr.has_head();
        loop {
            let Some(first) = self.speech_from(self.open0) else {
                if !self.audio_eof && self.ctx == 0 {
                    // Discard pure silence behind `open0` so long silent stretches don't grow the buffer.
                    let g = grid_last_le(n).unwrap_or(0);
                    self.open0 = g;
                    self.open0_min_n = g;
                    self.eou_tried_to = 0;
                    self.drain_old();
                }
                return None;
            };
            // Keep the default wrapper's 0.5 s lock-step feed semantics independent of how far async buffering
            // (or a larger push batch) has read ahead: silence before the first speech is dropped to the last
            // 0.5 s push boundary before it became visible.
            if self.ctx == 0 {
                if let Some(cand) = grid_last_le(first) {
                    if cand >= self.open0_min_n && cand > self.open0 {
                        self.open0 = cand;
                    }
                }
            }
            // the piece: up to 3 s of silence, at most CAP of audio from its first speech
            let cap_end = first + (CAP / FR) as usize;
            // its flags, the 0.24 s looked into after it, and some for the words' times (see `out`)
            self.heard_to(cap_end + 6 + tail_pad);
            let (mut b, mut quiet, mut eou) = (first, 0, false);
            let mut pre = None; // the frame map and encoder output the head read
            let mut heard = None; // and where its audio stops (s)
            let q_wait = eou_quiet();
            if let Some(res) = self.eou_res.take() {
                match res {
                    EouRes::Share { map, enc, te, b0 } => {
                        b = (b0 + 6).min(n);
                        eou = true;
                        pre = Some((map, (enc, te)));
                        heard = Some((b0 as i64 * FR) as f64 / SR as f64);
                    }
                    EouRes::Full { b0 } => {
                        b = (b0 + 6).min(n);
                        eou = true;
                    }
                }
            }
            while !eou && b < n && b < cap_end && quiet < LONG {
                quiet = if self.vf_at(b) { 0 } else { quiet + 1 };
                b += 1;
                // 0.24 s into a pause: has the speaker finished? (the turn so far, <= 30 s; ended at 0.48 s of silence)
                if quiet == q_wait && self.m.asr.has_head() {
                    let b0 = b - (q_wait - 6);
                    if !self.audio_eof && b0 + 6 + tail_pad > n {
                        // Need 0.24 s to confirm the pause + 1.0 s lookahead for `spans` before running EOU.
                        return None;
                    }
                    if b0 > self.eou_tried_to && self.vf_slice(b0, (b0 + 6).min(n)).iter().all(|v| !v) {
                        self.eou_tried_to = b0;
                        let p = if share && self.ctx == 0 {
                            // the turn as a decoding hears it (long silences cut), up to this point of the pause
                            let (mut x, map) = compress(self.audio_slice(self.open0, b0), self.vf_slice(self.open0, b0), self.open0 as i64);
                            x.truncate(map.len() * FR as usize);
                            let e = match self.m.asr.encode_audio_start(&x, self.lang) {
                                EncodeStart::Pending if !self.audio_eof => {
                                    self.job = Some(Job::Eou { map, b0, x });
                                    return None;
                                }
                                EncodeStart::Pending => match self.m.asr.encode_audio_finish() {
                                    Some(e) => Some(e),
                                    None => self.m.asr.encode_audio(&x, self.lang),
                                },
                                EncodeStart::Ready(e) => e,
                            };
                            let p = e.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                            if p.is_some_and(|p| p > 0.5) {
                                pre = e.map(|e| (map, e));
                                heard = Some((b0 as i64 * FR) as f64 / SR as f64);
                            }
                            p
                        } else {
                            let from = self.open0.max(b0.saturating_sub(750));
                            let x = self.audio_slice(from, b0).to_vec();
                            let e = match self.m.asr.encode_audio_start(&x, self.lang) {
                                EncodeStart::Pending if !self.audio_eof => {
                                    self.job = Some(Job::EouFull { b0, x });
                                    return None;
                                }
                                EncodeStart::Pending => match self.m.asr.encode_audio_finish() {
                                    Some(e) => Some(e),
                                    None => self.m.asr.encode_audio(&x, self.lang),
                                },
                                EncodeStart::Ready(e) => e,
                            };
                            e.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1)
                        };
                        if p.is_some_and(|p| p > 0.5) {
                            b = (b0 + 6).min(n);
                            eou = true;
                            break;
                        }
                    }
                }
            }
            let end = eou || quiet >= LONG; // the sentence is over: a dot if the model wrote none
            if !self.audio_eof {
                // Before EOF, wait until the piece reaches a boundary (EOU, 3 s silence, or 20 s cap)
                // plus 1 s of VAD lookahead for `spans`.
                if (!end && b < cap_end) || b + tail_pad > n {
                    return None;
                }
            }
            let full = !end && b >= cap_end && (b < n || !self.audio_eof); // cut short: more speech may follow
            let last = !end && self.audio_eof && b >= n; // the audio ends inside the sentence
            let a = self.open0.saturating_sub(self.ctx).max(self.base_frame);
            let st = PieceState { b, end, full, last, heard, quiet };
            if pre.is_some() && !st.full {
                self.speculate_next_piece(st.b);
            }
            let cg = self.ctx_graph.as_ref();
            let (map, tk) = match pre {
                Some((map, (enc, te))) => (map, self.m.asr.search(&enc, te, self.lang, self.beam, false, cg)),
                None => {
                    let (x, map) = compress(self.audio_slice(a, b), self.vf_slice(a, b), a as i64);
                    let e = match self.m.asr.encode_audio_start(&x, self.lang) {
                        EncodeStart::Pending if !self.audio_eof => {
                            self.job = Some(Job::Piece { map, x, st });
                            return None;
                        }
                        EncodeStart::Pending => match self.m.asr.encode_audio_finish() {
                            Some(e) => Some(e),
                            None => self.m.asr.encode_audio(&x, self.lang),
                        },
                        EncodeStart::Ready(e) => e,
                    };
                    let tk = match e {
                        Some((enc, te)) => self.m.asr.search(&enc, te, self.lang, self.beam, false, cg),
                        None => Vec::new(),
                    };
                    (map, tk)
                }
            };
            return self.finish_piece(map, tk, st);
        }
    }

    /// Start the first EOU probe of the next piece (when the current piece ends at a known frame `b`) so its GPU
    /// encode overlaps this piece's CPU search.
    fn speculate_next_piece(&mut self, b: usize) {
        if self.audio_eof || !self.m.asr.has_gpu() || self.job.is_some() || self.spec_after.is_some() {
            return;
        }
        let Some(first) = self.speech_from(b) else { return };
        let min_n = self.piece_decode_n(b, 0);
        let mut open_next = b;
        if let Some(cand) = grid_last_le(first) {
            if cand >= min_n && cand > open_next {
                open_next = cand;
            }
        }
        let cap_end = first + (CAP / FR) as usize;
        let tail_pad = (SR / FR) as usize;
        self.heard_to(cap_end + 6 + tail_pad);
        if let Some((x, map, b0)) = self.find_next_eou(open_next, 0, first, cap_end, eou_quiet(), 0) {
            if let EncodeStart::Pending = self.m.asr.encode_audio_start(&x, self.lang) {
                if let Some(map) = map {
                    self.job = Some(Job::Eou { map, b0, x });
                } else {
                    self.job = Some(Job::EouFull { b0, x });
                }
                self.spec_after = Some((open_next, min_n, b0));
            }
        }
    }

    /// Speculatively launch the next EOU probe for the current piece (used while the CPU evaluates the head of
    /// the previous probe). Returns the pending job to queue.
    fn try_speculate_eou(&mut self, first: usize, cap_end: usize, q_wait: usize) -> Option<Job> {
        if !self.m.asr.has_gpu() {
            return None;
        }
        let tried = self.eou_tried_to;
        let (x, map, b0) = self.find_next_eou(self.open0, self.ctx, first, cap_end, q_wait, tried)?;
        if let EncodeStart::Pending = self.m.asr.encode_audio_start(&x, self.lang) {
            self.eou_tried_to = b0;
            Some(match map {
                Some(map) => Job::Eou { map, b0, x },
                None => Job::EouFull { b0, x },
            })
        } else {
            None
        }
    }

    /// Audio (and, for the `ctx == 0` shared path, frame map) of the next EOU pause candidate, if already visible
    /// in the buffered audio/VAD flags.
    fn find_next_eou(&self, open0: usize, ctx: usize, first: usize, cap_end: usize, q_wait: usize, tried_to: usize) -> Option<(Vec<f32>, Option<Vec<i64>>, usize)> {
        if !self.m.asr.has_head() {
            return None;
        }
        let n = self.total_frames();
        let tail_pad = (SR / FR) as usize;
        let (mut b, mut quiet) = (first, 0usize);
        while b < n && b < cap_end && quiet < LONG {
            quiet = if self.vf_at(b) { 0 } else { quiet + 1 };
            b += 1;
            if quiet == q_wait {
                let b0 = b - (q_wait - 6);
                if !self.audio_eof && b0 + 6 + tail_pad > n {
                    return None;
                }
                if b0 > tried_to && self.vf_slice(b0, (b0 + 6).min(n)).iter().all(|v| !v) {
                    if ctx == 0 {
                        let (mut x, map) = compress(
                            self.audio_slice(open0, b0),
                            self.vf_slice(open0, b0),
                            open0 as i64,
                        );
                        x.truncate(map.len() * FR as usize);
                        return Some((x, Some(map), b0));
                    } else {
                        let from = open0.max(b0.saturating_sub(750));
                        return Some((self.audio_slice(from, b0).to_vec(), None, b0));
                    }
                }
            }
        }
        None
    }

    fn finish_piece(&mut self, map: Vec<i64>, tk: Vec<Token>, st: PieceState) -> Option<Vec<Word>> {
        let PieceState { b, end, full, last, heard, quiet } = st;
        let tk: Vec<Token> = if map.is_empty() {
            Vec::new()
        } else {
            tk.iter().map(|t| Token { frame: map[(t.frame as usize).min(map.len() - 1)] as u32, ..*t }).collect()
        };
        // the left context's own words are dropped
        let o0 = (self.open0 as i64 * FR) as f64 / SR as f64 - 0.02;
        let mut ws: Vec<W> = words(&self.m.asr.pieces, &tk, 0.0).into_iter().filter(|w| w.t >= o0).collect();
        if let (Some(t), Some(w)) = (heard, ws.last_mut()) {
            heard_until(w, t);
        }
        let (keep, next, ctx) = if !full || ws.len() < 2 {
            // a sentence end or the end of the audio
            if end {
                if let Some(last) = ws.last_mut() {
                    if !is_end(&last.w, &self.m.asr.langs[self.lang]) {
                        last.w = crate::compat::cat_char(trim_trail(&last.w, &self.m.asr.langs[self.lang]), end_mark(&self.m.asr.langs[self.lang]));
                    }
                }
            } else if last && ws.last().is_some_and(|w| open_end(&w.w, &self.m.asr.langs[self.lang])) {
                // the audio ends inside the sentence, with no mark or a plain full stop: the end-of-turn head (as
                // live, on the turn with at least 0.24 s of silence after it) gives a full stop if the speaker had
                // finished, "..." if not
                let from = self.open0.max(b.saturating_sub(750));
                let mut turn = self.audio_slice(from, b).to_vec();
                turn.resize(turn.len() + (PAD as usize - quiet.min(PAD as usize)) * FR as usize, 0.0);
                if let (Some(p), Some(w)) = (self.m.eou(&turn, self.lang), ws.last_mut()) {
                    w.w = close(&w.w, p > 0.5, &self.m.asr.langs[self.lang]);
                }
            }
            (ws.len(), b, 0)
        } else if let Some(j) = (0..ws.len() - 1).rev().find(|&j| is_end(&ws[j].w, &self.m.asr.langs[self.lang])) {
            (j + 1, cut(&ws, j), (SR / FR) as usize)
        } else {
            let j = longest_pause(&ws).unwrap_or(ws.len() - 2);
            (j + 1, cut(&ws, j), (4 * SR / FR) as usize)
        };
        let next = next.max(self.open0 + 1);
        ws.truncate(keep);
        let raw_spec = self.spec_after.take();
        let spec = raw_spec.filter(|_| ctx == 0 && !full);
        if raw_spec.is_some() && spec.is_none() {
            self.job = None;
        }
        if ws.is_empty() {
            if let Some((o, m, b0)) = spec {
                self.open0 = o;
                self.open0_min_n = m;
                self.eou_tried_to = b0;
            } else {
                self.open0 = next;
                self.open0_min_n = self.piece_decode_n(next, ctx);
                self.eou_tried_to = 0;
            }
            self.ctx = ctx;
            self.drain_old();
            return self.next_here();
        }
        let ended = is_end(&ws[ws.len() - 1].w, &self.m.asr.langs[self.lang]);
        if self.ended {
            ws[0].w = cap(&ws[0].w);
        }
        let out = self.out(&balance_quotes(ws));
        if let Some((o, m, b0)) = spec {
            self.open0 = o;
            self.open0_min_n = m;
            self.eou_tried_to = b0;
        } else {
            self.open0 = next;
            self.open0_min_n = self.piece_decode_n(next, ctx);
            self.eou_tried_to = 0;
        }
        self.ctx = ctx;
        self.drain_old();
        self.ended = ended;
        Some(out)
    }

    /// The push boundary at which a piece starting at `open0 = next` would have been decoded in lock-step
    /// feeding: the first push count reaching the 1 s `spans` lookahead past `next` (for `ctx == 0`).
    fn piece_decode_n(&self, next: usize, ctx: usize) -> usize {
        if ctx != 0 {
            return usize::MAX;
        }
        grid_first_ge(next + (SR / FR) as usize)
    }
}

/// Frame count after `k` default 0.5 s pushes of 16 kHz audio (8000 samples): floor(k * 12.5).
#[inline]
fn grid_n(k: usize) -> usize {
    k * 8000 / 640
}

/// Largest default-feed frame boundary <= `f` (None before the first 0.5 s push).
fn grid_last_le(f: usize) -> Option<usize> {
    let k = ((f + 1) * 640 - 1) / 8000;
    (k >= 1).then(|| grid_n(k))
}

/// Smallest default-feed frame boundary >= `need`.
fn grid_first_ge(need: usize) -> usize {
    let k = ((need * 640).div_ceil(8000)).max(1);
    grid_n(k)
}

/// Frame halfway between word j and j + 1.
fn cut(ws: &[W], j: usize) -> usize {
    ((ws[j].te + ws[j + 1].t) / 2.0 / 0.04 + 0.5) as usize
}
