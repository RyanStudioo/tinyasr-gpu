# API

## Rust API

Public types and functions live in `src/lib.rs`: `Models`, `Files`, `Session`, `Transcription`, `Options`, `Event`, `Word`, constants, and the `lid` module.

```rust
use tinyasr::{DEFAULT_BEAM, Event, Files, Models, Options, Session, Transcription, Word};

let asr = std::fs::read("model.tzf")?;
let vad = std::fs::read("silero_vad.onnx")?;
let mut models = Models::load(Files { asr: &asr, vad: &vad })?;   // or Models::load_file(...)
models.set_threads(2);
models.set_para_file(Some(std::path::Path::new("tinypar.tpar")))?;

let mut t = Transcription::new(&models, "en", DEFAULT_BEAM)?;
t.set_context(&[("Some rare name", 1.0)], 0.0);
t.push(&pcm);
t.finish();
for words in &mut t {
    for w in words {
        println!("{} [{:.2}-{:.2}] join={}", w.text, w.start, w.end, w.join);
    }
}

let mut s = Session::new(&models, "en", Options::default())?;
for event in s.push(&chunk).into_iter().chain(s.finish()) {
    match event {
        Event::Commit(words) | Event::Replace(words) => { /* final words */ }
        Event::Partial { open, tail } => { /* draft words */ }
        Event::Eou { at, p } => { /* end-of-turn diagnostics */ }
    }
}
```

Key controls:

- `Models::load` / `load_file` and `*_with_cuda` variants; `set_cuda`; `cuda_active()`.
- `set_threads` or `set_parallel_for`; results are bit-identical across thread counts.
- `set_para` / `set_para_file` for `tinypar`; `set_context` / `set_context_phrases` on sessions and transcriptions for context biasing.
- `cuda_built()`, `vulkan_built()`, `cuda_build_toolkit()`, `cuda_build_archs()`.

Language identification (`src/lid/mod.rs`):

```rust
let mut lid = tinyasr::lid::Model::from_bytes(&std::fs::read("tinylid.bin")?)?;
lid.set_vad(&std::fs::read("silero_vad.onnx")?)?;
let probs = lid.predict(&pcm, tinyasr::lid::Mode::Fast);
let best = lid.top(&probs, 3);
let lang = lid.detect(&pcm, &models.langs());   // Option<(String, f32)>
```

## C API

Headers: [`include/tinyasr.h`](https://github.com/RyanStudioo/tinyasr-gpu/blob/main/include/tinyasr.h) and [`include/tinylid.h`](https://github.com/RyanStudioo/tinyasr-gpu/blob/main/include/tinylid.h). The C ABI is gated by the `c-api` Cargo feature.

### Recognition

- `tinyasr_load` / `tinyasr_load_file` — load a `.tzf` recognizer (uncompressed, TZF7/6/5/4/3/2/1) and Silero VAD v5/v6 ONNX file.
- `tinyasr_set_para` / `tinyasr_set_para_file` — optional `tinypar` formatting.
- `tinyasr_lang_count` / `tinyasr_lang` — language codes of the loaded model.
- `tinyasr_set_threads` / `tinyasr_set_parallel_for` — CPU threading controls.
- `tinyasr_session_new` / `tinyasr_session_push` / `tinyasr_session_finish` / `tinyasr_session_free` — live audio; events are JSON arrays with `commit`, `replace`, `partial`, and `eou` objects.
- `tinyasr_file_new` / `tinyasr_file_push` / `tinyasr_file_finish` / `tinyasr_file_next` / `tinyasr_file_progress` / `tinyasr_file_position` / `tinyasr_file_free` — recorded audio; each next call returns a JSON array of `{"text","start","end"}`.
- `tinyasr_session_set_context` / `tinyasr_file_set_context` — context biasing from title, description, caption.

### Language ID

- `tinylid_load`, `tinylid_free`, `tinylid_num_languages`, `tinylid_language`.
- `tinylid_predict`, `tinylid_predict_parallel`, `tinylid_detect`, `tinylid_restrict`.
- `tinylid_set_threads`, `tinylid_set_parallel_for`.
- `tinylid_set_vad`, `tinylid_speech`, `tinylid_log_mel`.

### Contract notes

- Returned strings are UTF-8 JSON owned by the object, valid until its next call.
- Model files are validated on load; corrupted or wrong-version files return failure with an error message and never crash.
- Every function accepts NULL for its object; failed loads need no special cleanup path.
- Audio is mono `f32` at 16 kHz in `[-1, 1]`. Each recognition takes exactly one language code; lists are errors (use `tinylid_detect` first).
- `tinyasr_version()` reports API/model version 10.

See the header comments for exact signatures, threading details, Android/iOS affinity notes, and JSON schemas.
