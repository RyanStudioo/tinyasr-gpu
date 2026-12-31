# Quickstart

## Python

```python
from tinyasr_gpu import Model

model = Model("en-fa", threads=2)          # downloads/verifies model + VAD, or pass local paths
print(model.languages, model.cuda_active)

result = model.transcribe("lecture.mp3", language="en")
print(result.text)
for word in result.words:
    print(word.start, word.end, word.text)

with model.stream(language="en") as stream:
    for event in stream.push(pcm_s16le):   # raw 16 kHz mono s16le, <= 1 s per push
        print(event)                        # Partial / Commit
    for event in stream.finish():
        print(event)
```

`Model(model, *, vad=None, offline=False, threads=1, cuda=True)` accepts a model ID (e.g. `"en-fa"`), a local `.tzf`/`.tzf.gz` path, or a local VAD path. `threads` is 1–64. `cuda=False` and `TINYASR_CUDA=0` force CPU. Streams accept up to 1 second per `push` and up to 5 minutes total; `close()` cancels without flushing.

### CLI

```bash
tinyasr-gpu models
tinyasr-gpu doctor                                    # backend, toolkit, driver/GPU status
tinyasr-gpu transcribe lecture.mp3 --model en-fa --language en --json
tinyasr-gpu stream --model en-fa --language en < audio.pcm
```

Common options: `--model`, `--language`, `--vad`, `--offline`, `--threads`, `--beam` (0 = default 4), `--cpu`; `stream` also supports `--low-cpu`.

## Rust

```rust
use tinyasr::{DEFAULT_BEAM, Event, Files, Models, Options, Session, Transcription};

let asr = std::fs::read("model.tzf")?;
let vad = std::fs::read("silero_vad.onnx")?;
let mut models = Models::load(Files { asr: &asr, vad: &vad })?;
// Or stream the .tzf from disk without holding its raw buffer in RAM:
// let mut models = Models::load_file("model.tzf", "silero_vad.onnx")?;

models.set_threads(2);
models.set_para_file(Some(std::path::Path::new("tinypar.tpar")))?;

// Recorded file: chunked full-context transcription.
let mut t = Transcription::new(&models, "en", DEFAULT_BEAM)?;
t.set_context(&[("Some rare name", 1.0)], 0.0);          // optional context biasing
t.push(&pcm);                                            // 16 kHz mono f32
t.finish();
for words in &mut t {
    for w in words {
        println!("{} [{:.2}-{:.2}]", w.text, w.start, w.end);
    }
}

// Live audio.
let mut s = Session::new(&models, "en", Options::default())?;
for event in s.push(&chunk) {
    match event {
        Event::Commit(words) | Event::Replace(words) => { /* final words */ }
        Event::Partial { open, tail } => { /* draft words */ }
        Event::Eou { at, p } => { /* end-of-turn diagnostics */ }
    }
}
```

`Models::load_with_cuda`, `load_file_with_cuda`, and `Models::set_cuda` control CUDA initialization. `cuda_active()` reports whether the GPU encoder is attached.

## C

Link `libtinyasr.a`/`.so`, include `include/tinyasr.h` (and `include/tinylid.h` for language ID), and use the C API:

```c
char err[512];
tinyasr_models *m = tinyasr_load_file("model.tzf", "silero_vad.onnx", err, sizeof err);
if (!m) { fprintf(stderr, "%s\n", err); return 1; }
tinyasr_set_threads(m, 2);

tinyasr_file *f = tinyasr_file_new(m, "en", 0, err, sizeof err);
tinyasr_file_push(f, pcm, n);
tinyasr_file_finish(f);
for (const char *piece; (piece = tinyasr_file_next(f)) != NULL; ) puts(piece);
tinyasr_file_free(f);
tinyasr_free(m);
```

For live audio use `tinyasr_session_new` / `tinyasr_session_push` / `tinyasr_session_finish`. Events and file pieces are UTF-8 JSON owned by the object.

## Language identification

```rust
let vad = std::fs::read("silero_vad.onnx")?;
let mut lid = tinyasr::lid::Model::from_bytes(&std::fs::read("tinylid.bin")?)?;
lid.set_vad(&vad)?;
let lang = lid.detect(&pcm, &models.langs());             // Option<(String, f32)>
```

C equivalents: `tinylid_load`, `tinylid_set_vad`, `tinylid_detect`, `tinylid_speech`, `tinylid_predict`.

## Verify the build

```bash
cargo test --release --features c-api

TINYASR_TEST_MODEL=$HOME/tinyasr-models/en-fa.tzf \
  cargo test --release --features cuda gpu_matches_cpu -- --nocapture

python -m unittest discover -s tests -v
```

GPU tests print a skip and pass if the model file is missing. See [Development](development.md) for the full test matrix.
