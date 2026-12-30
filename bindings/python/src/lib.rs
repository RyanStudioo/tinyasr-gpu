//! Python extension module (`tinyasr_cuda._native`) for the tinyasr Rust library.
//!
//! Built with maturin. `--features cuda` enables the CUDA full-context encoder; without it the
//! extension is CPU-only. The GIL is released around model loading and inference.
#![forbid(unsafe_code)]

mod stream;

use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use stream::{NativeStream, StreamLimitError};
use tinyasr::{DEFAULT_BEAM, Files, Models, Transcription, Word};

type Words = Vec<(String, f32, f32, bool)>;
type Piece = (String, Words);

fn into_words(words: Vec<Word>) -> Words {
    words
        .into_iter()
        .map(|w| (w.text, w.start, w.end, w.join))
        .collect()
}

/// Serialize GPU encodes across Python threads sharing one model.
///
/// The CUDA backend keeps one encoder and default stream per `Models` instance and assumes calls
/// are serialized by the caller. CPU encodes can run concurrently.
pub(crate) fn lock_if_gpu<'a>(
    models: &Models,
    lock: &'a Mutex<()>,
) -> Option<MutexGuard<'a, ()>> {
    if models.cuda_active() {
        Some(lock.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        None
    }
}

/// Like [`lock_if_gpu`], but for calls made while holding the GIL: wait for the lock with the GIL
/// released so another Python thread holding the lock can finish its work and reacquire the GIL.
pub(crate) fn lock_if_gpu_py<'a>(
    py: Python<'_>,
    models: &Models,
    lock: &'a Mutex<()>,
) -> PyResult<Option<MutexGuard<'a, ()>>> {
    if !models.cuda_active() {
        return Ok(None);
    }
    loop {
        match lock.try_lock() {
            Ok(guard) => return Ok(Some(guard)),
            Err(TryLockError::Poisoned(e)) => return Ok(Some(e.into_inner())),
            Err(TryLockError::WouldBlock) => {
                py.check_signals()?;
                py.detach(|| std::thread::sleep(Duration::from_millis(1)));
            }
        }
    }
}

fn drain(
    py: Python<'_>,
    t: &mut Transcription<'_>,
    lang: &str,
    pieces: &mut Vec<Piece>,
) -> PyResult<()> {
    loop {
        py.check_signals()?;
        let words = py.detach(|| t.next());
        let Some(words) = words else {
            return Ok(());
        };
        pieces.push((lang.to_owned(), into_words(words)));
    }
}

#[pyclass(frozen)]
struct NativeModel {
    models: Arc<Models>,
    gpu_lock: Arc<Mutex<()>>,
}

#[pymethods]
impl NativeModel {
    #[new]
    #[pyo3(signature = (asr, vad, threads=1, cuda=None))]
    fn new(
        py: Python<'_>,
        asr: &[u8],
        vad: &[u8],
        threads: usize,
        cuda: Option<bool>,
    ) -> PyResult<Self> {
        if threads == 0 || threads > 64 {
            return Err(PyValueError::new_err(
                "threads must be an integer from 1 to 64",
            ));
        }
        let use_cuda = cuda.unwrap_or(true);
        let models = py
            .detach(|| {
                let mut m = Models::load_with_cuda(Files { asr, vad }, use_cuda)?;
                m.set_threads(threads);
                Ok::<_, &'static str>(m)
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            models: Arc::new(models),
            gpu_lock: Arc::new(Mutex::new(())),
        })
    }

    /// The language codes this recognizer model provides (e.g. `["en", "fa"]`).
    fn languages(&self) -> Vec<String> {
        self.models
            .langs()
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    /// Whether the CUDA full-context encoder is initialized for this model.
    #[getter]
    fn cuda_active(&self) -> bool {
        self.models.cuda_active()
    }

    /// Transcribe chunks of 16 kHz mono float32 PCM bytes (native-endian samples, e.g. from
    /// `_audio.chunks`). `language` must be one of `languages()`.
    #[pyo3(signature = (chunks, language, beam=None))]
    fn transcribe(
        &self,
        py: Python<'_>,
        chunks: &Bound<'_, PyAny>,
        language: &str,
        beam: Option<usize>,
    ) -> PyResult<Vec<Piece>> {
        let beam = beam.filter(|&b| b > 0).unwrap_or(DEFAULT_BEAM);
        let _gpu = lock_if_gpu_py(py, &self.models, &self.gpu_lock)?;
        let mut transcription =
            Transcription::new(&self.models, language, beam).map_err(PyValueError::new_err)?;
        let lang = transcription.lang().to_owned();
        let mut pieces: Vec<Piece> = Vec::new();

        for chunk in chunks.try_iter()? {
            let chunk = chunk?;
            let pcm: &[u8] = chunk.extract()?;
            if !pcm.len().is_multiple_of(4) {
                return Err(PyValueError::new_err(
                    "PCM must contain complete 32-bit samples",
                ));
            }
            let audio: Vec<f32> = pcm
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            py.detach(|| transcription.push(&audio));
            drain(py, &mut transcription, &lang, &mut pieces)?;
        }
        py.detach(|| transcription.finish());
        drain(py, &mut transcription, &lang, &mut pieces)?;
        Ok(pieces)
    }

    /// Start a live recognition session. `language` must be one of `languages()`.
    #[pyo3(signature = (language, beam=None, low_cpu=false))]
    fn stream(
        &self,
        py: Python<'_>,
        language: &str,
        beam: Option<usize>,
        low_cpu: bool,
    ) -> PyResult<NativeStream> {
        NativeStream::start(
            py,
            Arc::clone(&self.models),
            Arc::clone(&self.gpu_lock),
            language.to_owned(),
            beam,
            low_cpu,
        )
    }
}

/// Version of the underlying tinyasr library / model format.
#[pyfunction]
fn engine_version() -> u32 {
    tinyasr::version()
}

#[cfg(all(feature = "cu12", feature = "cu13"))]
compile_error!("enable at most one of the `cu12` and `cu13` features");

fn variant_name() -> &'static str {
    if cfg!(feature = "cu13") {
        "cu13"
    } else if cfg!(feature = "cu12") {
        "cu12"
    } else if cfg!(feature = "cuda") {
        "local"
    } else {
        "cpu"
    }
}

#[pymodule(gil_used = true)]
#[cfg_attr(feature = "cu12", pyo3(name = "_native_cuda12"))]
#[cfg_attr(feature = "cu13", pyo3(name = "_native_cuda13"))]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeModel>()?;
    m.add_class::<NativeStream>()?;
    m.add_function(wrap_pyfunction!(engine_version, m)?)?;
    m.add("StreamLimitError", m.py().get_type::<StreamLimitError>())?;
    m.add("_STREAM_MAX_BYTES", stream::MAX_STREAM_BYTES)?;
    m.add("cuda_built", tinyasr::cuda_built())?;
    m.add("variant", variant_name())?;
    m.add("cuda_toolkit", tinyasr::cuda_build_toolkit())?;
    m.add("cuda_archs", tinyasr::cuda_build_archs())?;
    Ok(())
}
