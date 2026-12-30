use std::process;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tinyasr::{Event, Models, Options, Session};

use crate::{into_words, lock_if_gpu, Words};

pyo3::create_exception!(tinyasr_cuda, StreamLimitError, PyValueError);

const MAX_PUSH_SAMPLES: usize = 16_000; // 1 second at 16 kHz
const MAX_SESSION_SAMPLES: usize = 5 * 60 * MAX_PUSH_SAMPLES;
pub(crate) const MAX_STREAM_BYTES: usize = MAX_SESSION_SAMPLES * 2;
const SIGNAL_POLL: Duration = Duration::from_millis(20);

enum Command {
    Push(Vec<f32>),
    Finish,
}

type Request = (Command, mpsc::SyncSender<Vec<Event>>);
type Update = (&'static str, Words, Words);

struct Worker {
    tx: mpsc::SyncSender<Request>,
    thread: thread::JoinHandle<()>,
}

#[pyclass]
pub(crate) struct NativeStream {
    worker: Option<Worker>,
    samples: usize,
    pid: u32,
}

impl Drop for NativeStream {
    fn drop(&mut self) {
        if process::id() != self.pid {
            if let Some(worker) = self.worker.take() {
                // A fork can copy a locked channel without its worker; let the OS reclaim it.
                std::mem::forget(worker);
            }
        }
    }
}

impl NativeStream {
    pub(crate) fn start(
        py: Python<'_>,
        models: Arc<Models>,
        gpu_lock: Arc<Mutex<()>>,
        language: String,
        beam: Option<usize>,
        low_cpu: bool,
    ) -> PyResult<Self> {
        let (tx, rx) = mpsc::sync_channel::<Request>(0);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let thread = thread::Builder::new()
            .name("tinyasr-stream".into())
            .spawn(move || {
                let mut opt = Options::default();
                if let Some(b) = beam {
                    if b > 0 {
                        opt.beam = b;
                    }
                }
                opt.low_cpu = low_cpu;
                let mut session = match Session::new(&models, &language, opt) {
                    Ok(session) => {
                        let _ = init_tx.send(Ok(()));
                        session
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok((command, reply)) = rx.recv() {
                    let events = {
                        let _gpu = lock_if_gpu(&models, &gpu_lock);
                        match command {
                            Command::Push(samples) => session.push(&samples),
                            Command::Finish => {
                                let events = session.finish();
                                let _ = reply.send(events);
                                break;
                            }
                        }
                    };
                    if reply.send(events).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| PyOSError::new_err(format!("could not start TinyASR stream: {e}")))?;

        // Release the GIL while waiting for the session to start (it may briefly wait for a GPU lock).
        let init = py
            .detach(move || init_rx.recv())
            .map_err(|_| PyRuntimeError::new_err("TinyASR stream worker stopped unexpectedly"))?;
        if let Err(e) = init {
            let _ = tx;
            let _ = thread.join();
            return Err(PyValueError::new_err(e));
        }
        Ok(Self {
            worker: Some(Worker { tx, thread }),
            samples: 0,
            pid: process::id(),
        })
    }

    fn check_process(&self) -> PyResult<()> {
        if process::id() != self.pid {
            return Err(PyRuntimeError::new_err(
                "cannot use a stream inherited from another process; create a new model and stream in the child",
            ));
        }
        Ok(())
    }

    fn request(&mut self, py: Python<'_>, command: Command) -> PyResult<Vec<Update>> {
        let worker = self
            .worker
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("stream is closed"))?;
        let failed = || PyRuntimeError::new_err("TinyASR stream worker stopped unexpectedly");
        let result = (|| {
            py.check_signals()?;
            let (reply, mut response) = mpsc::sync_channel(1);
            let tx = &worker.tx;
            py.detach(move || tx.send((command, reply)))
                .map_err(|_| failed())?;
            loop {
                let rx = &mut response;
                let status = py.detach(move || rx.recv_timeout(SIGNAL_POLL));
                py.check_signals()?;
                match status {
                    Ok(events) => return Ok(events),
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(failed());
                    }
                }
            }
        })();
        if result.is_err() {
            // Do not join an interrupted inference; dropping the channels lets it exit afterward.
            self.worker = None;
        }
        let events = result?;
        Ok(events
            .into_iter()
            .filter_map(|event| match event {
                Event::Commit(words) => Some(("commit", into_words(words), Vec::new())),
                Event::Partial { open, tail } => {
                    Some(("partial", into_words(open), into_words(tail)))
                }
                // tinypar is not loaded by this binding, so Replace is unreachable; map it to commit
                // defensively. Eou events are diagnostics, not part of the stream event union.
                Event::Replace(words) => Some(("commit", into_words(words), Vec::new())),
                Event::Eou { .. } => None,
            })
            .collect())
    }

}

#[pymethods]
impl NativeStream {
    /// Push raw 16 kHz mono signed 16-bit little-endian PCM (up to 1 second per call).
    fn push(&mut self, py: Python<'_>, pcm: &[u8]) -> PyResult<Vec<Update>> {
        self.check_process()?;
        if self.worker.is_none() {
            return Err(PyRuntimeError::new_err("stream is closed"));
        }
        if !pcm.len().is_multiple_of(2) {
            return Err(PyValueError::new_err(
                "PCM must contain complete 16-bit samples",
            ));
        }
        let count = pcm.len() / 2;
        if count > MAX_PUSH_SAMPLES {
            return Err(PyValueError::new_err("stream chunk exceeds 1 second of audio"));
        }
        if self.samples + count > MAX_SESSION_SAMPLES {
            return Err(StreamLimitError::new_err(
                "stream exceeds the 5-minute preview limit",
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let audio: Vec<f32> = pcm
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
            .collect();
        let events = self.request(py, Command::Push(audio))?;
        self.samples += count;
        Ok(events)
    }

    /// Flush final events and close the stream.
    fn finish(&mut self, py: Python<'_>) -> PyResult<Vec<Update>> {
        self.check_process()?;
        if self.worker.is_none() {
            return Ok(Vec::new());
        }
        let events = self.request(py, Command::Finish)?;
        self.close(py)?;
        Ok(events)
    }

    /// Cancel the stream without flushing.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.check_process()?;
        if let Some(Worker { tx, thread }) = self.worker.take() {
            drop(tx);
            py.detach(move || thread.join())
                .map_err(|_| PyRuntimeError::new_err("TinyASR stream worker panicked"))?;
        }
        Ok(())
    }
}
