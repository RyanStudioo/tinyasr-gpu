"""ctypes binding for the tinyasr C API.

Drop-in replacement for the PyO3 `tinyasr._native` extension module used by the
`tinyasr` Python wrapper.  The native shared library (`libtinyasr.so`) is built
from this repository with `cargo build --release --features "c-api cuda"`.
"""

from __future__ import annotations

import array
import ctypes
import json
import os
from pathlib import Path

__all__ = ["NativeModel", "NativeStream", "StreamLimitError", "_STREAM_MAX_BYTES"]

_STREAM_MAX_BYTES = 9_600_000  # 5 minutes of 16 kHz mono s16le

_LIB_CANDIDATES = [
    os.environ.get("TINYASR_NATIVE_LIB"),
    str(Path(__file__).resolve().parent / "libtinyasr.so"),
    str(Path(__file__).resolve().parents[2] / "tinyasr/target/release/libtinyasr.so"),
]
_lib_path = next((p for p in _LIB_CANDIDATES if p and Path(p).is_file()), None)
if _lib_path is None:
    raise ImportError("libtinyasr.so not found; build tinyasr with --features 'c-api cuda'")
_lib = ctypes.CDLL(_lib_path)

_c_void_p = ctypes.c_void_p
_c_size_t = ctypes.c_size_t
_c_char_p = ctypes.c_char_p
_c_uint32 = ctypes.c_uint32
_c_int = ctypes.c_int

_lib.tinyasr_version.restype = _c_uint32
_lib.tinyasr_version.argtypes = []

_lib.tinyasr_load.restype = _c_void_p
_lib.tinyasr_load.argtypes = [_c_void_p, _c_size_t, _c_void_p, _c_size_t, _c_char_p, _c_size_t]

_lib.tinyasr_free.restype = None
_lib.tinyasr_free.argtypes = [_c_void_p]

_lib.tinyasr_set_threads.restype = None
_lib.tinyasr_set_threads.argtypes = [_c_void_p, _c_uint32]

_lib.tinyasr_lang_count.restype = _c_uint32
_lib.tinyasr_lang_count.argtypes = [_c_void_p]

_lib.tinyasr_lang.restype = _c_char_p
_lib.tinyasr_lang.argtypes = [_c_void_p, _c_uint32]

_lib.tinyasr_file_new.restype = _c_void_p
_lib.tinyasr_file_new.argtypes = [_c_void_p, _c_char_p, _c_uint32, _c_char_p, _c_size_t]

_lib.tinyasr_file_push.restype = None
_lib.tinyasr_file_push.argtypes = [_c_void_p, _c_void_p, _c_size_t]

_lib.tinyasr_file_finish.restype = None
_lib.tinyasr_file_finish.argtypes = [_c_void_p]

_lib.tinyasr_file_next.restype = _c_char_p
_lib.tinyasr_file_next.argtypes = [_c_void_p]

_lib.tinyasr_file_lang.restype = _c_char_p
_lib.tinyasr_file_lang.argtypes = [_c_void_p]

_lib.tinyasr_file_free.restype = None
_lib.tinyasr_file_free.argtypes = [_c_void_p]

_lib.tinyasr_session_new.restype = _c_void_p
_lib.tinyasr_session_new.argtypes = [
    _c_void_p,
    _c_char_p,
    _c_void_p,
    _c_uint32,
    _c_int,
    _c_char_p,
    _c_size_t,
]

_lib.tinyasr_session_push.restype = _c_char_p
_lib.tinyasr_session_push.argtypes = [_c_void_p, _c_void_p, _c_size_t]

_lib.tinyasr_session_finish.restype = _c_char_p
_lib.tinyasr_session_finish.argtypes = [_c_void_p]

_lib.tinyasr_session_lang.restype = _c_char_p
_lib.tinyasr_session_lang.argtypes = [_c_void_p]

_lib.tinyasr_session_free.restype = None
_lib.tinyasr_session_free.argtypes = [_c_void_p]


class StreamLimitError(ValueError):
    """The live stream exceeded the 5-minute preview limit."""


def _err(buf: ctypes.Array) -> str:
    return bytes(buf.value).decode("utf-8", "replace")


def _one_language(languages) -> str:
    langs = list(languages or ())
    if len(langs) != 1:
        raise ValueError("tinyasr recognizes in exactly one language; pass one language code")
    return str(langs[0])


def _words(raw: list) -> tuple:
    return tuple(
        (w["text"], w["start"], w["end"], bool(w.get("join", False)))
        for w in raw
    )


class NativeModel:
    def __init__(self, asr: bytes, vad: bytes, threads: int) -> None:
        if not isinstance(asr, (bytes, bytearray, memoryview)) or not isinstance(
            vad, (bytes, bytearray, memoryview)
        ):
            raise TypeError("model data must be bytes")
        asr_b = bytes(asr)
        vad_b = bytes(vad)
        # Keep the Python objects alive across the call (the C API copies/parses synchronously).
        asr_buf = ctypes.c_char_p(asr_b)
        vad_buf = ctypes.c_char_p(vad_b)
        eb = ctypes.create_string_buffer(512)
        ptr = _lib.tinyasr_load(asr_buf, len(asr_b), vad_buf, len(vad_b), eb, len(eb))
        if not ptr:
            raise ValueError(_err(eb) or "tinyasr_load failed")
        self._ptr = ptr
        self._asr = asr_b
        self._vad = vad_b
        _lib.tinyasr_set_threads(self._ptr, int(threads))

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _lib.tinyasr_free(ptr)
            self._ptr = None

    def languages(self) -> list[str]:
        n = _lib.tinyasr_lang_count(self._ptr)
        out = []
        for i in range(n):
            p = _lib.tinyasr_lang(self._ptr, i)
            out.append(p.decode("utf-8") if p else "")
        return out

    def stream(self, languages) -> "NativeStream":
        code = _one_language(languages)
        eb = ctypes.create_string_buffer(512)
        ptr = _lib.tinyasr_session_new(
            self._ptr, code.encode("utf-8"), None, 0, 0, eb, len(eb)
        )
        if not ptr:
            raise ValueError(_err(eb) or "session failed")
        return NativeStream(ptr, self, code)

    def transcribe(self, chunks, languages) -> list[tuple[str, tuple]]:
        code = _one_language(languages)
        eb = ctypes.create_string_buffer(512)
        f = _lib.tinyasr_file_new(self._ptr, code.encode("utf-8"), 0, eb, len(eb))
        if not f:
            raise ValueError(_err(eb) or "file transcription failed")
        pieces: list[tuple[str, tuple]] = []
        code_b = code.encode("utf-8")

        def drain() -> None:
            while True:
                p = _lib.tinyasr_file_next(f)
                if not p:
                    break
                raw = json.loads(p.decode("utf-8"))
                lang = _lib.tinyasr_file_lang(f)
                lang_code = lang.decode("utf-8") if lang else code
                pieces.append((lang_code, _words(raw)))

        try:
            # Batch PCM chunks up to ~0.25 s to keep Python/FFI overhead low; the C API
            # accepts arbitrary chunk sizes and the result is identical.
            pending = bytearray()
            batch_bytes = int(os.environ.get("TINYASR_BATCH_BYTES", str(32000)))  # default 0.5 s of f32 PCM
            for chunk in chunks:
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise TypeError("PCM chunks must be bytes")
                pending.extend(chunk)
                while len(pending) >= batch_bytes:
                    block = bytes(pending[:batch_bytes])
                    del pending[:batch_bytes]
                    n = len(block) // 4
                    buf = (ctypes.c_float * n).from_buffer_copy(block)
                    _lib.tinyasr_file_push(f, buf, n)
                    drain()
            if pending:
                block = bytes(pending)
                if len(block) % 4:
                    raise ValueError("PCM must contain complete 32-bit samples")
                n = len(block) // 4
                buf = (ctypes.c_float * n).from_buffer_copy(block)
                _lib.tinyasr_file_push(f, buf, n)
                drain()
            _lib.tinyasr_file_finish(f)
            drain()
        finally:
            _lib.tinyasr_file_free(f)
        # Keep code_b referenced (no-op).
        _ = code_b
        return pieces


class NativeStream:
    def __init__(self, ptr, model: NativeModel, code: str) -> None:
        self._ptr = ptr
        self._model = model
        self._code = code
        self._bytes = 0
        self._closed = False

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _lib.tinyasr_session_free(ptr)
            self._ptr = None

    def _events(self, raw) -> list:
        if not raw:
            return []
        evs = json.loads(raw.decode("utf-8"))
        out = []
        for ev in evs:
            kind = ev.get("type")
            if kind == "commit":
                out.append(("commit", _words(ev.get("words", [])), (), None))
            elif kind == "replace":
                out.append(("commit", _words(ev.get("words", [])), (), None))
            elif kind == "partial":
                out.append(
                    (
                        "partial",
                        _words(ev.get("open", [])),
                        _words(ev.get("tail", [])),
                        None,
                    )
                )
            # eou events are diagnostics not part of the streaming event union in this wrapper.
        return out

    def push(self, pcm: bytes) -> list:
        if self._closed or not self._ptr:
            raise ValueError("stream is closed")
        if not isinstance(pcm, (bytes, bytearray, memoryview)):
            raise TypeError("PCM must be bytes")
        pcm = bytes(pcm)
        if len(pcm) % 2:
            raise ValueError("PCM must contain complete 16-bit samples")
        if len(pcm) > 16000 * 2:
            raise ValueError("stream chunk exceeds 1 second of audio")
        self._bytes += len(pcm)
        if self._bytes > _STREAM_MAX_BYTES:
            raise StreamLimitError("stream exceeds the 5-minute preview limit")
        samples = array.array("h")
        samples.frombytes(pcm)
        if os.sys.byteorder != "little":
            samples.byteswap()
        f = (ctypes.c_float * len(samples))(
            *(s / 32768.0 for s in samples)
        )
        raw = _lib.tinyasr_session_push(self._ptr, f, len(samples))
        return self._events(raw)

    def finish(self) -> list:
        if self._closed or not self._ptr:
            return []
        raw = _lib.tinyasr_session_finish(self._ptr)
        return self._events(raw)
