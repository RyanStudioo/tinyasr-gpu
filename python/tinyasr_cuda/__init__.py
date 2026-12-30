"""Local speech recognition with TinyASR, including an optional CUDA backend.

    from tinyasr_cuda import Model

    model = Model("en-fa", threads=2)
    result = model.transcribe("audio.wav", language="en")
    print(result.text)

CUDA is used automatically when the extension was built with CUDA support and a compatible GPU
is available (Ampere or newer, ~1 GiB free VRAM); otherwise the CPU path runs instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import _audio, _models

try:
    from . import _native
except ImportError as exc:  # pragma: no cover - happens only for unbuilt source checkouts
    raise ImportError(
        "tinyasr_cuda native extension is not built; install a wheel or run `maturin develop`"
    ) from exc

__all__ = [
    "Commit",
    "Model",
    "Partial",
    "Piece",
    "Result",
    "SAMPLE_RATE",
    "Stream",
    "StreamLimitError",
    "Word",
    "engine_version",
]

SAMPLE_RATE = 16_000
StreamLimitError = _native.StreamLimitError
engine_version = _native.engine_version


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float
    join: bool


@dataclass(frozen=True, slots=True)
class Piece:
    language: str
    words: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Result:
    pieces: tuple[Piece, ...]

    @property
    def words(self) -> tuple[Word, ...]:
        return tuple(word for piece in self.pieces for word in piece.words)

    @property
    def text(self) -> str:
        return "".join(
            (" " if i and not word.join else "") + word.text
            for i, word in enumerate(self.words)
        )


@dataclass(frozen=True, slots=True)
class Partial:
    """Replaces the uncommitted draft with these words."""

    open: tuple[Word, ...]
    tail: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Commit:
    """Appends final words."""

    words: tuple[Word, ...]


def _words(raw: Sequence[tuple]) -> tuple[Word, ...]:
    return tuple(Word(*word) for word in raw)


class Stream:
    """A live recognition session. Use it from one caller at a time."""

    def __init__(self, native: _native.NativeStream) -> None:
        self._native = native
        self._closed = False

    @staticmethod
    def _events(updates) -> tuple[Partial | Commit, ...]:
        events: list[Partial | Commit] = []
        for kind, words, tail in updates:
            if kind == "commit":
                events.append(Commit(_words(words)))
            elif kind == "partial":
                events.append(Partial(_words(words), _words(tail)))
        return tuple(events)

    def push(self, pcm: bytes | bytearray | memoryview) -> tuple[Partial | Commit, ...]:
        """Accept up to one second of raw 16 kHz mono signed 16-bit little-endian PCM."""
        if self._closed:
            raise RuntimeError("stream is closed")
        if not isinstance(pcm, (bytes, bytearray, memoryview)):
            raise TypeError("PCM must be bytes")
        return self._events(self._native.push(bytes(pcm)))

    def finish(self) -> tuple[Partial | Commit, ...]:
        """Flush final events and close the stream."""
        if self._closed:
            return ()
        self._closed = True
        return self._events(self._native.finish())

    def close(self) -> None:
        """Cancel the recording without flushing."""
        if not self._closed:
            self._closed = True
            self._native.close()

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class Model:
    """Load a recognizer and VAD once for reuse across files and live streams."""

    def __init__(
        self,
        model: str | Path,
        *,
        vad: str | Path | None = None,
        offline: bool = False,
        threads: int = 1,
        cuda: bool = True,
    ) -> None:
        if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= 64:
            raise ValueError("threads must be an integer from 1 to 64")
        if not isinstance(cuda, bool):
            raise TypeError("cuda must be a bool")
        asr_data, vad_data = _models.load(model, vad, offline)
        self._native = _native.NativeModel(asr_data, vad_data, threads, cuda)

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(self._native.languages())

    @property
    def cuda_active(self) -> bool:
        return bool(self._native.cuda_active)

    def _language(self, language: str | None) -> str:
        if language is None:
            langs = self.languages
            if len(langs) == 1:
                return langs[0]
            raise ValueError(
                "this model has several languages ("
                + ", ".join(langs)
                + "); pass language= (or use tinylid to detect one)"
            )
        if not isinstance(language, str):
            raise TypeError("language must be one language code string")
        return language

    def transcribe(
        self,
        path: str | Path,
        *,
        language: str | None = None,
        beam: int = 0,
    ) -> Result:
        """Decode a local audio file; timestamps are in seconds from its start."""
        if not isinstance(beam, int) or isinstance(beam, bool) or beam < 0:
            raise ValueError("beam must be a non-negative integer")
        lang = self._language(language)
        pieces = self._native.transcribe(
            _audio.chunks(Path(path)), lang, beam or None
        )
        return Result(tuple(Piece(code, _words(words)) for code, words in pieces))

    def stream(
        self,
        *,
        language: str | None = None,
        beam: int = 0,
        low_cpu: bool = False,
    ) -> Stream:
        """Start a live preview session accepting up to five minutes of audio."""
        if not isinstance(beam, int) or isinstance(beam, bool) or beam < 0:
            raise ValueError("beam must be a non-negative integer")
        lang = self._language(language)
        return Stream(self._native.stream(lang, beam or None, bool(low_cpu)))
