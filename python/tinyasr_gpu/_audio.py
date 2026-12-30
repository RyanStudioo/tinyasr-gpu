"""Decode audio files to 16 kHz mono float32 PCM chunks.

Fast path: stream from the local ffmpeg binary (same swresample output as PyAV,
but no per-packet Python loop). Falls back to PyAV if ffmpeg is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

_FFMPEG = shutil.which("ffmpeg")


def _chunks_ffmpeg(path: Path) -> Iterator[bytes]:
    proc = subprocess.Popen(
        [
            _FFMPEG,
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    block = 64000  # 1 s of f32 PCM, multiple of 4
    try:
        while True:
            data = proc.stdout.read(block)
            if not data:
                break
            if len(data) % 4:
                data += proc.stdout.read(4 - len(data) % 4)
            yield data
    finally:
        if proc.stdout:
            proc.stdout.close()
        err = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise ValueError(
                f"could not decode {path}: {err.decode('utf-8', 'replace').strip()}"
            )


def _chunks_av(path: Path) -> Iterator[bytes]:
    try:
        import av
    except ImportError as exc:  # pragma: no cover - dependency/ffmpeg missing
        raise ValueError(
            "decoding audio requires either an ffmpeg executable or the PyAV package"
        ) from exc
    from fractions import Fraction

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16_000)

    def pcm(frames):
        for frame in frames:
            yield bytes(memoryview(frame.planes[0])[: frame.samples * 4])

    try:
        with path.open("rb") as f, av.open(f, options={"protocol_whitelist": "pipe"}) as container:
            if not container.streams.audio:
                raise ValueError(f"no audio stream in {path}")
            origin = None
            sample_time_base = None
            samples = 0
            frame_size = 0
            for packet in container.demux(container.streams.audio[0]):
                if packet.is_corrupt:
                    raise ValueError(f"corrupt audio packet in {path}")
                for frame in packet.decode():
                    if frame.is_corrupt:
                        raise ValueError(f"corrupt audio frame in {path}")
                    frame_size = max(frame_size, frame.samples)
                    pts, time_base, rate = frame.pts, frame.time_base, frame.sample_rate
                    if pts is not None and time_base is not None:
                        num, den = time_base.numerator * rate, time_base.denominator
                        whole, remainder = divmod(num, den)
                        tick = Fraction(num, den) if remainder else whole
                        offset = pts * tick - samples
                        if origin is None:
                            origin = offset
                        tolerance = max(1, tick, min(frame_size - 1, rate // 50))
                        if abs(offset - origin) > tolerance:
                            raise ValueError(f"discontinuous audio timestamps in {path}")
                    if sample_time_base is None or sample_time_base.denominator != rate:
                        sample_time_base = Fraction(1, rate)
                    frame.time_base = sample_time_base
                    frame.pts = samples
                    samples += frame.samples
                    yield from pcm(resampler.resample(frame))
            yield from pcm(resampler.resample(None))
    except av.FFmpegError as exc:
        raise ValueError(f"could not decode {path}: {exc}") from exc


def chunks(path: Path) -> Iterator[bytes]:
    """Yield 16 kHz mono float32 PCM as it is decoded, so long files never sit in memory whole."""
    if not path.is_file():
        raise ValueError(f"not a local audio file: {path}")
    if _FFMPEG:
        yield from _chunks_ffmpeg(path)
    else:
        yield from _chunks_av(path)
