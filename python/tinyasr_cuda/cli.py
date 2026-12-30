"""Command-line interface for tinyasr-cuda."""

from __future__ import annotations

import argparse
import json
import sys

from . import Commit, Model, Partial, StreamLimitError, Stream, Word
from . import _backend, _models
from ._cuda_info import cuda_info, format_cuda_info


def _word_dict(word: Word) -> dict:
    return {"text": word.text, "start": word.start, "end": word.end, "join": word.join}


def _print_events(events) -> None:
    for event in events:
        if isinstance(event, Commit):
            payload = {"type": "commit", "words": [_word_dict(w) for w in event.words]}
        elif isinstance(event, Partial):
            payload = {
                "type": "partial",
                "open": [_word_dict(w) for w in event.open],
                "tail": [_word_dict(w) for w in event.tail],
            }
        else:
            continue
        print(json.dumps(payload, ensure_ascii=False), flush=True)


def _cmd_models(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps(list(_models.MODEL_IDS)))
    else:
        for model_id in _models.MODEL_IDS:
            asset = _models._ASSETS[model_id]
            print(f"{model_id}\t{asset['size'] / (1024 * 1024):.1f} MiB")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    info = cuda_info()
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        print(format_cuda_info(info))
    return 0


def _cmd_transcribe(args: argparse.Namespace) -> int:
    model = Model(
        args.model,
        vad=args.vad,
        offline=args.offline,
        threads=args.threads,
        cuda=not args.cpu,
    )
    result = model.transcribe(args.audio, language=args.language, beam=args.beam)
    if args.json:
        payload = {
            "text": result.text,
            "pieces": [
                {
                    "language": piece.language,
                    "words": [_word_dict(w) for w in piece.words],
                }
                for piece in result.pieces
            ],
        }
        print(json.dumps(payload, ensure_ascii=False))
    elif result.text:
        print(result.text)
    return 0


def _cmd_stream(args: argparse.Namespace) -> int:
    model = Model(
        args.model,
        vad=args.vad,
        offline=args.offline,
        threads=args.threads,
        cuda=not args.cpu,
    )
    stream = model.stream(language=args.language, beam=args.beam, low_cpu=args.low_cpu)
    remaining = _backend.native._STREAM_MAX_BYTES
    truncated = False
    try:
        stdin = sys.stdin.buffer
        while True:
            chunk = stdin.read(min(32_000, remaining))
            if not chunk:
                break
            if len(chunk) % 2:
                raise ValueError("PCM must contain complete 16-bit samples")
            try:
                events = stream.push(chunk)
            except StreamLimitError:
                truncated = True
                break
            _print_events(events)
            remaining -= len(chunk)
            if remaining <= 0:
                truncated = True
                break
        _print_events(stream.finish())
    finally:
        stream.close()
    if truncated:
        print("tinyasr: stream input exceeds the 5-minute limit; flushed accepted audio", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinyasr-cuda", description="Local speech recognition with TinyASR"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    models = sub.add_parser("models", help="list available model IDs")
    models.add_argument("--json", action="store_true")
    models.set_defaults(func=_cmd_models)

    doctor = sub.add_parser(
        "doctor",
        help="report the selected backend, CUDA build, and GPU/driver status",
    )
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(func=_cmd_doctor)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True, help="model ID (e.g. en-fa) or local .tzf/.tzf.gz path")
        p.add_argument("--language", help="one language code of the model (e.g. en)")
        p.add_argument("--vad", help="local silero_vad.onnx(.gz) path")
        p.add_argument("--offline", action="store_true", help="do not download models")
        p.add_argument("--threads", type=int, default=1, help="CPU worker threads (1-64)")
        p.add_argument("--beam", type=int, default=0, help="full-context beam width (0 = library default 4)")
        p.add_argument("--cpu", action="store_true", help="force the CPU path")

    transcribe = sub.add_parser("transcribe", help="transcribe an audio file")
    transcribe.add_argument("audio", help="local audio file path")
    common(transcribe)
    transcribe.add_argument("--json", action="store_true", help="JSON output with timestamps")
    transcribe.set_defaults(func=_cmd_transcribe)

    stream = sub.add_parser("stream", help="live recognition of raw 16-bit PCM on stdin")
    common(stream)
    stream.add_argument("--low-cpu", action="store_true", help="save CPU in live sessions")
    stream.set_defaults(func=_cmd_stream)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"tinyasr: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
