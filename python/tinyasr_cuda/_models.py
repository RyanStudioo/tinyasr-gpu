"""Resolve, download, verify and decompress tinyasr model files.

Model IDs (for example ``"en-fa"``) are resolved through ``models.json``, downloaded from the
pinned base URL into a user cache, checked against their SHA-256 and size, and decompressed.
Local ``.tzf`` / ``.tzf.gz`` and ``.onnx`` / ``.onnx.gz`` files can be passed instead.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import urllib.request
from importlib.resources import files
from pathlib import Path

from platformdirs import user_cache_path

_MANIFEST = json.loads(files(__package__).joinpath("models.json").read_text(encoding="utf-8"))
_ASSETS: dict[str, dict] = _MANIFEST["assets"]
_SPECIAL = ("silero_vad", "tinylid", "tinypar")
MODEL_IDS: tuple[str, ...] = tuple(k for k in _ASSETS if k not in _SPECIAL)
ASSET_IDS: tuple[str, ...] = tuple(_ASSETS)


def cache_dir() -> Path:
    override = os.environ.get("TINYASR_CACHE_DIR")
    return (
        Path(override).expanduser()
        if override
        else Path(user_cache_path("tinyasr-cuda"))
    )


def _verify(path: Path, asset: dict) -> bool:
    try:
        if not path.is_file() or path.stat().st_size != asset["size"]:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == asset["sha256"]
    except OSError:
        return False


def _fetch(asset_id: str, offline: bool) -> Path:
    asset = _ASSETS[asset_id]
    cache = cache_dir()
    suffix = ".gz" if asset.get("gzip") else ""
    path = cache / f"{asset['sha256']}{suffix}"
    if _verify(path, asset):
        return path
    if offline:
        raise FileNotFoundError(
            f"{asset_id}: missing or corrupt cached model ({path}); "
            "run without offline mode or pass local files"
        )
    base = os.environ.get("TINYASR_MODELS_BASE_URL") or _MANIFEST["base_url"]
    url = f"{base.rstrip('/')}/{asset['file']}"
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"model URL must use HTTP(S): {url!r}")
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        digest = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > asset["size"]:
                    break
                digest.update(chunk)
                out.write(chunk)
        if total != asset["size"] or digest.hexdigest() != asset["sha256"]:
            raise OSError(f"{asset_id}: size or SHA-256 mismatch downloading {url}")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _read_file(path: Path) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read model file {path}: {exc}") from exc
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except OSError as exc:
            raise ValueError(f"cannot decompress {path}: {exc}") from exc
    return data


def _asset_bytes(asset_id: str, offline: bool) -> bytes:
    path = _fetch(asset_id, offline)
    if _ASSETS[asset_id].get("gzip"):
        try:
            return gzip.decompress(path.read_bytes())
        except OSError as exc:
            raise ValueError(f"{asset_id}: corrupt cached model ({path}): {exc}") from exc
    return path.read_bytes()


def _resolve_model(model: str | Path, offline: bool) -> tuple[bytes, Path | None]:
    path = Path(model).expanduser()
    if path.is_file():
        return _read_file(path), path
    key = str(model)
    if key in _ASSETS and key not in _SPECIAL:
        return _asset_bytes(key, offline), None
    if path.suffix in {".tzf", ".gz"} or path.parent != Path("."):
        raise FileNotFoundError(f"model file not found: {path}")
    raise ValueError(
        f"unknown model {key!r}; pass a local .tzf/.tzf.gz file or one of: "
        + ", ".join(MODEL_IDS)
    )


def _resolve_vad(
    vad: str | Path | None, offline: bool, model_path: Path | None
) -> bytes:
    if vad is None:
        if model_path is not None:
            for name in ("silero_vad.onnx", "silero_vad.onnx.gz"):
                sibling = model_path.parent / name
                if sibling.is_file():
                    return _read_file(sibling)
        return _asset_bytes("silero_vad", offline)
    path = Path(vad).expanduser()
    if path.is_file():
        return _read_file(path)
    if str(vad) == "silero_vad":
        return _asset_bytes("silero_vad", offline)
    raise FileNotFoundError(f"VAD file not found: {path}")


def load(
    model: str | Path, vad: str | Path | None, offline: bool
) -> tuple[bytes, bytes]:
    """Return ``(recognizer_bytes, vad_bytes)``, decompressing gzip files."""
    asr, model_path = _resolve_model(model, offline)
    return asr, _resolve_vad(vad, offline, model_path)


def load_optional(asset_id: str, offline: bool) -> bytes:
    """Load an optional asset such as ``tinylid`` or ``tinypar``."""
    if asset_id not in _SPECIAL or asset_id == "silero_vad":
        raise ValueError(f"not an optional model asset: {asset_id!r}")
    return _asset_bytes(asset_id, offline)
