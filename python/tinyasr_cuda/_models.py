"""Resolve, download, verify and decompress tinyasr model files.

Model IDs (for example ``"en-fa"``) are resolved through ``models.json``, downloaded from the
pinned base URL into a user cache, checked against their SHA-256 and size, and decompressed.
Decompressed copies are cached too, so later loads skip verification/decompression.
Local ``.tzf`` / ``.tzf.gz`` and ``.onnx`` / ``.onnx.gz`` files can be passed instead.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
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


def _raw_path(asset: dict) -> Path:
    return cache_dir() / f"{asset['sha256']}.raw"


def _read_raw_cache(path: Path, raw_size: int | None) -> bytes | None:
    try:
        if raw_size is not None:
            if not path.is_file() or path.stat().st_size != raw_size:
                return None
        elif not path.is_file():
            return None
        data = path.read_bytes()
        return data if raw_size is None or len(data) == raw_size else None
    except OSError:
        return None


def _write_raw_cache(path: Path, data: bytes) -> None:
    # Best effort: a read-only cache must not break model loading.
    tmp_name: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
        tmp_name = None
    except OSError:
        pass
    finally:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)


def _read_file(path: Path) -> bytes:
    try:
        with path.open("rb") as f:
            magic = f.read(2)
    except OSError as exc:
        raise ValueError(f"cannot read model file {path}: {exc}") from exc
    if magic != b"\x1f\x8b":
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot read model file {path}: {exc}") from exc
    try:
        st = path.stat()
        key = hashlib.sha256(f"{path.resolve()}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()
        raw_path = cache_dir() / f"local-{key}.raw"
        raw = _read_raw_cache(raw_path, None)
        if raw is not None:
            return raw
        data = gzip.decompress(path.read_bytes())
    except OSError as exc:
        raise ValueError(f"cannot decompress {path}: {exc}") from exc
    _write_raw_cache(raw_path, data)
    return data


def _asset_bytes(asset_id: str, offline: bool) -> bytes:
    asset = _ASSETS[asset_id]
    if asset.get("gzip"):
        if asset.get("raw_size") is not None:
            raw = _read_raw_cache(_raw_path(asset), asset["raw_size"])
            if raw is not None:
                return raw
        path = _fetch(asset_id, offline)
        try:
            data = gzip.decompress(path.read_bytes())
        except OSError as exc:
            raise ValueError(f"{asset_id}: corrupt cached model ({path}): {exc}") from exc
        _write_raw_cache(_raw_path(asset), data)
        return data
    return _fetch(asset_id, offline).read_bytes()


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
