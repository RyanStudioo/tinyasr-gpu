"""Locate and select the native backend for :mod:`tinyasr_cuda`.

The base wheel always ships the CPU extension ``_native``. Optional CUDA backend
wheels (``tinyasr-cuda-cu12`` / ``tinyasr-cuda-cu13``) add ``_native_cuda12`` /
``_native_cuda13`` next to it. Selection order:

1. ``TINYASR_CUDA_VARIANT=cu12|cu13|cpu`` forces a backend.
2. Otherwise the newest installed CUDA backend wins (``cu13``, then ``cu12``),
   falling back to the always-present ``_native`` module.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from types import ModuleType

__all__ = [
    "BACKENDS",
    "available_backends",
    "native",
    "selected_module",
    "selected_variant",
    "selection",
]

# (variant name, extension module basename), in automatic priority order.
BACKENDS: tuple[tuple[str, str], ...] = (
    ("cu13", "_native_cuda13"),
    ("cu12", "_native_cuda12"),
    ("cpu", "_native"),
)
_BY_VARIANT = {variant: module for variant, module in BACKENDS}


def _module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(f"{__package__}.{module_name}") is not None
    except (ImportError, ValueError):
        return False


def available_backends() -> tuple[str, ...]:
    """Variants (``cu13``, ``cu12``, ``cpu``) whose modules are installed."""
    return tuple(variant for variant, module in BACKENDS if _module_exists(module))


def _import_backend(module_name: str) -> ModuleType | None:
    try:
        return importlib.import_module(f".{module_name}", __package__)
    except ModuleNotFoundError as exc:
        expected = f"{__package__}.{module_name}"
        if exc.name in (expected, module_name):
            return None
        raise


def _load() -> tuple[ModuleType, str, str, str]:
    requested = os.environ.get("TINYASR_CUDA_VARIANT", "").strip().lower()
    if requested == "auto":
        requested = ""
    if requested:
        if requested not in _BY_VARIANT:
            choices = ", ".join(sorted(_BY_VARIANT))
            raise ImportError(
                f"invalid TINYASR_CUDA_VARIANT={requested!r}; expected one of: {choices}"
            )
        module_name = _BY_VARIANT[requested]
        module = _import_backend(module_name)
        if module is None:
            hint = (
                ""
                if requested == "cpu"
                else f'; install it with `pip install "tinyasr-cuda[{requested}]"`'
            )
            raise ImportError(
                f"TINYASR_CUDA_VARIANT={requested!r} selected, but backend "
                f"{module_name!r} is not installed{hint}"
            )
        variant = str(getattr(module, "variant", requested))
        return module, variant, module_name, "TINYASR_CUDA_VARIANT"

    for variant, module_name in BACKENDS:
        module = _import_backend(module_name)
        if module is not None:
            actual = str(getattr(module, "variant", variant))
            return module, actual, module_name, "auto"
    raise ImportError(
        "tinyasr_cuda native extension is not built; install a wheel or run `maturin develop`"
    )


native, selected_variant, selected_module, selection = _load()
