"""Runtime CUDA / driver diagnostics for the ``tinyasr-cuda`` package."""

from __future__ import annotations

import ctypes
import os
import sys
from importlib import metadata
from typing import Any

from . import _backend

MIN_SM = 80

# CUDA driver API constants.
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def _parse_version(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    parts = text.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return None
    return major, minor


def _driver_candidates() -> tuple[str, ...]:
    if sys.platform.startswith("win"):
        return ("nvcuda.dll",)
    if sys.platform == "darwin":
        return ()
    return ("libcuda.so.1", "libcuda.so")


def _probe_driver() -> dict[str, Any]:
    """Query the host NVIDIA driver through libcuda (without creating a context)."""
    candidates = _driver_candidates()
    if not candidates:
        return {
            "loaded": False,
            "library": None,
            "cuda_version": None,
            "devices": [],
            "error": "CUDA is not supported on this platform",
        }

    lib = None
    loaded_name = None
    errors: list[str] = []
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            loaded_name = name
            break
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    if lib is None:
        return {
            "loaded": False,
            "library": None,
            "cuda_version": None,
            "devices": [],
            "error": "no NVIDIA driver library found (" + "; ".join(errors) + ")",
        }

    try:
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        rc = int(lib.cuInit(0))
        if rc != 0:
            return {
                "loaded": True,
                "library": loaded_name,
                "cuda_version": None,
                "devices": [],
                "error": f"cuInit failed (CUresult={rc}); no usable NVIDIA GPU/driver",
            }

        lib.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cuDriverGetVersion.restype = ctypes.c_int
        version = ctypes.c_int(0)
        rc = int(lib.cuDriverGetVersion(ctypes.byref(version)))
        cuda_version = None
        if rc == 0 and version.value > 0:
            raw = int(version.value)
            cuda_version = f"{raw // 1000}.{(raw % 1000) // 10}"

        lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cuDeviceGetCount.restype = ctypes.c_int
        count = ctypes.c_int(0)
        rc = int(lib.cuDeviceGetCount(ctypes.byref(count)))
        if rc != 0:
            return {
                "loaded": True,
                "library": loaded_name,
                "cuda_version": cuda_version,
                "devices": [],
                "error": f"cuDeviceGetCount failed (CUresult={rc})",
            }

        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        lib.cuDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cuDeviceGetName.restype = ctypes.c_int
        lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.cuDeviceGetAttribute.restype = ctypes.c_int

        devices: list[dict[str, Any]] = []
        for index in range(int(count.value)):
            device = ctypes.c_int(0)
            if int(lib.cuDeviceGet(ctypes.byref(device), index)) != 0:
                continue
            name_buf = ctypes.create_string_buffer(256)
            name = f"device {index}"
            if int(lib.cuDeviceGetName(ctypes.cast(name_buf, ctypes.c_void_p), len(name_buf), device.value)) == 0:
                decoded = name_buf.value.decode("utf-8", "replace").strip()
                if decoded:
                    name = decoded
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            ok_major = (
                int(
                    lib.cuDeviceGetAttribute(
                        ctypes.byref(major),
                        _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        device.value,
                    )
                )
                == 0
            )
            ok_minor = (
                int(
                    lib.cuDeviceGetAttribute(
                        ctypes.byref(minor),
                        _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        device.value,
                    )
                )
                == 0
            )
            entry: dict[str, Any] = {"index": index, "name": name}
            if ok_major and ok_minor:
                entry.update(
                    {
                        "major": int(major.value),
                        "minor": int(minor.value),
                        "sm": int(major.value) * 10 + int(minor.value),
                    }
                )
            else:
                entry.update({"major": None, "minor": None, "sm": None})
            devices.append(entry)
        return {
            "loaded": True,
            "library": loaded_name,
            "cuda_version": cuda_version,
            "devices": devices,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - diagnostics must never crash the package
        return {
            "loaded": True,
            "library": loaded_name,
            "cuda_version": None,
            "devices": [],
            "error": f"driver probe failed: {exc}",
        }


def cuda_info() -> dict[str, Any]:
    """Report the selected backend, how it was built, and host GPU/driver status."""
    native = _backend.native
    try:
        package_version = metadata.version("tinyasr-cuda")
    except metadata.PackageNotFoundError:
        package_version = "unknown"

    cuda_built = bool(getattr(native, "cuda_built", False))
    toolkit = getattr(native, "cuda_toolkit", None)
    archs = [str(a) for a in (getattr(native, "cuda_archs", ()) or ())]
    variant = str(getattr(native, "variant", _backend.selected_variant))
    driver = _probe_driver()
    devices = driver["devices"]
    env_disabled = os.environ.get("TINYASR_CUDA") == "0"

    supported = [d for d in devices if isinstance(d.get("sm"), int) and d["sm"] >= MIN_SM]
    if not cuda_built:
        status = "cpu-only"
        reason = (
            "CPU-only backend installed; install `tinyasr-cuda[cu12]` or "
            "`tinyasr-cuda[cu13]` for CUDA support"
        )
    elif env_disabled:
        status = "disabled"
        reason = "CUDA disabled by TINYASR_CUDA=0; CPU fallback active"
    elif not driver["loaded"] or driver.get("error"):
        status = "no-driver"
        reason = (
            f"CUDA unavailable: {driver.get('error') or 'NVIDIA driver not found'}; "
            "CPU fallback active"
        )
    elif not devices:
        status = "no-gpu"
        reason = "CUDA unavailable: no NVIDIA GPU detected; CPU fallback active"
    elif not supported:
        caps = ", ".join(
            f"sm_{d['sm']}" for d in devices if isinstance(d.get("sm"), int)
        ) or "unknown"
        status = "unsupported-gpu"
        reason = (
            f"CUDA unavailable: detected GPU(s) {caps}; "
            f"kernels require sm_{MIN_SM} (Ampere) or newer; CPU fallback active"
        )
    else:
        best = max(supported, key=lambda d: int(d.get("sm") or 0))
        build_ver = _parse_version(toolkit)
        driver_ver = _parse_version(driver.get("cuda_version"))
        if build_ver and driver_ver and driver_ver < build_ver:
            if driver_ver[0] < build_ver[0]:
                status = "driver-too-old"
                reason = (
                    f"CUDA unavailable: driver supports CUDA {driver.get('cuda_version')}, "
                    f"but wheel was built with CUDA {toolkit}; upgrade the NVIDIA driver"
                )
            else:
                status = "driver-older-minor"
                reason = (
                    f"driver supports CUDA {driver.get('cuda_version')}, wheel was built "
                    f"with CUDA {toolkit}; may work via CUDA minor-version compatibility, "
                    "otherwise CPU fallback is used"
                )
        else:
            status = "cuda-available"
            reason = f"CUDA available on {best.get('name')} (sm_{best.get('sm')})"

    return {
        "package_version": package_version,
        "variant": variant,
        "backend_module": _backend.selected_module,
        "selected_by": _backend.selection,
        "installed": list(_backend.available_backends()),
        "cuda_built": cuda_built,
        "toolkit": str(toolkit) if toolkit is not None else None,
        "archs": archs,
        "driver": driver,
        "devices": devices,
        "env_disabled": env_disabled,
        "available": status == "cuda-available",
        "status": status,
        "reason": reason,
    }


def format_cuda_info(info: dict[str, Any]) -> str:
    """Format :func:`cuda_info` output for humans (used by `tinyasr-cuda doctor`)."""
    lines = [f"tinyasr-cuda {info.get('package_version', 'unknown')}"]
    lines.append(
        f"  backend:      {info.get('variant')} "
        f"(module {info.get('backend_module')}; selected by {info.get('selected_by')})"
    )
    installed = ", ".join(info.get("installed") or ()) or "none"
    lines.append(f"  installed:    {installed}")
    if info.get("cuda_built"):
        archs = ",".join(info.get("archs") or ()) or "unknown"
        lines.append(
            f"  wheel:        CUDA built, toolkit {info.get('toolkit') or 'unknown'}, "
            f"archs {archs}"
        )
    else:
        lines.append("  wheel:        CPU-only")

    driver = info.get("driver") or {}
    if driver.get("loaded"):
        if driver.get("cuda_version"):
            lines.append(f"  driver:       CUDA {driver['cuda_version']} capable")
        else:
            lines.append(f"  driver:       loaded ({driver.get('library')})")
        if driver.get("error"):
            lines.append(f"  driver error: {driver['error']}")
    else:
        lines.append(
            f"  driver:       not found ({driver.get('error') or 'no NVIDIA driver'})"
        )

    for index, device in enumerate(info.get("devices") or ()):
        if isinstance(device.get("sm"), int):
            lines.append(f"  device {index}:     {device.get('name')} (sm_{device['sm']})")
        else:
            lines.append(f"  device {index}:     {device.get('name')}")

    lines.append(f"  result:       {info.get('reason')}")
    return "\n".join(lines)
