"""PEP 517 build backend wrapper around maturin with automatic CUDA detection.

``pip install .`` / ``uv build`` now inspect the machine first:

* an NVIDIA GPU with compute capability >= 8.0 and a compatible ``nvcc`` toolkit
  -> build the extension with the ``cuda`` feature and target the detected GPU(s);
* no usable CUDA -> build the CPU-only extension (still with full runtime CPU
  SIMD auto-detection);
* ``TINYASR_BUILD_CUDA=1`` -> force a CUDA build even without a visible GPU
  (builds a portable multi-architecture fatbin when no GPU is present);
* ``TINYASR_BUILD_CUDA=0`` (or ``TINYASR_CUDA=0``) -> force a CPU-only build.

Environment overrides:
  TINYASR_NVCC         path to nvcc
  CUDA_HOME / CUDA_PATH  CUDA toolkit root (auto-discovered when unset)
  TINYASR_CUDA_ARCH      single target passed through to nvcc ``-arch=``
  TINYASR_CUDA_ARCHS     explicit fatbin list, e.g. ``sm_80,sm_89,sm_120``
  TINYASR_CUDA_STATIC    ``0`` to disable static cudart (default: static for Python builds)
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

MIN_SM = 80
PORTABLE_ARCHS = (80, 86, 87, 89, 90, 100, 120)


@dataclass
class Nvcc:
    path: Path
    major: int
    minor: int
    supported: tuple[int, ...] | None

    @property
    def version(self) -> tuple[int, int]:
        return (self.major, self.minor)

    def supports(self, arch: int) -> bool:
        return self.supported is None or arch in self.supported


@dataclass
class CudaPlan:
    enabled: bool
    reason: str
    nvcc: Nvcc | None = None
    arch_nums: tuple[int, ...] = ()
    gpu_caps: tuple[int, ...] = ()
    portable: bool = False

    def summary(self) -> str:
        if not self.enabled:
            return f"[tinyasr] CUDA build: disabled ({self.reason})"
        assert self.nvcc is not None
        archs = ",".join(f"sm_{a}" for a in self.arch_nums) if self.arch_nums else "auto"
        gpu = (
            ", ".join(f"sm_{a}" for a in self.gpu_caps)
            if self.gpu_caps
            else ("portable fatbin" if self.portable else "none detected")
        )
        return (
            f"[tinyasr] CUDA build: enabled "
            f"(GPU: {gpu}; nvcc {self.nvcc.major}.{self.nvcc.minor} at {self.nvcc.path}; archs: {archs})"
        )


def _run(cmd: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _resolve_file(path: str | os.PathLike[str]) -> Path | None:
    p = Path(path).expanduser()
    if p.is_file():
        try:
            return p.resolve()
        except OSError:
            return p
    return None


def _parse_nvcc_version(text: str) -> tuple[int, int] | None:
    m = re.search(r"release\s+(\d+)\.(\d+)", text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _nvcc_info(path: Path) -> Nvcc | None:
    res = _run([str(path), "--version"])
    if res is None or res.returncode != 0:
        return None
    ver = _parse_nvcc_version(res.stdout + res.stderr)
    if ver is None:
        return None
    supported: tuple[int, ...] | None = None
    res_arch = _run([str(path), "--list-gpu-arch"])
    if res_arch is not None and res_arch.returncode == 0:
        nums = sorted({int(m.group(1)) for m in re.finditer(r"compute_(\d+)", res_arch.stdout)})
        if nums:
            supported = tuple(nums)
    return Nvcc(path=path, major=ver[0], minor=ver[1], supported=supported)


def _find_nvccs() -> list[Nvcc]:
    if os.environ.get("TINYASR_NVCC"):
        p = _resolve_file(os.environ["TINYASR_NVCC"])
        if p is None:
            return []
        info = _nvcc_info(p)
        return [info] if info else []

    exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    raw: list[Path] = []
    for var in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(var)
        if home:
            raw.extend([Path(home) / "bin" / exe, Path(home) / "bin" / "nvcc"])
    which = shutil.which("nvcc")
    if which:
        raw.append(Path(which))
    if os.name == "nt":
        for base in filter(None, [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")]):
            raw.extend(Path(p) for p in glob.glob(str(Path(base) / "NVIDIA GPU Computing Toolkit" / "CUDA" / "v*" / "bin" / "nvcc.exe")))
    else:
        raw.extend([Path("/usr/local/cuda/bin/nvcc"), Path("/opt/cuda/bin/nvcc")])
        raw.extend(Path(p) for p in glob.glob("/usr/local/cuda-*/bin/nvcc"))

    infos: list[Nvcc] = []
    seen: set[Path] = set()
    for candidate in raw:
        resolved = _resolve_file(candidate)
        if resolved is None or resolved in seen:
            continue
        seen.add(resolved)
        info = _nvcc_info(resolved)
        if info is not None:
            infos.append(info)
    return infos


def _gpu_compute_caps() -> tuple[int, ...]:
    smi = os.environ.get("TINYASR_NVIDIA_SMI")
    if smi:
        smi_path = _resolve_file(smi)
        candidates = [str(smi_path)] if smi_path else []
    else:
        candidates = []
        which = shutil.which("nvidia-smi")
        if which:
            candidates.append(which)
        if os.name == "nt":
            sysroot = os.environ.get("SystemRoot", r"C:\Windows")
            candidates.append(str(Path(sysroot) / "System32" / "nvidia-smi.exe"))
        else:
            candidates.extend(["/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"])
    exe = next((str(_resolve_file(c)) for c in candidates if _resolve_file(c) is not None), None)
    if not exe:
        return ()
    res = _run([exe, "--query-gpu=compute_cap", "--format=csv,noheader"], timeout=5.0)
    if res is None or res.returncode != 0:
        return ()
    caps: set[int] = set()
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\.(\d+)$", line)
        if not m:
            continue
        caps.add(int(m.group(1)) * 10 + int(m.group(2)))
    return tuple(sorted(caps))


def _parse_arch_num(token: str) -> int | None:
    m = re.match(r"^(?:sm|compute)_(\d+)", token.strip())
    return int(m.group(1)) if m else None


def _parse_arch_list(value: str) -> tuple[int, ...]:
    nums: list[int] = []
    for token in re.split(r"[,\s]+", value.strip()):
        if not token:
            continue
        if not (token.startswith("sm_") or token.startswith("compute_")):
            raise RuntimeError(
                f"TINYASR_CUDA_ARCHS entries must be sm_XX or compute_XX, got {token!r}"
            )
        num = _parse_arch_num(token)
        if num is not None:
            nums.append(num)
    return tuple(sorted(set(nums)))


def _select_nvcc(
    nvccs: list[Nvcc], required: tuple[int, ...], *, allow_partial: bool
) -> tuple[Nvcc, tuple[int, ...]] | None:
    best: tuple[Nvcc, tuple[int, ...], int, tuple[int, int]] | None = None
    for nvcc in nvccs:
        supported = tuple(a for a in required if nvcc.supports(a))
        matches = len(supported)
        if matches < len(required) and not allow_partial:
            continue
        if matches == 0 and required:
            continue
        if best is None or matches > best[2] or (matches == best[2] and nvcc.version > best[3]):
            best = (nvcc, supported, matches, nvcc.version)
    if best is None:
        return None
    return best[0], best[1]


def _build_mode() -> str:
    raw = os.environ.get("TINYASR_BUILD_CUDA")
    if raw is None or not raw.strip():
        # Backwards-compatible: TINYASR_CUDA=0 also disables CUDA at build time;
        # TINYASR_CUDA=1 forces it.
        raw = os.environ.get("TINYASR_CUDA", "auto")
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off", "cpu"):
        return "off"
    if val in ("1", "true", "yes", "on", "cuda"):
        return "force"
    if val in ("auto", ""):
        return "auto"
    raise RuntimeError(
        f"invalid TINYASR_BUILD_CUDA/TINYASR_CUDA value {raw!r}; use auto, 0 or 1"
    )


def detect_cuda() -> CudaPlan:
    """Inspect the host and decide whether/how to enable the CUDA extension."""
    try:
        mode = _build_mode()
    except RuntimeError as exc:
        raise RuntimeError(str(exc)) from None
    if mode == "off":
        return CudaPlan(False, "disabled by environment (TINYASR_BUILD_CUDA/TINYASR_CUDA=0)")

    system = platform.system()
    if system not in ("Linux", "Windows"):
        if mode == "force":
            raise RuntimeError(f"CUDA is not available on {system}; use a CPU-only install")
        return CudaPlan(False, f"CUDA is not supported on {system} (CPU-only build)")

    nvccs = _find_nvccs()
    if not nvccs:
        msg = "nvcc not found (install the CUDA toolkit and set CUDA_HOME/TINYASR_NVCC, or use a CPU-only install)"
        if mode == "force":
            raise RuntimeError(f"TINYASR_BUILD_CUDA=1 but {msg}")
        return CudaPlan(False, msg)

    explicit_archs = (os.environ.get("TINYASR_CUDA_ARCHS") or "").strip()
    explicit_arch = (os.environ.get("TINYASR_CUDA_ARCH") or "").strip()
    if explicit_arch == "auto":
        explicit_arch = ""
    if explicit_archs and explicit_arch:
        raise RuntimeError("set either TINYASR_CUDA_ARCH or TINYASR_CUDA_ARCHS, not both")

    gpu_caps = _gpu_compute_caps()

    def fail_or_fallback(reason: str) -> CudaPlan:
        if mode == "force":
            raise RuntimeError(reason)
        return CudaPlan(False, reason, gpu_caps=gpu_caps)

    if explicit_archs:
        nums = _parse_arch_list(explicit_archs)
        chosen = _select_nvcc(nvccs, nums, allow_partial=False)
        if chosen is None:
            installed = "; ".join(
                f"nvcc {n.major}.{n.minor} ({n.path}) supports "
                f"{','.join(f'sm_{a}' for a in (n.supported or ()))}"
                for n in nvccs
            )
            raise RuntimeError(
                f"TINYASR_CUDA_ARCHS={explicit_archs!r} is not supported by installed toolkits: {installed}. "
                "Install a newer CUDA toolkit or set TINYASR_NVCC."
            )
        nvcc, archs = chosen
        return CudaPlan(True, "explicit TINYASR_CUDA_ARCHS", nvcc=nvcc, arch_nums=archs, gpu_caps=gpu_caps)

    if explicit_arch:
        if explicit_arch == "native":
            required = tuple(c for c in gpu_caps if c >= MIN_SM)
            chosen = _select_nvcc(nvccs, required, allow_partial=True)
            if chosen is None:
                # No visible GPU; let nvcc -arch=native make its own choice.
                chosen = _select_nvcc(nvccs, (), allow_partial=True)
            if chosen is None:
                return fail_or_fallback("no usable nvcc found")
            nvcc = chosen[0]
            return CudaPlan(True, "explicit TINYASR_CUDA_ARCH=native", nvcc=nvcc, arch_nums=required, gpu_caps=gpu_caps)
        num = _parse_arch_num(explicit_arch)
        if num is None:
            # Preserve build.rs's ability to pass arbitrary nvcc -arch values; just pick a toolkit.
            chosen = _select_nvcc(nvccs, (), allow_partial=True)
            if chosen is None:
                return fail_or_fallback("no usable nvcc found")
            return CudaPlan(True, f"explicit TINYASR_CUDA_ARCH={explicit_arch}", nvcc=chosen[0], gpu_caps=gpu_caps)
        chosen = _select_nvcc(nvccs, (num,), allow_partial=False)
        if chosen is None:
            return fail_or_fallback(
                f"no installed nvcc supports requested TINYASR_CUDA_ARCH={explicit_arch}; "
                "install a newer CUDA toolkit or set TINYASR_NVCC"
            )
        return CudaPlan(
            True,
            f"explicit TINYASR_CUDA_ARCH={explicit_arch}",
            nvcc=chosen[0],
            arch_nums=(num,),
            gpu_caps=gpu_caps,
        )

    supported_gpus = tuple(c for c in gpu_caps if c >= MIN_SM)
    if gpu_caps and not supported_gpus:
        gpu_desc = ", ".join(f"sm_{c}" for c in gpu_caps)
        return fail_or_fallback(
            f"detected NVIDIA GPU {gpu_desc}, but the CUDA kernels require sm_80 (Ampere) or newer; "
            "use the CPU path"
        )

    if supported_gpus:
        chosen = _select_nvcc(nvccs, supported_gpus, allow_partial=True)
        if chosen is None:
            installed = "; ".join(
                f"nvcc {n.major}.{n.minor} ({n.path})" for n in nvccs
            )
            return fail_or_fallback(
                f"detected NVIDIA GPU(s) {', '.join(f'sm_{c}' for c in supported_gpus)} "
                f"but no installed nvcc can target them ({installed}). "
                "For sm_120 install CUDA 12.8+ (CUDA 13.0 recommended)."
            )
        nvcc, archs = chosen
        if len(archs) < len(supported_gpus):
            missing = ", ".join(f"sm_{c}" for c in supported_gpus if c not in archs)
            print(
                f"[tinyasr] warning: nvcc {nvcc.major}.{nvcc.minor} cannot target {missing}; "
                "install a newer CUDA toolkit to accelerate those GPUs",
                file=sys.stderr,
            )
        return CudaPlan(
            True,
            "auto-detected NVIDIA GPU",
            nvcc=nvcc,
            arch_nums=archs,
            gpu_caps=gpu_caps,
        )

    if mode != "force":
        return CudaPlan(
            False,
            "no NVIDIA GPU detected (use a CPU-only install; set TINYASR_BUILD_CUDA=1 "
            "TINYASR_CUDA_ARCHS=sm_80,sm_89,sm_90,sm_100,sm_120 to build a portable CUDA wheel)",
        )

    # Forced portable CUDA build without a visible GPU (CI/wheel builder).
    newest = max(nvccs, key=lambda n: n.version)
    archs = tuple(a for a in PORTABLE_ARCHS if newest.supports(a))
    if not archs and newest.supported is not None:
        archs = tuple(a for a in newest.supported if a >= MIN_SM)
    if not archs:
        raise RuntimeError(
            f"nvcc {newest.major}.{newest.minor} ({newest.path}) supports no sm_80+ architecture"
        )
    return CudaPlan(
        True,
        "forced portable fatbin",
        nvcc=newest,
        arch_nums=archs,
        gpu_caps=gpu_caps,
        portable=True,
    )


def _configure() -> CudaPlan:
    """Detect CUDA, configure build.rs env and maturin feature flags."""
    plan = detect_cuda()
    print(plan.summary(), file=sys.stderr)
    if not plan.enabled:
        return plan
    assert plan.nvcc is not None
    env = os.environ
    env.setdefault("TINYASR_NVCC", str(plan.nvcc.path))
    # Make build.rs use the same target archs the installer chose. Portable
    # builds are left to build.rs so it can add the forward-compatible PTX.
    if (
        not plan.portable
        and not env.get("TINYASR_CUDA_ARCH")
        and not env.get("TINYASR_CUDA_ARCHS")
        and plan.arch_nums
    ):
        env["TINYASR_CUDA_ARCHS"] = ",".join(f"sm_{a}" for a in plan.arch_nums)
    # Self-contained Python wheels: only the host driver is needed at runtime.
    env.setdefault("TINYASR_CUDA_STATIC", "1")
    return plan


def _has_feature(args_text: str) -> bool:
    return bool(
        re.search(r"(?:^|\s)--all-features(?:\s|$)", args_text)
        or re.search(r"(?:^|\s)--features(?:=|\s+)[^\s]*\bcuda\b", args_text)
    )


def _inject_feature(config_settings: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if config_settings and ("maturin.build-args" in config_settings or "build-args" in config_settings):
        key = "maturin.build-args" if "maturin.build-args" in config_settings else "build-args"
        cfg = dict(config_settings)
        val = cfg[key]
        if isinstance(val, str):
            if not _has_feature(val):
                cfg[key] = f"{val} --features cuda".strip()
        else:
            items = list(val)
            if not _has_feature(" ".join(map(str, items))):
                items.extend(["--features", "cuda"])
            cfg[key] = items
        return cfg
    existing = os.environ.get("MATURIN_PEP517_ARGS", "")
    if not _has_feature(existing):
        os.environ["MATURIN_PEP517_ARGS"] = f"{existing} --features cuda".strip()
    return config_settings


def _maturin_module():
    # Imported lazily so `python _tinyasr_build.py --detect` works without maturin installed.
    import maturin  # type: ignore[import-not-found]

    return maturin


def _prepare(config_settings: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    plan = _configure()
    return _inject_feature(config_settings) if plan.enabled else config_settings


# PEP 517 / PEP 660 hooks. Let maturin do the actual work; we only add the CUDA
# feature/env when the host check selected it.

def get_requires_for_build_wheel(
    config_settings: Mapping[str, Any] | None = None,
) -> list[str]:
    return _maturin_module().get_requires_for_build_wheel(config_settings)


def get_requires_for_build_editable(
    config_settings: Mapping[str, Any] | None = None,
) -> list[str]:
    return _maturin_module().get_requires_for_build_editable(config_settings)


def get_requires_for_build_sdist(
    config_settings: Mapping[str, Any] | None = None,
) -> list[str]:
    return _maturin_module().get_requires_for_build_sdist(config_settings)


def prepare_metadata_for_build_wheel(
    metadata_directory: str, config_settings: Mapping[str, Any] | None = None
) -> str:
    return _maturin_module().prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def prepare_metadata_for_build_editable(
    metadata_directory: str, config_settings: Mapping[str, Any] | None = None
) -> str:
    return _maturin_module().prepare_metadata_for_build_editable(metadata_directory, config_settings)


def build_wheel(
    wheel_directory: str,
    config_settings: Mapping[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    cfg = _prepare(config_settings)
    return _maturin_module().build_wheel(wheel_directory, cfg, metadata_directory)


def build_editable(
    wheel_directory: str,
    config_settings: Mapping[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    cfg = _prepare(config_settings)
    return _maturin_module().build_editable(wheel_directory, cfg, metadata_directory)


def build_sdist(
    sdist_directory: str, config_settings: Mapping[str, Any] | None = None
) -> str:
    return _maturin_module().build_sdist(sdist_directory, config_settings)


def _main(argv: list[str]) -> int:
    if "--detect" in argv or len(argv) == 1:
        try:
            plan = detect_cuda()
        except RuntimeError as exc:
            print(f"[tinyasr] CUDA detection error: {exc}", file=sys.stderr)
            return 2
        print(plan.summary())
        return 0 if plan.enabled else 1
    print("usage: python _tinyasr_build.py --detect", file=sys.stderr)
    return 64


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
