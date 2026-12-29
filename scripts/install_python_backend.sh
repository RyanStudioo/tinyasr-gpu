#!/usr/bin/env bash
# Build the tinyasr CUDA backend and install the ctypes Python binding into the active venv.
# Usage: tinyasr/scripts/install_python_backend.sh [path-to-venv-python]
set -euo pipefail
CALLER_DIR="$(pwd)"
cd "$(dirname "$0")/.."
PY="${1:-}"
if [ -z "$PY" ]; then
  PY="${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"
  PY="${PY:-python3}"
fi
case "$PY" in
  /*) ;;
  *) if command -v "$PY" >/dev/null 2>&1; then PY="$(command -v "$PY")"; else PY="$CALLER_DIR/$PY"; fi ;;
esac
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export TINYASR_NVCC="${TINYASR_NVCC:-$CUDA_HOME/bin/nvcc}"
cargo build --release --features "c-api cuda"
SP="$("$PY" -c 'import tinyasr, pathlib; print(pathlib.Path(tinyasr.__file__).resolve().parent)')"
cp target/release/libtinyasr.so "$SP/libtinyasr.so"
if [ -f "$SP/_native.abi3.so" ] && [ ! -f "$SP/_native.abi3.so.disabled" ]; then
  mv "$SP/_native.abi3.so" "$SP/_native.abi3.so.disabled"
fi
cp python_binding/_native.py "$SP/_native.py"
cp python_binding/_audio.py "$SP/_audio.py"
echo "installed CUDA backend into $SP"
