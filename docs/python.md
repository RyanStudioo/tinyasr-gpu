# Python package: `tinyasr-gpu`

The repository builds three Python distributions sharing version `0.1.0`:

- **`tinyasr-gpu`** — base package (import name `tinyasr_gpu`) with CPU extension `_native`.
- **`tinyasr-gpu-cu12`** / **`tinyasr-gpu-cu13`** — Linux x86_64 CUDA backend wheels providing `_native_cuda12` / `_native_cuda13`. Each embeds static `libcudart` and a portable fatbin (`sm_80`–`sm_120` plus PTX), so users only need the NVIDIA driver, not the CUDA toolkit.

At runtime the package selects the newest installed CUDA backend automatically (`cu13`, then `cu12`), falling back to `_native`. Override with `TINYASR_CUDA_VARIANT=cpu|cu12|cu13`.

## Installation

```bash
pip install tinyasr-gpu
pip install "tinyasr-gpu[cu12]"   # adds CUDA 12 backend; CUDA 12-era driver
pip install "tinyasr-gpu[cu13]"   # adds CUDA 13 backend; newer driver (r580+)

# Source checkout (PEP 517 backend auto-detects GPU + nvcc)
pip install .
TINYASR_BUILD_CUDA=0 pip install .       # force CPU-only
TINYASR_BUILD_CUDA=1 pip install .       # force CUDA

# Development
uvx maturin develop --release
uvx maturin develop --release --features cuda
```

The `_tinyasr_build.py` backend enables CUDA when a supported GPU (`sm_80+`) and compatible `nvcc` are available, and links `libcudart_static` for Python builds. It prints the decision, e.g. `[tinyasr] CUDA build: enabled (GPU: sm_120; nvcc 13.0 at ...; archs: sm_120)`.

Portable multi-architecture wheel:

```bash
TINYASR_BUILD_CUDA=1 \
TINYASR_CUDA_ARCHS=sm_80,sm_86,sm_87,sm_89,sm_90,sm_100,sm_120 \
TINYASR_CUDA_STATIC=1 \
uv build --wheel
```

`variants/cu12/` and `variants/cu13/` contain the variant packaging projects. The release workflow builds base/variant wheels and sdist on `v*` tags and publishes via PyPI trusted publishing.

## Usage

```python
from tinyasr_gpu import Model

model = Model("en-fa", threads=2)          # downloads/verifies model + VAD; or pass local paths
print(model.languages, model.cuda_active)

result = model.transcribe("lecture.mp3", language="en")
print(result.text)
for word in result.words:
    print(word.start, word.end, word.text)

with model.stream(language="en") as stream:
    for event in stream.push(pcm_s16le):   # raw 16 kHz mono s16le, <= 1 s per push
        print(event)                        # Partial / Commit
    for event in stream.finish():
        print(event)
```

- `Model(model, *, vad=None, offline=False, threads=1, cuda=True)`: `model` is a model ID, `.tzf`/`.tzf.gz` path, or local path; `threads` is 1–64; `offline=True` disables downloads.
- Streams accept up to 1 second of PCM per `push` and up to 5 minutes total (`StreamLimitError` beyond that). `finish()` flushes final events; `close()` cancels.
- Audio files are decoded to 16 kHz mono float32 via local `ffmpeg` when available, otherwise PyAV (`av`). Long files are streamed in chunks.
- Model files are resolved through `python/tinyasr_gpu/models.json`, verified by size + SHA-256, decompressed, and cached (default platform user cache directory). Wheels do **not** include model files; only the requested model + VAD are downloaded on demand.

## CLI

```bash
tinyasr-gpu models
tinyasr-gpu doctor [--json]
tinyasr-gpu transcribe lecture.mp3 --model en-fa --language en --json
tinyasr-gpu stream --model en-fa --language en < audio.pcm
```

`doctor` reports the selected module, build toolkit/architectures, driver version, GPU compute capabilities, and whether CUDA is usable or CPU fallback will be used. `tinyasr_gpu.cuda_info()` returns the same data as a dictionary.

## Diagnostics and tests

```bash
python -m unittest discover -s tests -v
TINYASR_TEST_MODEL=/path/model.tzf TINYASR_TEST_VAD=/path/silero_vad.onnx \
TINYASR_TEST_AUDIO=/path/audio.wav TINYASR_TEST_LANGUAGE=en \
  python -m unittest discover -s tests -v
```

Relevant environment variables: `TINYASR_CACHE_DIR`, `TINYASR_MODELS_BASE_URL`, `TINYASR_CUDA=0`, `TINYASR_CUDA_VARIANT`. See [Configuration](configuration.md).

## Legacy ctypes binding

`python_binding/` and `scripts/install_python_backend.sh` remain for the separate `tinyasr` PyPI wrapper. The script builds the library (auto-detecting CUDA), copies `libtinyasr.so` into that package, and replaces its `_native.abi3.so` with `_native.py` + `_audio.py`. Set `TINYASR_NATIVE_LIB` to point at `libtinyasr.so` explicitly.
