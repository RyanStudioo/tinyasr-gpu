"""Smoke tests for the tinyasr-cuda Python package.

Run after building/installing the wheel or with `maturin develop`:

    python -m unittest discover -s tests -v

Integration tests need a decompressed model and VAD file:

    TINYASR_TEST_MODEL=/path/model.tzf \
    TINYASR_TEST_VAD=/path/silero_vad.onnx \
    TINYASR_TEST_AUDIO=/path/audio.wav \
    TINYASR_TEST_LANGUAGE=en \
        python -m unittest tests.test_python_api -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import unittest
from pathlib import Path

try:
    import tinyasr_cuda
    from tinyasr_cuda import Commit, Model, Partial, StreamLimitError
    from tinyasr_cuda import _models
except ImportError as exc:  # pragma: no cover
    raise unittest.SkipTest(f"tinyasr_cuda is not built/installed: {exc}") from exc


class ManifestTests(unittest.TestCase):
    def test_manifest_entries(self) -> None:
        self.assertIn("en-fa", _models.MODEL_IDS)
        self.assertIn("silero_vad", _models._ASSETS)
        self.assertGreaterEqual(len(_models.MODEL_IDS), 30)
        for key in _models.ASSET_IDS:
            asset = _models._ASSETS[key]
            self.assertTrue(asset["file"].endswith(".gz"))
            self.assertEqual(len(asset["sha256"]), 64)
            self.assertGreater(asset["size"], 0)

    def test_stream_limit_error_is_exposed(self) -> None:
        self.assertTrue(issubclass(StreamLimitError, ValueError))
        self.assertGreater(tinyasr_cuda.engine_version(), 0)


class DiagnosticsTests(unittest.TestCase):
    def test_cuda_info(self) -> None:
        info = tinyasr_cuda.cuda_info()
        self.assertIn(info["variant"], {"cpu", "local", "cu12", "cu13"})
        self.assertIsInstance(info["cuda_built"], bool)
        self.assertTrue(info["backend_module"].startswith("_native"))
        self.assertIsInstance(info["installed"], list)
        self.assertIsInstance(info["devices"], list)
        self.assertIn("reason", info)

    def test_doctor_json(self) -> None:
        from tinyasr_cuda import cli

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli.main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["backend_module"], tinyasr_cuda._backend.selected_module)


@unittest.skipUnless(
    os.environ.get("TINYASR_TEST_MODEL"), "set TINYASR_TEST_MODEL to run integration tests"
)
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model_path = Path(os.environ["TINYASR_TEST_MODEL"])
        vad = os.environ.get("TINYASR_TEST_VAD")
        cls.model = Model(
            model_path,
            vad=vad,
            offline=True,
            threads=2,
            cuda=os.environ.get("TINYASR_TEST_CUDA", "1") != "0",
        )
        cls.language = os.environ.get("TINYASR_TEST_LANGUAGE") or (
            cls.model.languages[0] if len(cls.model.languages) == 1 else "en"
        )
        cls.audio = os.environ.get("TINYASR_TEST_AUDIO")

    def test_load_metadata(self) -> None:
        self.assertIn(self.language, self.model.languages)
        self.assertIsInstance(self.model.cuda_active, bool)

    @unittest.skipUnless(
        os.environ.get("TINYASR_TEST_AUDIO"), "set TINYASR_TEST_AUDIO to run transcription"
    )
    def test_transcribe(self) -> None:
        result = self.model.transcribe(self.audio, language=self.language)
        self.assertGreater(len(result.words), 0)
        self.assertTrue(result.text)
        starts = [w.start for w in result.words]
        self.assertEqual(starts, sorted(starts))
        for word in result.words:
            self.assertLessEqual(word.start, word.end)

        with self.model.stream(language=self.language) as stream:
            # 0.2 s of silence: valid 16-bit PCM, must not crash or raise.
            for event in stream.push(b"\x00\x00" * 3200):
                self.assertIsInstance(event, (Commit, Partial))
            for event in stream.finish():
                self.assertIsInstance(event, (Commit, Partial))


if __name__ == "__main__":
    unittest.main()
