"""Exercise iOS result collection on the host without Xcode or a device."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_ios as runner  # noqa: E402


class IOSResultTest(unittest.TestCase):
    def run_benchmark(self, *, instant, code, missing=False, caps_only=False,
                      evaluate=False, split="test", fault=None, unified=False):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            legacy = instant and not unified
            preset = "instantgs" if unified else "standard_quality"
            config = ROOT / "configs" / f"{preset}.json"
            if legacy:
                # Exercise earlier launches without shipping a second iOS preset.
                config = out / "legacy.json"
                config.write_text(json.dumps({
                    "name": "legacy",
                    "ios_launch": {
                        "bundle_id": "org.unclearness.cross3dgs",
                        "arguments": [
                            "--ios-instantgs", "-s", "@BUNDLE@/data/360_v2/bicycle",
                            "-m", "@DOCUMENTS@/instantgs/bicycle", "--eval",
                            "--iterations", "1000", "--capacity", "2600000",
                        ],
                    },
                }), encoding="utf-8")
            args = ["benchmark_ios.py", "--device", "test", "--config", str(config),
                    "--output", tmp, "--iterations", "41", "--gaussian-capacity", "260000"]
            if caps_only:
                args.append("--caps-only")
            if evaluate:
                args.extend(["--evaluate", "--no-lpips"])
                if split == "train":
                    args.append("--extra-arg=--render_train")
            result = "results.json" if legacy else "bench.json"
            stale = '{"trainer": "instantgs", "PSNR": 99.1234, "evaluation_psnr": 99.1234}'
            (out / result).write_text(stale, encoding="utf-8")
            (out / "previous.csv").write_text("old", encoding="utf-8")
            state = {"utc": "2099-01-01T00:00:00Z", "exit_code": code,
                     "state": "caps_only" if caps_only else "finished"}
            copied = []

            def copy(device, bundle, source, destination, check):
                copied.append(source)
                if destination.name == result:
                    if missing:
                        return False
                    payload = {"trainer": "instantgs", "PSNR": 25.2,
                               "evaluation_psnr": 25.2}
                    if unified:
                        payload.update(updates=41, seed=0)
                    if evaluate and fault != "legacy":
                        payload.update(evaluation_views=2, evaluation_split=(
                            "train" if fault == "split" else split))
                    destination.write_text(json.dumps(payload), encoding="utf-8")
                if evaluate and destination.name in ("render", "target"):
                    if legacy:
                        self.assertIn(f"/{split}/", source)
                    else:
                        self.assertTrue(source.endswith("/" + destination.name))
                    if fault == "copy" and destination.name == "target":
                        return False
                    destination.mkdir()
                    names = ["00000.png", "00001.png"] if legacy else ["view_000.png", "view_001.png"]
                    for name in names:
                        (destination / name).write_bytes(b"test")
                    if fault == "extra" and destination.name == "render":
                        (destination / "00002.png").write_bytes(b"stale")
                    if fault == "index" and destination.name == "target":
                        (destination / names[1]).rename(destination / "00003.png")
                return True

            log = io.StringIO()
            with (
                patch.object(sys, "argv", args),
                patch.object(runner, "devicectl", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="launch ok", stderr="")) as device,
                patch.object(runner, "read_run_status", return_value=state),
                patch.object(runner, "copy_from", side_effect=copy),
                patch.object(runner, "git_revision", return_value="test"),
                patch.object(runner, "evaluate_run", return_value={
                    "mean_view_psnr": 23.0 if fault == "psnr" else 25.20004,
                }) as score,
                patch.object(runner.time, "sleep"),
                contextlib.redirect_stdout(log),
            ):
                invalid_images = fault in ("copy", "extra", "index", "split", "psnr")
                if code or (missing and instant) or invalid_images:
                    with self.assertRaises(SystemExit):
                        runner.main()
                else:
                    runner.main()
            launch = device.call_args_list[0].args
            self.assertEqual(launch[:3], ("device", "process", "launch"))
            self.assertEqual(launch[7], "--")
            self.assertEqual(list(launch[8:]), json.loads(
                (out / "manifest.json").read_text(encoding="utf-8"))["arguments"])
            if evaluate and fault in (None, "legacy", "psnr"):
                score.assert_called_once()
                self.assertEqual(score.call_args.kwargs["render_glob"], "*.png" if legacy else None)
                self.assertFalse(score.call_args.kwargs["lpips"])
            else:
                score.assert_not_called()
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["app_exit_code"], code)
            self.assertNotIn("99.1234", log.getvalue())
            self.assertNotIn("previous.csv", manifest["artifact_sha256"])
            self.assertIn("Documents/console.log", copied)
            if caps_only or code:
                self.assertFalse(any(path.endswith("/" + result) for path in copied))
            if caps_only or code or missing:
                self.assertIsNone(manifest["bench_summary"])
                self.assertNotIn(result, manifest["artifact_sha256"])
                self.assertEqual((out / result).read_text(encoding="utf-8"), stale)
            else:
                self.assertIn(result, manifest["artifact_sha256"])
                key = "PSNR" if instant else "evaluation_psnr"
                self.assertEqual(manifest["bench_summary"][key], 25.2)
                argv = manifest["arguments"]
                steps = "--iterations" if legacy else "--train-iterations"
                capacity = "--capacity" if legacy else "--gaussian-capacity"
                self.assertEqual(argv[argv.index(steps) + 1], "41")
                self.assertEqual(argv[argv.index(capacity) + 1], "260000")

    def test_result_provenance(self):
        for instant in (False, True):
            for code, missing, caps in ((0, False, False), (1, False, False),
                                        (0, True, False), (0, False, True)):
                with self.subTest(instant=instant, code=code, missing=missing, caps=caps):
                    self.run_benchmark(instant=instant, code=code, missing=missing,
                                       caps_only=caps)

    def test_unified_entry_point(self):
        for fault in (None, "copy", "extra", "index", "split", "psnr"):
            with self.subTest(fault=fault):
                self.run_benchmark(instant=True, unified=True, code=0,
                                   evaluate=True, fault=fault)
        self.run_benchmark(instant=True, unified=True, code=1)

    def test_image_provenance(self):
        for split in ("train", "test"):
            with self.subTest(split=split):
                self.run_benchmark(instant=True, code=0, evaluate=True, split=split)
        for fault in ("legacy", "copy", "extra", "index", "split", "psnr"):
            with self.subTest(fault=fault):
                self.run_benchmark(instant=True, code=0, evaluate=True, fault=fault)


if __name__ == "__main__":
    unittest.main()
