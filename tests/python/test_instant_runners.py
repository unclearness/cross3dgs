"""Host-only checks for the shared InstantGS preset and artifact layouts."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_android as android  # noqa: E402
import run_desktop as desktop  # noqa: E402
from evaluation import check_instant_report  # noqa: E402


def report(**changes):
    values = dict(trainer="instantgs", updates=999, seed=0, evaluation_split="test",
                  evaluation_views=1, PSNR=27.123, total_train_seconds=1.25)
    return {**values, **changes}


class RunnerTest(unittest.TestCase):
    def test_invalid_sample(self):
        for key, value in (("trainer", "other"), ("evaluation_split", "train"),
                           ("updates", 998), ("seed", 1), ("pair_overflow", True),
                           ("gaussian_overflow", True), ("split_clamped", True),
                           ("probe_overflow", True), ("fast_training_raster", True)):
            with self.subTest(key=key), self.assertRaises(SystemExit):
                check_instant_report(report(**{key: value}), updates=999, seed=0)

    def test_legacy_android_preset_selects_standard_trainer(self):
        # A preset with only shared options must not pick up the app default.
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "legacy.json"
            config.write_text(json.dumps({"android_launch": {"extras": {"iterations": 10}}}),
                              encoding="utf-8")
            args = ["benchmark_android.py", "--serial", "test", "--preserve-other-apps",
                    "--config", str(config), "--output", tmp]

            def check_launch(serial, *cmd, **kwargs):
                if cmd[:3] == ("shell", "am", "start"):
                    self.assertIn(("--es", "trainer", "cross3dgs"),
                                  list(zip(cmd, cmd[1:], cmd[2:])))
                    raise StopIteration
                return "ok"

            with (
                patch.object(sys, "argv", args),
                patch.object(android, "adb", side_effect=check_launch),
                patch.object(android, "installed_apk_provenance", return_value=[]),
                patch.object(android, "third_party_packages", return_value=[]),
                patch.object(android, "git_revision", return_value="test"),
                patch.object(android, "bench_mtime", return_value="0"),
                patch.object(android.time, "sleep"),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(StopIteration),
            ):
                android.main()

    def test_android_instant(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["benchmark_android.py", "--serial", "test", "--preserve-other-apps",
                    "--config", str(ROOT / "configs/instantgs.json"), "--output", tmp,
                    "--evaluate", "--no-lpips"]
            pulled = []

            def copy(serial, source, destination):
                pulled.append(source)
                destination.parent.mkdir(exist_ok=True, parents=True)
                data = json.dumps(report()) if destination.name == "bench.json" else "file"
                destination.write_text(data, encoding="utf-8")
                return 0.1, len(data)

            with (
                patch.object(sys, "argv", args),
                patch.object(android, "adb", return_value="ok"),
                patch.object(android, "installed_apk_provenance", return_value=[]),
                patch.object(android, "third_party_packages", return_value=[]),
                patch.object(android, "git_revision", return_value="test"),
                patch.object(android, "bench_mtime", side_effect=["0", "123"]),
                patch.object(android, "device_snapshot_with_retry", return_value={}),
                patch.object(android, "run_as", return_value="view_000.png"),
                patch.object(android, "pull_file", side_effect=copy),
                patch.object(android, "evaluate_run", return_value={"mean_view_psnr": 27.123}),
                patch.object(android.time, "sleep"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                android.main()
            self.assertEqual(set(pulled), {
                f"files/out/instantgs/bicycle/{name}" for name in (
                    "splat.ply", "checkpoint.d3gs", "bench.json",
                    "render/view_000.png", "target/view_000.png")})
            data = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(data["extras"]["trainer"], "instantgs")
            self.assertEqual(data["bench_summary"]["updates"], 999)

    def test_separate_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "bicycle" / "images").mkdir(parents=True)
            args = ["run_desktop.py", "--methods", "cross3dgs", "instantgs",
                    "--executable", sys.executable, "--output", tmp]
            commands = []

            def run(command, **kwargs):
                commands.append(command)
                path = Path(command[command.index("--benchmark-json") + 1])
                result = (report(seed=42, optimization_loop_wall_seconds=1.25)
                          if "--trainer" in command else
                          {"total_train_seconds": 20.0, "optimization_loop_wall_seconds": 20.5})
                path.write_text(json.dumps(result), encoding="utf-8")
                for folder in ("render", "target"):
                    (path.parent / folder).mkdir()
                    (path.parent / folder / "view_000.png").write_bytes(b"test")

            with (
                patch.object(sys, "argv", args),
                patch.object(desktop, "SCENES", {"bicycle": (str(base), "images")}),
                patch.object(desktop.platform, "platform", return_value="test"),
                patch.object(desktop.subprocess, "run", run),
                patch.object(desktop, "evaluate_run", return_value=dict(
                    mean_view_psnr=27.123, ssim=0.8, lpips_alex=None)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                desktop.main()
            regular, instant = commands
            self.assertIn("--density-strategy", regular)
            self.assertNotIn("--density-strategy", instant)
            self.assertIn("--strict-raster", instant)
            self.assertEqual(instant[instant.index("--trainer") + 1], "instantgs")
            self.assertEqual(regular[regular.index("--train-iterations") + 1], "30000")
            self.assertEqual(instant[instant.index("--train-iterations") + 1], "999")
            summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["iterations_by_method"], {"cross3dgs": 30000, "instantgs": 999})
            for rows in (summary["runs"], summary["medians"]):
                self.assertEqual([r["train_seconds"] for r in rows], [20.0, 1.25])
                self.assertEqual([r["optimization_loop_wall_seconds"] for r in rows], [20.5, 1.25])


if __name__ == "__main__":
    unittest.main()
