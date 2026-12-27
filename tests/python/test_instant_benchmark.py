"""Check the paired InstantGS measurement protocol without a GPU or dataset."""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "tools/instant_cli/benchmark.py"
spec = importlib.util.spec_from_file_location("instant_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class PairedBenchmarkTest(unittest.TestCase):
    def measure(self, change=None):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            argv = [str(SCRIPT), "--portable", "--exe", sys.executable, "--data", tmp,
                    "--out", str(output), "--repeat", "2", "--cycles", "2",
                    "--scenes", "bicycle"]
            runs = []

            def run(cmd, **kwargs):
                self.assertIn("--strict_raster", cmd)
                subgroup = "--subgroup_backward" in cmd
                self.assertNotEqual(subgroup, "--no_cooperative_matrix" in cmd)
                self.assertEqual(cmd[cmd.index("--iterations") + 1], "1000")
                runs.append(subgroup)
                data = dict(trainer="instantgs", updates=999, training_views=3596,
                            subgroup_backward=subgroup, cooperative_matrix=False,
                            vendor_id=123, device_id=45, subgroup_size=32, seed=0,
                            vulkan_api="1.1", spirv_version="1.3", paged_storage=False,
                            streamed_targets=False, fast_training_raster=False,
                            pair_overflow=False, gaussian_overflow=False)
                path = "subgroup" if subgroup else "scalar"
                wall = 2 if subgroup else 3
                log = "".join(
                    f"raster backward: {path}, training raster: strict\n"
                    f"train: {seconds}.0 s, 111 Gaussians\n"
                    "eval: 25 test views, PSNR 25.123 dB, 10 fps\n"
                    for seconds in (9, wall))
                if change:
                    log = change(len(runs), data, log)
                dest = Path(cmd[cmd.index("-m") + 1])
                dest.mkdir()
                (dest / "results.json").write_text(json.dumps(data), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout=log.encode())

            with (
                patch.object(sys, "argv", argv),
                patch.object(benchmark.subprocess, "run", run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                benchmark.main()
            with (output / "summary.csv").open(encoding="utf-8") as f:
                return runs, list(csv.DictReader(f))

    def test_order_and_warmups(self):
        runs, summary = self.measure()
        self.assertEqual(runs, [False, True, True, False])
        self.assertEqual([x["Scene"] for x in summary], ["bicycle", "mean"])
        self.assertEqual(summary[1]["Pairs"], "2")
        self.assertEqual(float(summary[1]["Saved ms"]), 1000.0)

    def test_changed_configuration(self):
        for key, value in (("seed", 1), ("device_id", 8), ("updates", 998),
                           ("training_views", 3595), ("fast_training_raster", True),
                           ("probe_overflow", True), ("split_clamped", True),
                           ("evaluation_views", 24), ("evaluation_split", "train"),
                           ("streamed_targets", True), ("paged_storage", True)):
            def change(index, data, log):
                if index >= 3:
                    data[key] = value
                return log
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.measure(change)

    def test_changed_test_split(self):
        for changed_runs in ((2,), (3, 4)):
            def change(index, data, log):
                return log.replace("25 test", "24 test") if index in changed_runs else log
            with self.subTest(changed_runs=changed_runs), self.assertRaises(RuntimeError):
                self.measure(change)


if __name__ == "__main__":
    unittest.main()
