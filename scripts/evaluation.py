"""Score a finished training run with scripts/common_evaluator.py.

Renders are read from ``<run>/render`` (or another folder and glob), and the
targets either from ``<run>/target``, written by the device runners, or from
the dataset's held-out split (every eighth image by sorted file name). The
scores go to ``<run>/common_eval.json``. LPIPS needs torch, torchvision, and
torchmetrics, which are not project dependencies, so the evaluator runs
through ``uv run --with``.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
EVALUATOR = REPOSITORY / "scripts" / "common_evaluator.py"


def evaluator_command(run_dir: Path, name: str, lpips: bool = True,
                      render_dir: Path | None = None, render_glob: str | None = None,
                      dataset: tuple[str, str, str] | None = None) -> list[str]:
    command = ["uv", "run"]
    if lpips:
        command += ["--with", "torch", "--with", "torchvision",
                    "--with", "torchmetrics"]
    command += ["python", str(EVALUATOR), "--name", name,
                "--render-dir", str(render_dir or run_dir / "render"),
                "--output", str(run_dir / "common_eval.json")]
    if render_glob:
        command += ["--render-glob", render_glob]
    if dataset is None:
        command += ["--target-dir", str(run_dir / "target")]
    else:
        root, scene, image_dir = dataset
        command += ["--dataset-root", root, "--scene", scene, "--image-dir", image_dir]
    bench = run_dir / "bench.json"
    if bench.is_file():
        command += ["--bench-json", str(bench)]
    if not lpips:
        command.append("--no-lpips")
    return command


def evaluate_run(run_dir: Path, name: str, lpips: bool = True,
                 render_dir: Path | None = None, render_glob: str | None = None,
                 dataset: tuple[str, str, str] | None = None) -> dict:
    """Score ``run_dir`` and return the summary metrics.

    ``dataset`` is (dataset root, scene, image folder); without it the targets
    are read from ``<run>/target``.
    """
    renders = render_dir or run_dir / "render"
    if not renders.is_dir():
        raise SystemExit(f"{run_dir} has no renders at {renders}")
    if dataset is None and not (run_dir / "target").is_dir():
        raise SystemExit(f"{run_dir} has no target/ to evaluate against")
    subprocess.run(evaluator_command(run_dir, name, lpips, render_dir, render_glob,
                                     dataset),
                   cwd=REPOSITORY, check=True)
    result = json.loads((run_dir / "common_eval.json").read_text(encoding="utf-8"))
    return {key: result[key] for key in (
        "view_count", "mean_view_psnr", "ssim", "lpips_alex")}


def check_instant_report(bench: dict, *, split: str = "test", updates: int | None = None,
                         seed: int | None = None) -> None:
    """Verify the dispatched trainer and reject invalid capacity-limited samples."""
    if not bench or bench.get("trainer") != "instantgs":
        raise SystemExit("Missing InstantGS result or incorrect trainer")
    if bench.get("evaluation_split", split) != split:
        raise SystemExit("InstantGS evaluation split disagrees with launch arguments")
    if updates is not None and bench.get("updates") != updates:
        raise SystemExit("InstantGS update count disagrees with launch arguments")
    if seed is not None and bench.get("seed") != seed:
        raise SystemExit("InstantGS seed disagrees with launch arguments")
    if any(bench.get(key) for key in (
            "gaussian_overflow", "pair_overflow", "large_overflow",
            "probe_overflow", "split_clamped", "fast_training_raster")):
        raise SystemExit("Invalid InstantGS sample. Check capacities and the raster cutoff.")


def check_instant_images(output: Path, summary: dict, *, legacy: bool = False) -> None:
    """Check both directories before scoring, including reused host output paths."""
    count = summary.get("evaluation_views")
    if count is None and legacy:
        return
    if not isinstance(count, int) or count <= 0:
        raise SystemExit("Invalid InstantGS evaluation view count")
    pattern = "{:05d}.png" if legacy else "view_{:03d}.png"
    for folder in ("render", "target"):
        names = {path.name for path in (output / folder).glob("*.png") if path.is_file()}
        if len(names) != count or any(pattern.format(i) not in names for i in range(count)):
            raise SystemExit(f"Unexpected number or names of InstantGS {folder} images")


def check_instant_score(bench: dict, scores: dict) -> None:
    # The device and the common evaluator score the same 8-bit RGB pixels.
    # Allow for JSON rounding and the evaluator's single-precision MSE.
    if not math.isclose(scores["mean_view_psnr"], bench["PSNR"], abs_tol=0.001):
        raise SystemExit("InstantGS image PSNR disagrees with the training report")
