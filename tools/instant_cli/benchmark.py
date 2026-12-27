"""Compare two InstantGS Vulkan paths on seven Mip-NeRF 360 scenes.

With one Release binary, compare its Vulkan 1.1 and 1.4 targets. Supply a
baseline binary and its matching shaders to compare two revisions instead.
Use --portable to compare scalar and subgroup backward on the same API.
Each scene gets equal weight. All runs, including warm-ups, go to paired.csv.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess


SCENES = ("bicycle", "garden", "stump", "bonsai", "counter", "kitchen", "room")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="Release cross_3dgs_instant")
    parser.add_argument("--data", type=Path, required=True, help="Root of the seven scenes")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--before", type=Path, help="Optional older executable")
    parser.add_argument("--before-shaders", type=Path, help="Shader directory for --before")
    parser.add_argument("--shaders", type=Path, help="Shader directory for --exe")
    parser.add_argument("--portable", action="store_true",
                        help="Compare scalar vs subgroup backward on one device and API")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--repeat", type=int, default=4, help="Runs per process, including warm-up")
    parser.add_argument("--cycles", type=int, default=2, help="Even number of rounds")
    parser.add_argument("--images", action="store_true", help="Save the last test set per process")
    args = parser.parse_args()
    if args.repeat < 2 or args.cycles < 2 or args.cycles % 2:
        parser.error("Use at least two repeats and a positive even number of cycles")
    if args.portable and args.before:
        parser.error("--portable uses one binary for both paths")
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Provide each scene at most once")
    if args.before_shaders and not args.before:
        parser.error("--before-shaders applies to a separate --before executable")
    for f in (args.exe, args.before):
        if f and not f.is_file():
            parser.error(f"Missing executable {f}")
    return args


def observe(args, scene, cycle, version):
    before = version == "before"
    separate = before and args.before is not None
    binary = args.before if separate else args.exe
    shaders = args.before_shaders if separate else args.shaders
    api, spirv = ("1.1", "1.3") if before else ("1.4", "1.6")
    images = "images_4" if scene in SCENES[:3] else "images_2"
    dest = args.out / f"{cycle}_{version}_{scene}"
    command = [
        str(binary.resolve()), "-s", str((args.data / scene).resolve()),
        "-i", images, "--eval", "--strict_raster", "--verbose",
        "--iterations", "1000", "--compact_box_mult", "0.25",
        "--lambda_dssim", "0.65",
        "--repeat", str(args.repeat), "-m", str(dest.resolve()),
    ]
    if args.portable:
        # Keep peak capacity, training schedule, dataset and cutoff fixed.
        # Let each device select its safe default submission interval.
        api = os.environ.get("CROSS3DGS_VK_API") or "auto"
        command.extend(["--capacity", "2600000", "--pair_capacity", "8000000",
                        "--no_cooperative_matrix" if before else "--subgroup_backward"])
    else:
        command.extend(["--submit_interval", "8"])
    if not args.images:
        command.append("--no_images")
    if shaders:
        command.extend(["--shader_dir", str(shaders.resolve())])
    env = dict(os.environ, CROSS3DGS_VK_API=api, CROSS3DGS_VK_DEBUG="0")
    proc = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = proc.stdout.decode("utf-8", errors="replace")
    logfile = dest.with_suffix(".log")
    logfile.write_text(log, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"Training failed with exit code {proc.returncode}. See {logfile}")
    result = json.loads((dest / "results.json").read_text(encoding="utf-8"))
    caps = None
    if args.portable:
        path = "scalar" if before else "subgroup"
        held_out = re.findall(r"eval: (\d+) test views,", log)
        if len(held_out) != args.repeat or len(set(held_out)) != 1 or int(held_out[0]) == 0:
            raise RuntimeError(f"Missing or inconsistent test views in {logfile}")
        # Older CLIs only reported the evaluated split in their console log.
        views = int(held_out[0])
        if (result.get("evaluation_split", "test") != "test"
                or result.get("evaluation_views", views) != views):
            raise RuntimeError(f"Evaluation split disagrees with {logfile}")
        target = (result["vendor_id"], result["device_id"], result["vulkan_api"],
                  result["spirv_version"], result["subgroup_size"], result["seed"])
        caps = (target, result["streamed_targets"], result["paged_storage"], views)
        if (result["trainer"] != "instantgs" or result["updates"] != 999
                or result["training_views"] != 3596 or result["cooperative_matrix"]
                or result["subgroup_backward"] != (not before)
                or result["fast_training_raster"]
                or log.count(f"raster backward: {path}, training raster: strict") != args.repeat):
            raise RuntimeError(f"Unexpected training configuration in {logfile}")
    else:
        if not separate or "vulkan_api" in result:
            if (result["vulkan_api"], result["spirv_version"]) != (api, spirv):
                raise RuntimeError(f"Unexpected target in {logfile}")
            if not before and not result["shader_bounds_checks"]:
                print(f"{scene} retained device bounds checks. Check the shader path and device features.")
        if (not result["cooperative_matrix"] or result["fast_training_raster"]
                or result["submit_interval"] != 8
                or log.count("cooperative matrix, training raster: strict") != args.repeat):
            raise RuntimeError(f"Unexpected raster path or submission interval in {logfile}")
    if (result["pair_overflow"] or result["gaussian_overflow"]
            or any(result.get(flag, False) for flag in
                   ("large_overflow", "probe_overflow", "split_clamped"))
            or re.search(r"\b(OVERFLOW|CLAMPED|nan|inf)\b", log, re.I)):
        raise RuntimeError(f"Invalid sample in {logfile}")
    times = [float(x) for x in re.findall(r"train: ([.0-9]+) s,", log)]
    psnr = [float(x) for x in re.findall(r"PSNR ([.0-9]+) dB", log)]
    if (len(times) != args.repeat or len(psnr) != args.repeat
            or not all(math.isfinite(x) for x in times + psnr)):
        raise RuntimeError(f"Incomplete measurements in {logfile}")
    return list(zip(times, psnr)), caps


def summarize(samples, path, scenes=SCENES):
    print("Warm training times in ms, with equally weighted scenes")
    with path.open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["Scene", "Pairs", "Before ms", "After ms", "Saved ms",
                       "Median saving ms", "Faster pairs", "PSNR before", "PSNR after"])
        for scene in tuple(scenes) + ("mean",):
            pairs = [row for row in samples if row[0] == scene or scene == "mean"]
            a, b, saved, x, y = (statistics.mean(col) for col in list(zip(*pairs))[5:])
            wins = sum(row[7] > 0 for row in pairs)
            median = statistics.median(row[7] for row in pairs)
            rows.writerow([scene, len(pairs), a, b, saved, median, wins, x, y])
            print(f"{scene:8} {a:8.3f} -> {b:8.3f}   saved {saved:+7.3f}   "
                  f"median {median:+7.3f}   wins {wins}/{len(pairs)}   PSNR {y-x:+.4f} dB")


def main():
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=False)
    samples = []
    device = None
    scene_settings = {}
    with (args.out / "paired.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["Scene", "Cycle", "Order", "Run", "Warm", "Before ms", "After ms",
                       "Saved ms", "PSNR before", "PSNR after"])
        for cycle in range(1, args.cycles + 1):
            for j, scene in enumerate(args.scenes):
                order = ("before", "after") if (cycle + j) % 2 else ("after", "before")
                print(cycle, scene, *order, flush=True)
                d = {}
                settings = {}
                for key in order:
                    d[key], settings[key] = observe(args, scene, cycle, key)
                if settings["before"] != settings["after"]:
                    raise RuntimeError(f"Device, training settings or test split changed for {scene}")
                if args.portable:
                    # Streaming may depend on the scene, but GPU, API and seed
                    # must match across the whole comparison.
                    current = settings["before"][0]
                    if device is not None and current != device:
                        raise RuntimeError(f"Device or target changed during cycle {cycle}")
                    device = current
                    baseline = scene_settings.setdefault(scene, settings["before"])
                    if baseline != settings["before"]:
                        raise RuntimeError(
                            f"Training settings or test split changed across cycles for {scene}")
                for run, ((a, x), (b, y)) in enumerate(zip(d["before"], d["after"]), 1):
                    pair = [scene, cycle, order[0], run, int(run > 1), a * 1000, b * 1000,
                            (a - b) * 1000, x, y]
                    rows.writerow(pair)
                    if run > 1:
                        samples.append(pair)
                f.flush()
    summarize(samples, args.out / "summary.csv", args.scenes)


if __name__ == "__main__":
    main()
