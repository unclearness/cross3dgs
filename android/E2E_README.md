# Cross3DGS capture-to-view app (Android)

The `:e2e` module runs the whole pipeline on the phone:

```text
Capture -> Extract frames -> SfM (SIFT, matching, mapping) -> 3DGS optimization -> Free-view viewer
```

It records a video with ARCore, extracts sharp frames, runs COLMAP or
FlashSfM Vulkan through [`libs/cross3dgs_sfm`](../libs/cross3dgs_sfm/README.md),
trains with InstantGS
or Cross3DGS, and opens an orbit viewer. It is a separate app from the
training app `:app` ([README.md](README.md)).

## Build

Prerequisites are listed in the [top-level README](../README.md#android).
The script builds the SfM library (`scripts/build_android_sfm.ps1`, which
needs `external/colmap`, a bootstrapped vcpkg, and NDK 28.2) and then the APK:

```powershell
git submodule update --init external/colmap external/flashsfm-vulkan
.\scripts\build_android_e2e.ps1 -VcpkgRoot <vcpkg root> -FlashSfm ON
adb install -r android\e2e\build\outputs\apk\release\e2e-release.apk
```

`-FlashSfm ON` requires both backends, `OFF` builds COLMAP alone and
`AUTO` (default) includes FlashSfM when the submodule is initialized.
The build uses the host `glslc` from the Vulkan SDK or NDK.
The script rebuilds SfM incrementally and checks that the APK contains
that library. Gradle verifies its SHA-256 and source inputs against the
adjacent `.sha256` file even with `-SkipSfmBuild` or a custom
`-PsfmJniDir`. If the check fails, run the build above without skipping SfM.
A Gradle clean alone leaves the external library unchanged.

The device needs ARCore (Google Play Services for AR).

## Use

1. New runs start with 60 frames and **InstantGS**. Use **Extract frames**
   to change the count (8 to 240). Tap **InstantGS** to choose Cross3DGS
   and its Demo (3k updates, 250k Gaussians) or Full (30k updates, 1M
   Gaussians) preset. Both use SH degree 3 and MCMC.
2. Tap **Capture**, walk slowly around the subject, and tap **Stop
   recording**. The remaining stages run automatically, and the status line
   shows the current step and its progress. During optimization the view
   shows the training photo, the current render of the same view, and the
   per-pixel loss.
3. In the viewer, drag to rotate, pinch to zoom, and drag with two fingers to
   pan. The view is level with gravity and orbits the subject.

**Import video** starts a run from a video another app recorded, such as the
phone's camera app (walk around the subject the same way; zooming or cutting
during the video breaks SfM). It has no AR poses, so scale and the up
direction are unknown and the viewer may open tilted. The focal length comes
from the video's metadata when it has one (iPhone videos usually do, Android
videos usually do not); otherwise SfM estimates it. The imported video is
kept with the captures.

New runs use **FlashSfM Vulkan** when bundled. In **SfM settings**, choose
**COLMAP** to switch back. COLMAP-only builds keep the COLMAP default.
COLMAP offers incremental and global mapping. FlashSfM uses a global
pose graph and defaults to automatic matching. Both support shared
intrinsics or one camera per frame. FlashSfM uses available AR intrinsics
for initialization and aligns the final map to AR positions.

With FlashSfM selected, open **SfM settings → FlashSfM preset** and choose
**Fastest** (default) or **Fine**, then tap **Apply**. Fastest matches up to
2,048 features per image. Fine matches up to 4,096 and takes longer.
The choice is saved per run, independently of the training preset.

**Run saved capture** processes an earlier capture again in a new run, and
**Replay frozen SfM input** reruns SfM onward from an earlier run's extracted
frames. During SfM the view shows the SIFT keypoints, the image-pair match
matrix beside the newest matched pair, and the growing sparse model.

`output/splat.ply` stays in the normalized frame the optimizer used. When the
run has gravity priors, the first view also writes
`output/splat_gravity_up.ply`: the same Gaussians rotated so world down is
+Y, for viewing in other 3DGS tools. Both use the standard 3DGS PLY layout.

## Run layout

Every capture and run gets its own folder, and nothing is overwritten:

```text
files/capture_to_view/
  captures/capture_<time>_<id>/       video.mp4, arcore_poses.txt, sensors.csv, capture.png
                                      (imported: video.mp4, import.json, capture.png)
  runs/run_<time>_<id>/
    input/capture/                    copy of the capture
    extract/                          images/, frame_priors.txt
    sfm/                              sparse/ and, with COLMAP, database.db
    training/                         images/, sparse/0/
    output/                           bench.json, splat.ply, splat_gravity_up.ply, render/, target/
    screenshots/                      one screenshot per stage
    pipeline.log, telemetry.csv, project_manifest.json
```

`project_manifest.json` records the settings, per-stage times, and SHA-256
hashes of every file. To copy a finished run to the computer and score its
held-out views, run from bash (PowerShell's `>` corrupts binary output):

```sh
adb exec-out run-as org.unclearness.cross3dgs.e2e \
    tar -c -C files/capture_to_view/runs <run id> > run.tar
mkdir -p out/capture_to_view && tar -x -f run.tar -C out/capture_to_view
uv run --with torch --with torchvision --with torchmetrics \
    python scripts/common_evaluator.py --name <run id> \
    --render-dir out/capture_to_view/<run id>/output/render \
    --target-dir out/capture_to_view/<run id>/output/target \
    --output out/capture_to_view/<run id>/common_eval.json
```

## Launch options

```sh
adb shell am start -n org.unclearness.cross3dgs.e2e/org.unclearness.cross3dgs.E2eActivity \
    --es run_id <run id> --es viewer_reference_image frame_0096.jpg
```

opens a finished run in the viewer from a chosen registered camera.
`--ez sfm_preview false` turns off the SfM live preview for new runs.
`--es sfm_backend colmap|flashsfm`, `--es sfm_preset fastest|fine` (FlashSfM),
`--es sfm_mapper incremental|global` (COLMAP),
`--es sfm_matching auto|sequential|exhaustive` and
`--ez shared_intrinsics true|false` set the SfM choices of the run, and
`--es import_video <path>` starts a run from a video file on the phone
that the app can read.

For an end-to-end replay, use **Run saved capture** or pass
`--es capture_bundle <absolute-path-to-sealed-capture>` with a new
`--es run_id`. The app extracts frames from the recording and runs SfM.
With 60 frames and sequential COLMAP the native log reports 297 pairs. Use
`--es sfm_matching exhaustive` to compare all 1,770 pairs.

[InstantGS](../docs/instantgs.md) is the default for a new run. It uses the
registered pinhole cameras, 999 updates, a maximum of 2.4 million Gaussians
and a batch pair capacity of 16,777,216. The settings dialog lets you
change the update count and Gaussian capacity. The project records
`optimization_config.trainer`. Projects without that field use Cross3DGS.
Both trainers write `splat.ply` and `checkpoint.d3gs` for the same viewer.
Select a method explicitly with `--es trainer instantgs` or
`--es trainer cross3dgs`. With no explicit trainer, a `preset` or
`speed_mode` extra selects Cross3DGS for compatibility.

For Cross3DGS, `--es speed_mode quality|normal|fast` sets the mode (default
`fast`, see [../docs/speedup.md](../docs/speedup.md)); the 3DGS settings
dialog has the same choice, and `optimization_config.speed_mode` in the
manifest records it.
