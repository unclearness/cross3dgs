# cross3dgs_sfm

The Android and iOS capture apps use one C interface for COLMAP on the CPU
and [FlashSfM Vulkan](https://github.com/unclearness/flashsfm-vulkan).
Both write binary PINHOLE reconstructions for the same training scene loader.

| Path | Role |
|---|---|
| `include/cross3dgs_sfm.h` | Backend selection, reconstruction, cancellation, logging and live preview |
| `src/cross3dgs_sfm.cc` | Feature extraction → matching → mapping with the recorded options and AR frame priors |
| `src/video_metadata.cc` | Focal length from an imported MP4/MOV's metadata (`cross3dgs_sfm_video_focal_35mm`) |
| `src/sfm_preview.{h,cc}` | Live preview renderer (see below) |
| `jni/cross3dgs_sfm_jni.cc` | Android-only JNI wrapper for `org.unclearness.cross3dgs.SfmNativeBridge` |
| `CMakeLists.txt` | Mobile project with COLMAP and the optional `external/flashsfm-vulkan` submodule |
| `vcpkg.json`, `vcpkg-configuration.json` | Dependency manifest and pinned vcpkg baseline; openblas/clapack on Android only (iOS uses Accelerate) |
| `triplets/` | `arm64-android` (API 28, static, 16 KB pages) and `arm64-ios-cross3dgs` |
| `ports/android/`, `ports/ios/` | Per-platform overlay ports: clapack and [OpenBLAS](ports/android/openblas/README.md) for Android, gklib without `system()` for iOS |

COLMAP comes from the `external/colmap` submodule
(`unclearness/colmap`, branch `mobile-4.2.1`): COLMAP 4.2.1 plus build fixes
for Android/iOS (CHOLMOD-free Eigen fallback, Android detection, optional
OpenGL lookup).

## Choose the backend

New Android and iOS captures prefer FlashSfM Vulkan with automatic matching
when the library includes it. Existing projects retain their selected backend.
Legacy projects without a backend field continue to use COLMAP.

`cross3dgs_sfm_run` retains the COLMAP behavior. Check
`cross3dgs_sfm_has_backend(CROSS3DGS_SFM_BACKEND_FLASHSFM)` to discover
build support. Call `cross3dgs_sfm_run_backend` with the desired backend
as its first argument. A missing backend or failed Vulkan initialization
returns an error. The caller can then choose whether to run COLMAP.

For explicit matching limits, call `cross3dgs_sfm_run_with_preset` with
the backend and the FlashSfM preset as the first two arguments. Both
presets retain up to 8,192 RootSIFT features per image.

| FlashSfM preset | Initial matching | Weak-link expansion |
|---|---:|---:|
| Fastest (default) | 2,048 | 4,096 |
| Fine | 4,096 | 8,192 |

These are the SfM budgets from the [paper](https://arxiv.org/pdf/2612.45186)
and the [reference implementation](https://github.com/harryzhangzhx/FlashSfM/blob/eefa597536ebf11c272cc613cd42bde6b11905ae/raw2gs.py).
The apps keep the selected limits even for small image sets, as in the
Vulkan CLI. The trainer controls its own update count. Each run records
`sfm_config.preset` and `pipeline_config.sfm_match_features` for FlashSfM.
Earlier FlashSfM runs without a preset retain Fastest.

FlashSfM runs a global pose graph. Automatic pairing considers all pairs
up to 1,000 candidate pairs and uses descriptor voting and weak-link expansion
above that. Sequential matching uses offsets 1, 2, 4, 8 and so on.
For calibrated inputs, `frame_priors.txt` supplies initial intrinsics.
The final model is aligned to the AR camera centers when available.
FlashSfM writes `sparse/0` directly. Only COLMAP creates `database.db`.
Use a fresh workspace per run.

## Live preview

`cross3dgs_sfm_set_preview(fn, user, width, height)` makes the next runs
deliver RGBA frames (at most 4/s, on a library thread, none after
`cross3dgs_sfm_run` returns) with a two-line caption, so both apps show the
same picture while SfM works:

| Stage | Picture | Caption, second line |
|---|---|---|
| SIFT | latest extracted image (dimmed) with its keypoints; circle color and radius = detection scale | `Circle color/size = scale (cyan fine → yellow coarse)` |
| Matching | image-pair matrix in capture order, cell color = geometrically verified inliers (log, inferno; color bar right), dark red = verified without geometry, dark grey = not yet verified; beside it the newest verified pair, stacked, with up to 100 inlier matches drawn as lines and the pair marked in the matrix | `Color = match quality (inliers/pair, log; dark red = none)` |
| Mapping | growing sparse model and camera frusta on a turntable about the frame priors' gravity, newest camera orange; the final model is the last frame | `Frusta = cameras (orange = newest) · up = gravity` |

FlashSfM supplies keypoints, geometric inliers and sparse model snapshots
through callbacks. For COLMAP, SQLite reads go through a separate read-only connection
(the database is in WAL mode) and the model comes from copies taken in the
incremental pipeline's registration callbacks, so the outputs are unchanged.
It does share the CPU with SfM; the apps record whether it ran in
`pipeline_config.sfm_live_preview` and can turn it off per run
(Android `--ez sfm_preview false`, iOS `-sfm_preview NO`).

## Build

The library is not part of the desktop build; each platform has a script that
configures this directory with the vcpkg toolchain chained to the platform
toolchain:

```powershell
git submodule update --init external/colmap external/flashsfm-vulkan
.\scripts\build_android_sfm.ps1 -FlashSfm ON -VcpkgRoot <vcpkg root>
```

```sh
scripts/build_ios_sfm.sh --vcpkg-root <vcpkg root> --flashsfm ON
```

`AUTO` (default) includes FlashSfM when initialized. `ON` requires the
submodule and `OFF` builds COLMAP alone. The build record includes this
choice and the enabled backend's sources and shaders.

`scripts/build_android_e2e.ps1` runs the Android step before building the APK;
see [`android/E2E_README.md`](../../android/E2E_README.md) and
[`ios/e2e/README.md`](../../ios/e2e/README.md).

Android OpenBLAS defaults to ARMv8-compatible CORTEXA57 NEON kernels and allocator
locking for concurrent FAISS callers, with one BLAS thread per caller. The
library logs its actual BLAS configuration, kernel and thread count at the
start of each run.
The `portable-blas` manifest feature selects the safe ARMV8 comparison build;
both variants retain allocator locking and single-threaded BLAS. The benchmark
sets explicit seed and 2/2/2 workers and verifies the actual iOS memory-bound
thread choices. Ordinary capture apps retain their existing defaults.
Rebuild the SfM library before packaging an APK; `-SkipSfmBuild` can otherwise
package the previous library.

To build and run the Android BLAS correctness smoke (does not install or
replace an app):

```powershell
.\scripts\build_android_sfm.ps1 -BlasSmoke
adb push build/android_sfm/build/cross3dgs_sfm_blas_smoke /data/local/tmp/cross3dgs_sfm_blas_smoke
adb shell chmod 755 /data/local/tmp/cross3dgs_sfm_blas_smoke
adb shell /data/local/tmp/cross3dgs_sfm_blas_smoke
```

This checks concurrent arithmetic correctness, not end-to-end performance.
A speed or quality comparison should use identical images and priors,
independent repetitions, and record peak memory and thermal/clock state.

## COLMAP configuration

Changing any option in `src/cross3dgs_sfm.cc` changes the recorded SfM
configuration of both apps (`pipeline_config.sfm` in the manifest, e.g.
`incremental_colmap_cpu_sift8192_single_camera_v2`). Per run the apps choose:

| Choice | Values (default first) |
|---|---|
| Mapper | incremental, global |
| Matching (incremental only) | sequential: each frame with the frames 1, 2, 4, 8, ... later; brute force: all pairs. The global mapper uses brute force up to 100 frames, sequential above |
| Intrinsics | shared by all frames, or one camera per frame |

The camera model is PINHOLE, the one the optimizer reads. Its starting focal
length is the AR session's, or the one in an imported video's metadata, or
else 0.85 x the long side, which bundle adjustment then refines (the global
mapper calibrates the view graph first).

The only per-platform
difference is that iOS bounds the extraction and matching thread counts by
`os_proc_available_memory()` to stay under the jetsam limit; Android keeps one
thread per core. Per-image SIFT features do not depend on the thread count;
matching and geometric verification vary run to run on both platforms
regardless of it.
