# InstantGS training

[InstantGS](https://github.com/jonggul2/InstantGS) trains on batches of
camera views and changes resolution during optimization. Cross3DGS
implements this method in C++ and Vulkan compute. It uses the same COLMAP
datasets, PLY format and capture-app viewer as the standard trainer.

## Choose a trainer

| Goal | Training CLI | Python runner |
| --- | --- | --- |
| Standard 3DGS, default | `--trainer cross3dgs` | `--methods cross3dgs` |
| Multi-view InstantGS | `--trainer instantgs` | `--methods instantgs` |

The standard trainer keeps its [speed modes](speedup.md) and defaults to
`fast`. InstantGS controls its own optimizer, sampling, spherical harmonic
degree changes and density updates. It selects kernels from the GPU's
capabilities. Passing `--speed-mode` to InstantGS is an error.

Build the [desktop tools](../README.md#build-desktop) and provide the
[dataset](../README.md#datasets). From the repository root run

```sh
uv run python scripts/run_desktop.py --methods instantgs \
    --scenes bicycle --output out/instant
```

To compare both trainers on the same views, select
`--methods cross3dgs instantgs`. The runner uses each method's own preset
and records the update counts in `summary.json`. Use a fresh output folder
per experiment. A shared `--iterations N` overrides **both** budgets.

Both trainers use the same seed in a mixed run. The default seed is 42
for a mixed run and 0 for InstantGS alone. Use `--seeds` to choose explicitly.
Compare `optimization_loop_wall_seconds` in `summary.json` for the elapsed
time in each trainer. The existing `train_seconds` field retains the timing
convention of each method.

For direct control, set `EXE` to the Release `cross_3dgs_train` binary.

```sh
"$EXE" --trainer instantgs --dataset-root data/360_v2 \
    --scene bicycle --image-dir images_4 --sparse-dir sparse/0 \
    --train-iterations 999 --strict-raster --verbose \
    --output-ply out/bicycle/splat.ply \
    --output-checkpoint out/bicycle/checkpoint.d3gs \
    --benchmark-json out/bicycle/bench.json \
    --evaluation-image-dir out/bicycle
```

The CLI writes only the requested artifacts. The checkpoint holds the
trained Gaussians in the normalized coordinates expected by the viewer.
It does not store optimizer history. The model export runs after
training, in chunks to bound peak CPU memory. The capture apps select
the InstantGS pixel filter and opacity compensation when reopening these
checkpoints. Other PLY viewers may apply a different filter.

## Compare training presets

To compare against the 30,000-update Cross3DGS preset, run each method
in a separate output directory. The examples use the three outdoor
and four indoor Mip-NeRF 360 scenes and keep the default update counts.
Run them from the repository root in a POSIX shell.

```sh
scenes="bicycle garden stump room counter kitchen bonsai"
for mode in quality fast; do
    uv run python scripts/run_desktop.py --methods cross3dgs \
        --scenes $scenes --seeds 42 --output "out/$mode" \
        --extra-arg=--speed-mode --extra-arg="$mode"
done
uv run python scripts/run_desktop.py --methods instantgs \
    --scenes $scenes --seeds 0 --output out/instantgs
```

Each run scores the held-out images with the common evaluator. The
[published comparisons](speedup.md#seven-scene-desktop-comparison) use
the paper's camera-ready time as the reference for each device and scene.

## Input cameras

Provide equal-size images and a binary COLMAP model with at least four
3D points. Use undistorted `PINHOLE` or `SIMPLE_PINHOLE` images. The
loader resolves the camera ID of each registered frame and scales its
intrinsics to the actual image size. `PINHOLE` supplies independent
`fx`, `fy`, `cx` and `cy`. `SIMPLE_PINHOLE` uses the same focal length on
both axes. Multiple frames can share a camera ID. Use distinct camera IDs
for different calibrations.

In C++, the `train` and `test` entries in
[`SceneData`](../libs/cross3dgs_instant/include/cross3dgs/instant/scene.h)
expose these four fields in pixels at the loaded resolution. The first
pixel centre is (0.5, 0.5) in COLMAP coordinates. Set any overrides before
constructing the trainer. The projection, optimizer and density probes use
the same calibration at every pyramid level. Camera poses and intrinsics
remain fixed during training.

## Schedule and measurements

The [shared preset](../configs/instantgs.json) holds out every eighth
registered image in filename order. For scenes with at least four
training views it uses 999 updates and 3,596 camera views.

| Updates | Linear resolution relative to the input | Views per update |
| --- | ---: | ---: |
| 1–399 | 1/4 | 4 |
| 400–599 | 1/2 | 4 |
| 600–799 | Full | 4 |
| 800–999 | Full | 2 |

The unified CLI defaults to the strict 1/8192 transmittance cutoff,
DSSIM weight 0.65, compact-box multiplier 0.25 and sampling seed 0.
`--train-iterations N` means exactly N updates. The standalone
`cross_3dgs_instant` executable accepts the original InstantGS argument
names. Its `--iterations` argument is the exclusive end index. To use the same
recipe in that interface, specify `--iterations 1000 --eval --strict_raster` together with
`--lambda_dssim 0.65 --compact_box_mult 0.25`. Its original image layout
and `results.json` are preserved.

- `total_train_seconds` measures the update loop through the final GPU
  wait. It includes streaming and any requested live previews. Loading,
  pipeline setup, scoring and model export are separate. With `--repeat`,
  the CLI prints every iteration of the experiment, saves the last
  result and measures the wall time of the entire process.
- `render/view_000.png` and `target/view_000.png` are corresponding
  evaluation images. `evaluation_mean_view_psnr` averages PSNR across views.
  `evaluation_psnr` uses the pooled mean squared error.
- `--profile` records extra GPU timestamps and adds synchronization.
  Use separate runs for timings and for profiling.
- `--gaussian-capacity` limits the live model and `--pair-capacity`
  limits tile and Gaussian pairs across the whole batch. Increasing a
  capacity requires more memory. Overflow or clamping fails the run.
- `--stream-train-targets` uploads the requested views for each batch.
  On POSIX systems `--map-images` can also store decoded images in
  temporary file-backed memory. This needs free storage during the run.

## GPU execution

Desktop, Android and iOS call the same [C++ trainer](../libs/cross3dgs_instant/src/trainer.cpp)
and build kernels from the same [GLSL sources](../libs/cross3dgs_instant/shaders).
Android JNI and the iOS capture app pass preview and cancellation callbacks
through [`RunMobile`](../libs/cross3dgs_instant/src/run.cpp), which calls
the same `Run` entry point as the desktop CLI.

The [training schedule](../libs/cross3dgs_instant/src/schedule.cpp) determines
which views, resolutions, SH degrees and density updates each step uses.
Given the same options and training camera count, these choices are
independent of the GPU. The batch size is capped by the number of available
training cameras.

The standard Cross3DGS trainer selects from a [catalog of 320 execution schedules](../libs/cross3dgs/src/schedule_ledger.cpp).
InstantGS has its own selection rules. During setup it uses the device
capabilities, image dimensions, memory limits and shader checks to select
a raster backward implementation. These are fixed rules. Startup checks
whether a path is supported and runs a matrix correctness test when
eligible. It does not time all the variants to choose the fastest one.

| Default backward path | When it is selected | Fields in `bench.json` |
|---|---|---|
| Cooperative matrix | The required matrix operations and float atomics are supported, buffers fit, and the matrix layout test passes | `cooperative_matrix: true` |
| Subgroup queue | The device matches a supported subgroup configuration and the dispatch and storage limits allow it | `subgroup_backward: true` |
| Scalar | The other paths are unavailable on a supported device | Both fields are `false` |

For example, the RTX PRO 6000 used the cooperative matrix path in the
bicycle benchmark. The Adreno 740 and Mali-G1 Ultra used the subgroup
queue. The M5 Pro and iPhone 12 Pro used the scalar path.

The [kernel rules](../libs/cross3dgs_instant/src/shader.h) also select
subgroup widths, native float addition or compare-and-swap, and arithmetic
variants for specific devices. The runtime can stream training targets or
page storage buffers to fit the device. Inspect `backward_subgroup_size`,
`gradient_cas`, `streamed_targets` and `paged_storage` in the same report.

## Platforms

GLSL ships in the binaries. `--shader-dir` is a development override
for a complete external shader directory. On supported devices, InstantGS
can use Vulkan 1.4 and SPIR-V 1.6. Its automatic selection falls back to
Vulkan 1.1 and SPIR-V 1.3. Set `CROSS3DGS_VK_API=1.1` to test the portable
path. Forcing `1.4` on an unsupported configuration reports an error.
The standard Cross3DGS trainer uses Vulkan 1.1 and SPIR-V 1.3 regardless
of this setting. The installed SDK and MoltenVK version numbers are
independent of the requested Vulkan API version.

Use `--verbose` or check `vulkan_api`, `spirv_version`, the subgroup width
and the backward path in the InstantGS report. To compare raster kernels on the same device use
[`benchmark.py --portable`](../tools/instant_cli/benchmark.py).

The [Android](../android/README.md) and [iOS](../ios/README.md) training
runners accept `--config configs/instantgs.json`. New captures in the
[Android](../android/E2E_README.md) and [iOS](../ios/e2e/README.md) apps
default to incremental SfM with sequential matching followed by InstantGS.
The trainer selection is independent of SfM. Choose Cross3DGS for the
Demo and Full budgets or a speed mode. Legacy runs keep their original
Cross3DGS settings.
The preview shows one camera of the current mini-batch and its sampled
RGB L1 error. The preview error is distinct from the full optimization
objective. The saved model opens in the usual free-view viewer.

For use in another application, inspect the exported PLY over the intended
range of camera angles. Large background Gaussians can blend over the
subject at some angles and make it look washed out. Visibility depends on
the renderer's depth ordering. Held-out scores cover only the evaluation
cameras.
