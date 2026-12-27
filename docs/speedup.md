# Speedups since the camera-ready version

`main` trains faster than the version used for the paper and reaches the same
quality. The paper's numbers come from the camera-ready code, which is kept
unchanged on the
[`camera-ready`](https://github.com/unclearness/cross3dgs/tree/camera-ready)
branch (commit
[`d69f79e`](https://github.com/unclearness/cross3dgs/commit/d69f79e)). Use that
branch to reproduce the paper.

On bicycle at the paper's standard-quality setting, the default mode
(`fast`) is **26–62% faster** than camera-ready on the paper's eight device
configurations. PSNR is never more than 0.01 dB below the paper's value.

## Speed modes

These modes apply to the standard Cross3DGS trainer. Select
[InstantGS](instantgs.md) separately with `--trainer instantgs` on the CLI.
The capture apps start new runs with InstantGS. Switch to Cross3DGS to
use these speed modes.

Every platform takes one of three speed modes. Each mode is a fixed set of
options and adds to the mode before it
([`speed_mode.h`](../libs/cross3dgs/include/cross3dgs/speed_mode.h)):

| Mode | Adds | Effect on results |
|---|---|---|
| `quality` | Exact tile culling; chunked pixel-stream backward where the device's schedule allows it | None: the same render and gradients, up to summation order |
| `normal` | BF16 Adam moments with stochastic rounding; sparse Adam for the SH coefficients of splats that were not rendered | No measured quality change |
| `fast` (default) | SSIM computed on 16×16 tiles instead of the whole image; each update samples one pixel of every 2×2 block | SSIM about 0.01 lower and LPIPS about 0.014 higher; PSNR unchanged |

How to choose a mode:

| Platform | Setting |
|---|---|
| Desktop CLI, iOS training app (which wraps the CLI) | `--speed-mode quality\|normal\|fast` |
| `scripts/run_desktop.py`, `scripts/benchmark_ios.py` | `--extra-arg=--speed-mode --extra-arg=<mode>` |
| Android training app | intent extra `--es speed_mode <mode>` |
| `scripts/benchmark_android.py` | `--extra speed_mode=<mode>` |
| Capture-to-view app, Android | 3DGS settings dialog, or intent extra `--es speed_mode <mode>` |
| Capture-to-view app, iOS | 3DGS settings dialog, or launch argument `-speed_mode <mode>` |

Each run's `bench.json` records `speed_mode` and the options it turned on.

## Results

Setup:

- Scene: bicycle at the paper's standard quality (30k updates, SH degree 3,
  MCMC up to 1M Gaussians, `configs/standard_quality.json`).
- Runs: one run per mode on each device, seed 20260815. The device rested
  before each run: a GPU temperature limit on NVIDIA, a battery temperature
  limit on Android, 10 minutes idle elsewhere.
- Baseline: the paper's camera-ready values, which are three-run medians.
  Camera-ready was not run again.
- Timing: total training seconds. The paper's timing scopes differ a little
  between devices (Figure 3), so differences of a few percent are not
  meaningful.
- PSNR: mean over the 25 held-out views from `scripts/common_evaluator.py`.

Training time relative to camera-ready:

| Device | Camera-ready (s) | `quality` | `normal` | `fast` (default) |
|---|---:|---:|---:|---:|
| NVIDIA RTX PRO 6000 (Windows) | 115 | −10% | −21% | **−26%** |
| AMD RX 9070 XT (Linux) | 229 | −11% | −23% | **−31%** |
| Intel Iris Xe (Windows) | 5974 | −41% | −32% | **−53%** |
| Intel UHD 730 (Linux) | 12401 | −12% | −13% | **−41%** |
| Apple M5 Pro (macOS) | 526 | −4% | −15% | **−40%** |
| Apple A14 (iPhone 12 Pro) | 11622 | −2% | −8% | **−46%** |
| Qualcomm Adreno 740 (Android) | 10207 | −15% | −19% | **−53%** |
| Arm Mali-G1 Ultra (Android) | 8503 | −39% | −42% | **−62%** |

Quality (PSNR / SSIM / LPIPS-AlexNet):

| Device | Camera-ready | `quality` | `normal` | `fast` |
|---|---|---|---|---|
| RTX PRO 6000 | 25.30 / 0.767 / 0.196 | 25.29 / 0.768 / 0.195 | 25.32 / 0.768 / 0.194 | 25.34 / 0.757 / 0.210 |
| RX 9070 XT | 25.30 / 0.767 / 0.196 | 25.33 / 0.769 / 0.193 | 25.33 / 0.768 / 0.195 | 25.35 / 0.757 / 0.209 |
| Iris Xe | 25.28 / 0.766 / 0.196 | 25.32 / 0.768 / 0.194 | 25.32 / 0.768 / 0.195 | 25.32 / 0.756 / 0.210 |
| UHD 730 | 25.30 / 0.767 / 0.196 | 25.30 / 0.768 / 0.195 | 25.34 / 0.768 / 0.195 | 25.33 / 0.757 / 0.209 |
| M5 Pro | 25.29 / 0.767 / 0.196 | 25.32 / 0.768 / 0.194 | 25.30 / 0.768 / 0.195 | 25.36 / 0.757 / 0.209 |
| A14 | 25.28 / 0.767 / 0.196 | 25.31 / 0.768 / 0.195 | 25.31 / 0.768 / 0.195 | 25.33 / 0.757 / 0.210 |
| Adreno 740 | 25.29 / 0.767 / 0.196 | 25.32 / 0.767 / 0.195 | 25.31 / 0.768 / 0.195 | 25.33 / 0.757 / 0.209 |
| Mali-G1 Ultra | 25.30 / 0.767 / 0.195 | 25.33 / 0.768 / 0.195 | 25.31 / 0.768 / 0.194 | 25.34 / 0.757 / 0.210 |

`quality` and `normal` keep LPIPS within 0.003 of camera-ready
(0.193–0.195 against 0.195–0.196). `fast` changes the loss (tile SSIM),
which raises LPIPS to 0.209–0.210 and lowers SSIM by about 0.01.
All metrics come from `scripts/common_evaluator.py` on the held-out views. For
Android and iOS, LPIPS was computed afterwards from the saved renders.

How much `quality` gains depends on the backward schedule that a device
selects:

- **Mali-G1 Ultra, Iris Xe, UHD 730:** these GPUs have no float atomic add
  and select the pixel-stream backward with u32 CAS, which `quality` replaces
  with the chunked backward. It does most of the work on Mali and Iris Xe
  (−39% and −41%) and less on UHD 730 (−12%).
- **Adreno 740, RX 9070 XT:** these keep their per-splat backward and gain
  from tile culling (−11% to −15%).
- **RTX PRO 6000:** keeps its tiled backward with native atomics (−10%).
- **Apple GPUs:** these use the pixel-stream backward with native atomics,
  which is not chunked, and gain little from `quality` (−2% to −4%).
- **All devices:** `fast` adds the largest step, except on the two discrete
  desktop GPUs (RTX PRO 6000, RX 9070 XT), where `normal` adds more. On
  mobile GPUs most of the `fast` step comes from pixel striding.

These are single runs. The Iris Xe laptop measured `normal` slower than
`quality`, which no other device did. This is likely run-to-run variation on
a thermally limited laptop.

## What changed, by mode

All changes keep the schedule-selection method of the paper. New backward
variants enter the schedule catalog as candidates with feasibility rules and
device evidence, so the policy picks them per device. Catalog changes bump
`catalog_version` and `catalog_sha256`.

The ideas come from published work, cited below. The code is new and written
for Cross3DGS in GLSL (see [Sources and licenses](#sources-and-licenses)).

### `quality`

- **Exact tile culling.**
  - Source: AccuTile in Speedy-Splat [1], Sec. 4.1, which perf-gs [3] also
    uses.
  - What we did: for each 16-pixel tile row, the projection computes the
    x-range of the splat's alpha ≥ 1/255 ellipse. Tiles outside that range
    get no tile-splat pair. Counting and pair emission share the same code,
    so they always enumerate the same tiles.
  - Result: 18–21% fewer pairs on bicycle, with a bit-identical render
    (`tests/gpu/test_exact_tile_cull.cpp`).
- **Chunked pixel-stream backward.**
  - Source: the per-chunk backward of PennyGS [2].
  - What we did: in the pixel-stream backward with u32 CAS, the gradients of
    16 splats at a time are reduced with subgroup adds and shared memory, and
    each splat then gets one atomic per component instead of one per
    subgroup. Shared memory is sized from the device's minimum subgroup size.
  - It is a catalog candidate, `pixel_stream_chunked`, with the new rule
    `HC-SUBGROUP-CHUNKED-01`, and is used only when the ledger accepts it. On
    Qualcomm a conformance probe lost gradients, so it is rejected there
    (`HC-ATOMIC-SCATTER-QCOM-01`).
  - Result: it matches the unchunked backward to about 1e-7
    (`tests/gpu/test_chunked_backward.cpp`).
- **Fix.** A redundant gradient clear on the split projection/optimizer path
  is removed (Adreno: 10.4 → 2.5 ms per step).

### `normal`

- **BF16 Adam moments with stochastic rounding.**
  - Sources: compact moments in PennyGS [2]; stochastic rounding of BF16
    moments in perf-gs [3].
  - What we did: Cross3DGS already had BF16 moments, rounded to nearest. We
    added stochastic rounding: random bits are added below the kept mantissa
    before truncation, using the PCG hash of Jarzynski and Olano [5]. Without
    it, the second moment's small per-step change is lost to rounding.
- **Sparse Adam for SH coefficients.**
  - Sources: sparse Adam in Taming 3DGS [4], as used by PennyGS [2].
  - What we did: the Adam update of the higher-order SH coefficients skips
    splats whose color received no gradient in the step. Position, scale,
    rotation, opacity and the DC color are still updated every step, so the
    MCMC regularizers keep acting.

### `fast`

- **Tile SSIM.**
  - Source: tile SSIM in PennyGS [2], Sec. 3.5.
  - What we did: SSIM uses uniform 16×16 windows instead of the 11×11
    Gaussian window, on a grid whose origin shifts every step. One pass
    computes the L1 and SSIM values and their gradients.
- **Pixel stride 2.**
  - Sources: strided pixel sampling in PennyGS [2], related to Turbo-GS [6].
  - What we did: each update renders one pixel of every 2×2 block, cycling
    through the four positions. It renders as a half-resolution camera with a
    shifted principal point, so Gaussians are evaluated at the true pixel
    centers and compared with real target pixels, not averages.

### References

1. Hanson et al., *Speedy-Splat: Fast 3D Gaussian Splatting with Sparse
   Pixels and Sparse Primitives*.
   [arXiv:2412.00578](https://arxiv.org/abs/2412.00578)
2. Nge et al., *PennyGS: Full Resolution 3DGS Training in Minutes on Consumer
   GPUs*. [arXiv:2611.27525](https://arxiv.org/abs/2611.27525)
3. Electronic Arts SEED, *perf-gs*.
   [github.com/electronicarts/perf-gs](https://github.com/electronicarts/perf-gs)
4. Mallick et al., *Taming 3DGS: High-Quality Radiance Fields with Limited
   Resources*.
   [arXiv:2406.15643](https://arxiv.org/abs/2406.15643)
5. Jarzynski and Olano, *Hash Functions for GPU Rendering*, JCGT 9(3), 2020.
6. Dhiman et al., *Turbo-GS: Accelerating 3D Gaussian Fitting for High-Quality Radiance
   Fields*. [arXiv:2412.13547](https://arxiv.org/abs/2412.13547)

## Sources and licenses

- All code in these changes was written for Cross3DGS. It is covered by the
  repository's license: AGPL-3.0-or-later, or the commercial license (see
  the README).
- **PennyGS** has no public code. Only the techniques described in the paper
  were reimplemented.
- **perf-gs** (BSD-3-Clause) was read as a reference for the techniques it
  uses. No code was copied from it, so nothing from it is added to
  `THIRD_PARTY_NOTICES.md`.
- The PCG hash [5] is a published algorithm used with its standard
  constants.
- No data or assets were added. perf-gs's optional blue-noise masks, which
  are under a separate non-commercial license, are not used.

## Comparing individual options

[`run_sweep.py`](../scripts/perf_survey/run_sweep.py) runs desktop variants.
[`android_ab.py`](../scripts/perf_survey/android_ab.py) starts each Android
variant from the same checkpoint. The flags add to the selected Cross3DGS
mode, so record the mode as well as the flags. A sweep called `base` still
uses that mode. Use the camera-ready branch for the original baseline.

| Option | Training CLI | Android `perf_flags` |
| --- | --- | --- |
| Exact tile culling | `--exact-tile-cull` | 1 |
| Tile SSIM | `--tile-ssim` | 2 |
| Stochastic rounding | `--adam-moments bf16sr` | 4 with `adam_moments=bf16` |
| Sparse Adam, mode 3 | `--sparse-adam-mode 3` | 8 |
| Strided pixel sampling | `--pixel-stride 2` | 16 |
| Fenced per-pass timing | — | 32 |
| Chunked raster backward | `--chunked-raster-backward` with 4, 8, 16 or 32 | 64 for 16, 128 for 8 or 192 for 4 |
