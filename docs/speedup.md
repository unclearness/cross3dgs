# Training time compared with the paper

All training speedups and time savings use the
[`camera-ready` branch](https://github.com/unclearness/cross3dgs/tree/camera-ready) as the baseline on the same
hardware and scenes. A speedup of 2× means half the training time,
or 50% less time.

- **Speedup** = camera-ready seconds / measured seconds.
- **Time saved** = (1 − measured seconds / camera-ready seconds) × 100%.

The [paper](https://openaccess.thecvf.com/content/WACV2027W/EOF/html/Sato_Cross3DGS_Unified_Vulkan-Based_3D_Gaussian_Splatting_Training_from_Workstations_to_WACVW_2027_paper.html) reports three-run medians.
The newer runs use the standard Cross3DGS `fast` preset (30,000 updates,
MCMC, up to one million Gaussians) or the strict [InstantGS preset](instantgs.md)
(999 updates, 3,596 sampled views). The two trainers use different training
schedules. Each ratio measures the speedup for the entire optimization loop.

## Seven-scene desktop comparison

Mean time per scene on the **NVIDIA RTX PRO 6000 Blackwell Max-Q** fell
from **153.0 s** in the paper to **99.346 s** with `fast` and **0.890 s**
with InstantGS.

| Scene | Camera-ready (s) | `fast` (s) | Speedup | Time saved | InstantGS (s) | Speedup | Time saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| bicycle | 115.1 | 89.879 | 1.28× | 21.91% | 0.880 | 130.85× | 99.24% |
| garden | 110.0 | 78.837 | 1.40× | 28.33% | 1.084 | 101.44× | 99.01% |
| stump | 110.0 | 84.829 | 1.30× | 22.88% | 0.869 | 126.60× | 99.21% |
| room | 169.6 | 91.119 | 1.86× | 46.27% | 0.681 | 248.98× | 99.60% |
| counter | 211.2 | 119.948 | 1.76× | 43.21% | 0.925 | 228.32× | 99.56% |
| kitchen | 183.3 | 114.422 | 1.60× | 37.58% | 1.005 | 182.42× | 99.45% |
| bonsai | 171.8 | 116.390 | 1.48× | 32.25% | 0.787 | 218.29× | 99.54% |
| **Mean** | 153.0 | 99.346 | 1.54× | 35.07% | 0.890 | 171.88× | 99.42% |

The baseline uses the seven Mip-NeRF 360 rows of the paper's 11-scene
comparison (Table 5). We average the printed scene medians with equal
weight and divide the mean times to get the overall speedup. The
three outdoor scenes use `images_4` and the four indoor scenes use
`images_2`. We ran each scene once with seed 42 for Cross3DGS and
seed 0 for InstantGS.

| Trainer | Mean PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Camera-ready | 29.24 | 0.8753 | 0.1379 |
| Cross3DGS `fast` | 29.34 | 0.8698 | 0.1421 |
| InstantGS | 28.63 | 0.8715 | 0.1410 |

Each scene contributes the mean of its held-out views. The camera-ready
quality values above are averages of rounded values in the paper. See the
[commands for comparing presets](instantgs.md#compare-training-presets).

## Bicycle on eight devices

The following times are for **one scene**, with 25 held-out views.
Each row compares both trainers with the paper on that device.

| Device | Camera-ready (s) | `fast` (s) | Speedup | Time saved | InstantGS (s) | Speedup | Time saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA RTX PRO 6000 | 115.1 | 89.879 | 1.28× | 21.91% | 0.880 | 130.85× | 99.24% |
| AMD RX 9070 XT | 229 | 157.460 | 1.45× | 31.24% | 2.709 | 84.54× | 98.82% |
| Intel Iris Xe | 5,974 | 2,817.370 | 2.12× | 52.84% | 75.610 | 79.01× | 98.73% |
| Intel UHD 730 | 12,401 | 7,303.190 | 1.70× | 41.11% | 246.502 | 50.31× | 98.01% |
| Apple M5 Pro | 526 | 315.992 | 1.66× | 39.93% | 5.749 | 91.50× | 98.91% |
| iPhone 12 Pro (A14) | 11,622 | 6,269.490 | 1.85× | 46.05% | 110.552 | 105.13× | 99.05% |
| Qualcomm Adreno 740 | 10,207 | 4,784.690 | 2.13× | 53.12% | 138.817 | 73.53× | 98.64% |
| Arm Mali-G1 Ultra | 8,503 | 3,259.410 | 2.61× | 61.67% | 111.391 | 76.33× | 98.69% |

The camera-ready times come from the paper's cross-device comparison,
using the more precise 115.1 s value from Table 5 for the RTX PRO 6000.
Speedups and savings use unrounded measurements for the current runs.
The training interval covers the optimizer loop through the final GPU
wait. It excludes data loading, setup, SfM, evaluation and export. The
paper's timing scopes vary slightly by device, so the ratios are approximate.

The RX 9070 XT InstantGS time averages two warm runs. The Iris Xe time
averages two runs. The other InstantGS results use single runs. UHD 730
and Mali timings include profiling. The RTX PRO 6000 `fast` result comes
from the seven-scene run above. The other `fast` results use saved
optimization-loop timings from the earlier speed-mode benchmark.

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
| `fast` (default) | SSIM computed on 16×16 tiles instead of the whole image; each update samples one pixel of every 2×2 block | On bicycle, SSIM falls by about 0.01 and LPIPS rises by about 0.014 at similar PSNR |

How to choose a mode:

| Platform | Setting |
|---|---|
| Desktop CLI, iOS training app (which wraps the CLI) | `--speed-mode quality\|normal\|fast` |
| `scripts/run_desktop.py`, `scripts/benchmark_ios.py` | `--extra-arg=--speed-mode --extra-arg=<mode>` |
| Android training app | intent extra `--es speed_mode <mode>` |
| `scripts/benchmark_android.py` | `--extra speed_mode=<mode>` |
| Capture-to-view app, Android | 3DGS settings dialog, or intent extra `--es speed_mode <mode>` |
| Capture-to-view app, iOS | 3DGS settings dialog, or launch argument `-speed_mode <mode>` |

Each standard run's `bench.json` records `speed_mode` and the options it turned on.

## Original speed-mode benchmark

This earlier benchmark compares the three standard Cross3DGS modes on
bicycle. The percentages show time saved relative to camera-ready.
The RTX PRO 6000 `fast` run here took 85.33 s. The seven-scene comparison
above uses a separate run that took 89.879 s on bicycle.

- One run per mode and device used the first random seed in the
  [published desktop example](https://github.com/unclearness/cross3dgs/blob/d69f79e1431d39d7ba71e22c29065dca67a4b4ce/README.md#L172-L179).
  Devices cooled before each run.
- The standard-quality preset uses 30,000 updates, SH degree 3 and MCMC
  with a one-million-Gaussian cap. Timing uses the original trainer's
  total training seconds. The table rounds times to whole seconds.
- PSNR is the mean across the 25 held-out views.

| Device | Camera-ready (s) | Time saved, `quality` | Time saved, `normal` | Time saved, `fast` |
|---|---:|---:|---:|---:|
| NVIDIA RTX PRO 6000 (Windows) | 115 | 10% | 21% | **26%** |
| AMD RX 9070 XT (Linux) | 229 | 11% | 23% | **31%** |
| Intel Iris Xe (Windows) | 5974 | 41% | 32% | **53%** |
| Intel UHD 730 (Linux) | 12401 | 12% | 13% | **41%** |
| Apple M5 Pro (macOS) | 526 | 4% | 15% | **40%** |
| Apple A14 (iPhone 12 Pro) | 11622 | 2% | 8% | **46%** |
| Qualcomm Adreno 740 (Android) | 10207 | 15% | 19% | **53%** |
| Arm Mali-G1 Ultra (Android) | 8503 | 39% | 42% | **62%** |

Quality (PSNR / SSIM / LPIPS-AlexNet):

| Device | Camera-ready | `quality` | `normal` | `fast` |
|---|---|---|---|---|
| RTX PRO 6000 | 25.30 / 0.767 / 0.196 | 25.29 / 0.768 / 0.195 | 25.32 / 0.768 / 0.194 | 25.34 / 0.757 / 0.210 |
| RX 9070 XT | 25.30 / 0.767 / 0.196 | 25.33 / 0.769 / 0.193 | 25.33 / 0.768 / 0.195 | 25.35 / 0.757 / 0.209 |
| Iris Xe | 25.28 / 0.766 / 0.196 | 25.32 / 0.768 / 0.194 | 25.32 / 0.768 / 0.195 | 25.32 / 0.756 / 0.210 |
| UHD 730 | 25.30 / 0.767 / 0.196 | 25.30 / 0.768 / 0.195 | 25.34 / 0.768 / 0.195 | 25.33 / 0.757 / 0.209 |
| M5 Pro | 25.29 / 0.767 / 0.196 | 25.32 / 0.768 / 0.194 | 25.30 / 0.768 / 0.195 | 25.36 / 0.757 / 0.209 |
| A14 | 25.28 / 0.767 / 0.196 | 25.31 / 0.768 / 0.195 | 25.31 / 0.768 / 0.195 | 25.33 / 0.757 / 0.210 |
| Adreno 740 | 25.28 / 0.767 / 0.196 | 25.32 / 0.767 / 0.195 | 25.31 / 0.768 / 0.195 | 25.33 / 0.757 / 0.209 |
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
  (39% and 41% time saved) and less on UHD 730 (12%).
- **Adreno 740, RX 9070 XT:** these keep their per-splat backward and gain
  from tile culling (11% to 15% time saved).
- **RTX PRO 6000:** keeps its tiled backward with native atomics (10% time saved).
- **Apple GPUs:** these use the pixel-stream backward with native atomics,
  which is not chunked, and gain little from `quality` (2% to 4% time saved).
- **All devices:** `fast` adds the largest step, except on the two discrete
  desktop GPUs (RTX PRO 6000, RX 9070 XT), where `normal` adds more. On
  mobile GPUs most of the `fast` step comes from pixel striding.

These are single runs. The Iris Xe laptop measured `normal` slower than
`quality`, which no other device did. This is likely run-to-run variation on
a thermally limited laptop.

## What changed, by mode

The three standard modes use the paper's schedule-selection method. New backward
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
