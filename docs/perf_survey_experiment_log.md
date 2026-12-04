# Perf survey (perf-gs / PennyGS) — experiment log

Period: 2026-11-29 to 2026-12-03.

The options below were first measured one by one as opt-in flags. Three
bundles of them became the speed modes (`quality`, `normal`, `fast`;
`cross3dgs/speed_mode.h`), with `fast` as the default after a re-benchmark on
the paper's eight device configurations
([speedup.md](speedup.md)). New backward variants went through the schedule
catalog (`libs/cross3dgs/src/schedule_ledger.cpp`, `catalog_version` +
`catalog_sha256`, vendor-keyed evidence) as in the paper.

The numbers in sections 4–8 were measured before the modes existed, when
every option was off by default ("base" = the camera-ready behavior). With
the current code every run includes at least the `quality` bundle, so the
per-option flags of section 1 only add to the selected mode.

## 1. Options and switches

| Option | CLI (`cross_3dgs_train`) | Android `perf_flags` bit | Exact? |
|---|---|---|---|
| Exact tile cull (AccuTile-style per-row ellipse span) | `--exact-tile-cull` | 1 | yes (drops zero-contribution pairs) |
| Tile SSIM (16x16 shifted-window) | `--tile-ssim` | 2 | no (loss change) |
| bf16 Adam moments + stochastic rounding | `--adam-moments bf16sr` | 4 (with `adam_moments=bf16`) | no |
| Sparse Adam (mode 3 = skip SH-rest of unrendered splats; 1 = skip idle; 2 = keep regularizer) | `--sparse-adam-mode N` | 8 (mode 3) | mode 3: approx; 1/2: Adam semantics change |
| Pixel stride 2 (2x2 strided sampling per step) | `--pixel-stride 2` | 16 | no (half the pixels per step) |
| Fenced per-pass host timing (profiling only) | — | 32 | n/a |
| **Chunked pixel-stream raster backward** (new) | `--chunked-raster-backward {4,8,16,32}` | 64 = 16, 128 = 8, 192 = 4 | yes (1e-7) |

Android extra keys: `adam_moments=bf16`, `perf_flags=<bitmask, max 255>`.
iOS benchmark app wraps `train_cli`, so flags pass via
`scripts/benchmark_ios.py --extra-arg` (no wiring needed).

Config names used below (Android): base 0, cull 1, tile 2, bf16sr 4,
safe 5 (cull+bf16sr), fast 7 (safe+tile), stride 16, stridetile 18,
faststride 23 (fast+stride), chunk 64, fastchunk 87 (faststride+chunk16);
bf16 for bits 4/5/7/23/87. **PC `fast` differs**: cull+bf16sr+stride2+tile.

## 2. Code changes in this commit

- `RasterBackwardShader(..., chunk_size, max_subgroups)`
  (`libs/cross3dgs/src/gaussian/shaders_raster_backward.cpp`): pixel-stream
  backward variant. Per chunk of CHUNK splats (walked in reverse from the
  workgroup-wide terminal), the splat data is staged in shared memory once,
  each subgroup reduces with `subgroupAdd`, partials go to
  `chunk_partial[(gl_SubgroupID*CHUNK+c)*9+j]`, and after a barrier one
  atomic per splat component is issued (instead of one per subgroup).
  `MAX_SUBGROUPS = min(32, 128 / min_subgroup_size)` (sizing from the device's
  minimum subgroup size; a fixed 32 cost 18 KB shared and was slower on Mali).
  Validated only on the pixel-stream path (`program_setup.cpp` rejects tiled,
  per-splat, stochastic, atomic-free, and non-power-of-two / >32 sizes).
- Removed a redundant gradient clear on the split projection/Adam path
  (`backward_passes.cpp`): the split projection backward overwrites the
  parameter grads with `=`, so they are cleared only with
  `igs_multistep_update`. Adreno `clear_gradients` 10.4 → 2.5 ms.
- Sparse Adam mode 3 on the split path (`shaders_optimizer.cpp`,
  `optimizer_passes.cpp`): SH-rest Adam gated by `rgb_grad` bits, supports
  split (6 vec4) and reordered layouts.
- `GaussianForwardConfig::fenced_per_pass_timing` +
  `GaussianForwardProgram::lastFencedHostTimings()`: forces `executeFenced()`
  (also on Adreno) to get per-pass host timings. Android bit 32 averages the
  last 300 steps into `bench.json` → `fenced_host_pass_timings_ms`.
- Android: chunk bits 64/128, `ChunkSizeFromPerfFlags`, perf_flags max 255.
- `train_cli --chunked-raster-backward N` (+ `bench.json` field).
- Tests: `tests/gpu/test_chunked_backward.cpp` (`Cross3dgs.ChunkedRasterBackward`):
  translucent (173 splats, max tile 108) and opaque (389 splats, max tile 237,
  early termination, >1 per-splat batch) scenes; chunk 0/4/8/16/32 and
  per-splat vs exact gather, rel. err. ~1e-7. `test_cpu_oracle` adds
  pixel_stream_cas and pixel_stream_cas_chunk16 modes.
- Probe candidate `pixel_subgroup_cas_chunk16`
  (`tests/gpu/atomic_free_probe.cpp`, Android
  `probe_mode=conformance_pixel_subgroup_cas_chunk16`): probe-only
  `unsafe_allow_rejected_schedule`, used to re-examine the Qualcomm reject.
- `scripts/perf_survey/`: the scripts that produced every number below.

## 3. Measurement setup

- **PC**: NVIDIA RTX PRO 6000 Blackwell Max-Q, `configs/standard_quality.json`
  desktop, 30k steps, images_4, `scripts/perf_survey/run_sweep.py`.
  Vendor emulation on the PC (same Vulkan code, forced schedule):
  - Mali-emu: `--force-pixel-subgroup-backward --force-cas-scatter-backward`
  - Adreno-emu: `--force-per-splat-backward --force-cas-scatter-backward
    --force-streamed-target --force-fenced-execution
    --force-split-projection-optimizer --force-portable-radix-sort`
  - Runs marked *clean* were taken with the GPU otherwise idle.
- **Android**: `scripts/perf_survey/android_ab.py` → `scripts/benchmark_android.py`.
  bicycle images_4, initialized from `desktop_base.ckpt`: a checkpoint of a
  desktop bicycle run (`cross_3dgs_train --output-checkpoint`), pushed to the
  app's files directory (sha256 `b333370b…0d56`). Fixed density, 1M Gaussians, 3500 steps, 1 round per config, each run
  starts at battery ≤ 31 °C (`COOL_LIMIT_C`). `ms/step` = median step time,
  PSNR = 25 validation views.
  - Adreno: SM8550 (Adreno 740), schedule
    `per_splat.u32_cas.none.per_pass_fenced.streamed.subgroup_independent.split.indirect`
  - Mali: MT6993, schedule
    `pixel_stream_subgroup.u32_cas.none.batched_8.resident.subgroup_dependent.fused.indirect`
    (subgroup 16). Mali `stage_timings_ms` are cumulative GPU timestamps
    of the last step (per pass = difference).

## 4. Results

### 4.1 PC, 7 scenes x 3 seeds (mean), 30k steps

PC `fast` = cull + bf16sr + stride2 + tile. Not all of these runs were
*clean*; use the relative times with care.

| scene | base ms | safe ms | fast ms | base PSNR | safe PSNR | fast PSNR |
|---|---|---|---|---|---|---|
| bicycle | 4.33 | 3.54 | 3.31 | 24.27 | 24.29 | 24.43 |
| bonsai | 6.10 | 5.00 | 3.96 | 31.35 | 31.36 | 31.53 |
| counter | 7.46 | 5.98 | 4.10 | 28.93 | 28.90 | 28.98 |
| garden | 3.98 | 3.30 | 2.79 | 26.55 | 26.52 | 26.57 |
| kitchen | 6.45 | 5.22 | 3.83 | 31.00 | 31.05 | 31.37 |
| room | 6.05 | 4.91 | 3.24 | 31.05 | 31.29 | 31.50 |
| stump | 4.23 | 3.51 | 3.25 | 26.26 | 26.30 | 26.40 |
| **mean** | **5.51** | **4.50 (−18%)** | **3.50 (−37%)** | **28.49** | **28.53** | **28.68** |

On the PC (30k steps) stride2 + tile SSIM does not lose PSNR; on the 3500-step
mobile runs from a checkpoint it does (−0.1 to −0.2 dB, below). Sparse Adam
mode 1 (sp1/`--sparse-adam`) loses ~0.4 dB on bicycle (23.89 vs 24.27) and was
not pursued; mode 2 is neutral; mode 3 is −6% time, PSNR neutral.

### 4.2 Adreno (SM8550), 3500 steps

| config | flags | ms/step | vs base | PSNR |
|---|---|---|---|---|
| base | 0 | 366.3 | — | 22.89 |
| cull | 1 | 319.5 | −13% | 22.92 |
| tile | 2 | 348.1 | −5% | 22.92 |
| bf16sr | 4 | 360.4 | −2% | 22.93 |
| safe | 5 | 306.2 | −16% | 22.91 |
| fast | 7 | 282.1 | −23% | 22.93 |
| stride | 16 | 227.9 | −38% | 22.80 |
| stridetile | 18 | 217.8 | −41% | 22.73 |
| faststride | 23 | 180.2 | −51% | 22.72 |

(`out/android_ab`; the `bf16` row without SR gave 23.46 dB, an unexplained
single-run outlier, not used.) After the redundant-clear removal
(`out/android_ab2`): base 365.7, faststride 172.7 (median; after step 3000:
387.5 → 380.6 and 194.3 → 187.6). faststride + sparse mode 3: 171.2 (no gain).

Fenced per-pass profile, base (ms, sum 414): raster_backward_per_splat 161.5,
tile_raster 41.7, sort downsweeps 4x ≈ 43, adam_sh_rest a+b 42.8,
ssim fwd+bwd 32.2, projection_backward 28.2, clear_gradients 10.3 (→ 2.5),
projection_sh_count 8.8, find_tile_ends 4.9.

### 4.3 Mali (MT6993), 3500 steps

| config | flags | ms/step | vs base | total s | PSNR |
|---|---|---|---|---|---|
| base | 0 | 300.1 | — | 1004 | 22.91 |
| cull | 1 | 291.2 | −3% | 970 | 22.92 |
| tile | 2 | 286.5 | −5% | 958 | 22.93 |
| bf16sr | 4 | 292.6 | −3% | 976 | 22.92 |
| safe | 5 | 251.5 | −16% | 843 | 22.92 |
| fast | 7 | 261.4 | −13% | 874 | 22.91 |
| **chunk (16)** | 64 | **205.7** | **−31%** | 709 | **22.92** |
| stride | 16 | 199.3 | −34% | 674 | 22.79 |
| stridetile | 18 | 196.9 | −34% | 660 | 22.72 |
| faststride | 23 | 180.8 | −40% | 604 | 22.73 |
| **fastchunk** | 87 | **111.3** | **−63%** | **394** | 22.73 |

fast vs safe (261 vs 251) is treated as single-round noise.
Chunk-size screen (600 steps, median after step 300): base 302.7,
chunk16 199.3, chunk8 205.6, chunk4 223.8 → 16 chosen.
Chunk v1 with a fixed `MAX_SUBGROUPS=32` (18 KB shared) was *slower*
(344.0 ms); sizing from `min_subgroup_size` fixed it.

Last-step breakdown of fastchunk (perf_flags 119, ms, approximate):
projection_backward_adam_fused ≈ 40, raster_l1_backward ≈ 34,
tile_ssim_loss ≈ 25, tile_raster ≈ 12, projection ≈ 9,
sort + find_tile_ends + scan ≈ 11. With sparse mode 3 (perf_flags 127):
Adam pass ≈ 36.5, step 111.0 vs 108.9 ms, PSNR 22.73 vs 22.71 → no gain.

### 4.4 PC chunk16 by backward type (bicycle, clean)

| configuration | ms/step | raster backward ms | PSNR |
|---|---|---|---|
| NVIDIA default (tiled_8x8, native atomics) | 4.32 | 1.52 | 24.27 |
| pixel-stream + native atomics | 5.56 | 2.69 | 24.27 |
| pixel-stream + native atomics + chunk16 | 6.54 | 3.61 | 24.29 |
| Mali-emu (pixel-stream + CAS) | 12.59 | 10.36 | 24.31 |
| Mali-emu + chunk16 | 7.58 (−40%) | 4.85 (−53%) | 24.32 |

## 5. Negative results (reverted or not adopted)

- **Per-splat tile-terminal skip (Adreno).** Start the per-splat reverse walk
  at the tile-wide max `contributors` (exact; passes the opaque-scene test).
  On Adreno the pass got *slower*: 161.5 → 182.9 ms (+13%), base 365.7 → 388.5.
  Likely few splats are skippable and the shared-memory loop bound made the
  loop non-uniform for the compiler. Reverted (`out/adreno_skip`).
- **Chunked pixel-stream CAS on Adreno.** Conformance probe
  `conformance_pixel_subgroup_cas_chunk16` passes on PC but on Adreno
  completes with ~half of each gradient lost (e.g. −0.0202 vs −0.0103).
  A variant using `subgroupMin(gl_LocalInvocationIndex)` slots instead of
  `gl_SubgroupID`/`gl_NumSubgroups` (zeroed slots, sum all) **hung the GPU**
  (>10 min, no progress). Consistent with `HC-ATOMIC-SCATTER-QCOM-01`
  (pixel/subgroup scatter unreliable on 0x5143); the gl_SubgroupID version was
  kept (it is what Mali was measured with). Adreno stays on per-splat CAS.
- **chunk16 on NVIDIA**: +18% vs pixel-stream native, +51% vs tiled default.
- **Sparse Adam** mode 3: negligible on Adreno (186.2 vs 187.6) and Mali;
  mode 1 loses ~0.4 dB on PC.
- **Full depth sort** (`--full-depth-sort`): PC 4.41 vs 4.37 ms. On Adreno
  the pair sort would drop 4 → ~2 radix passes (≈ −20 ms) but adds a 1M-key
  depth sort (≈ +15 ms); not pursued.
- **Fused sort keys (D)**: targets ≈ 9 ms of 414 on Adreno (≤ 1%), deferred.

## 6. Applicability summary

| change | NVIDIA / desktop | Adreno | Mali | notes |
|---|---|---|---|---|
| exact tile cull | −8% | −13% | −3% | exact |
| bf16sr moments | −9% | −2% | −3% | |
| safe (cull+bf16sr) | −18% | −16% | −16% | quality-neutral on all |
| tile SSIM | −7% | −5% | −5% | loss change |
| pixel stride 2 | −7% | −38% | −34% | −0.1..−0.2 dB at 3500 mobile steps |
| chunk16 backward | worse | unusable (fails / hangs) | **−31%** | exact; pixel-stream CAS devices only |
| split-path clear removal | n/a | −7 ms | n/a | exact, unconditional |
| sparse Adam mode 3 | −6% | ~0 | ~0 | |

Apple GPU and the other paper devices are unmeasured.

## 7. Open items

1. Remaining Mali cost after fastchunk: fused projection backward + Adam
   (≈ 40 ms) and tile SSIM (≈ 25 ms). Adreno: per-splat backward (≈ 39%).
2. Apple GPUs use the pixel-stream backward with native atomics, which the
   chunked backward does not cover; `quality` gains only 2–4% there.

## 8. Follow-up 2026-12-02 (catalog integration, cull exactness)

- `pixel_stream_chunked` (+ `u32_cas`, + `native_atomic`) added to the
  candidate catalog as gradient methods 9–10, ranked last in every vendor
  order, so the policy never selects them before adoption; a chunk request
  now selects its tuple through the ledger. New rule
  `HC-SUBGROUP-CHUNKED-01` (min subgroup ≥ 4, partial buffer within shared
  memory); `HC-ATOMIC-SCATTER-QCOM-01` carries the Adreno witness
  `adreno_chunked_scatter_conformance`. 320 candidates, schema v3,
  catalog sha `0dbad813…` (paper: `b2c73066…`). `schedule_ir` records
  `backward_chunk_size`.
- Adreno740 300-step smoke after the change: default schedule unchanged
  (`per_splat.u32_cas.none.per_pass_fenced.streamed.subgroup_independent.split.indirect`);
  `perf_flags=64` fails closed.
- `Cross3dgs.ExactTileCull`: with and without the cull, the rendered image is
  bit-identical and gradients agree to ≤ 2.7e-6 (summation order) while
  pairs drop 18–21%. The cull is therefore a lowering, not an operating
  point.

### 8.1 Speed modes (2026-12-03, `cross3dgs/speed_mode.h`)

`--speed-mode` / `speed_mode` extra: quality (cull + chunk where the ledger
picked pixel-stream + u32 CAS and accepts the chunked tuple), normal
(+ bf16sr + sparse 3), fast (+ tile SSIM + stride 2).
- PC selection check (300 steps, schedule selection only): NVIDIA quality →
  tiled_8x8, cull on, no chunk; pixel-stream + native atomics → no chunk
  (by design); Mali-emu (pixel-stream + CAS) quality →
  `pixel_stream_chunked.u32_cas…`, chunk 16; fast → all options on.
  ctest 11/11.
- Adreno740, 300 steps from `desktop_base.ckpt` (single run each):
  off (camera-ready behavior, since removed) 362.8 ms / 21.590 dB; quality 315.6 (−13.0%) / 21.599;
  normal 299.5 (−17.4%) / 21.605; fast 170.8 (−52.9%) / 21.256 (−0.33 dB at
  300 steps; −0.17 dB at 3500 in section 4.2). Schedule unchanged
  (per-splat; no chunk on Qualcomm), as intended.
