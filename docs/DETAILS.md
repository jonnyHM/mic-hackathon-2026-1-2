# PASS (Predict-And-Scan SICM): scan where it moves, uncertainty-driven sparse scanning for live-cell SICM

ML for Microscopy Hackathon 3 (2026), challenge **1.2 Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction**. The official challenge board numbers it 1.2; the vendored starter kit (`starter_kit/PROBLEM.md`, `README.md`) calls it 1.3.
Full technical details (the short overview is the top-level README.md). `CLAUDE.md` has the full project context for a person or an AI picking it up.

**Result in one sentence.** On held-out live-cell SICM time series, our method decides which pixels to measure in the next frame from a calibrated uncertainty map. At the quality bar of the challenge author's published method (Ayar et al. 2025), it cuts frame time by **77-79 %** once travel time and a raster-like scan path are charged, against **20 %** for their approach (random line skipping + partial-convolution U-Net) re-implemented on our data. On an 8-min frame that is about 1.8 min instead of 6.4 min.
- The 77-79 % depends on one assumed parameter, the lateral travel time τ (assumed: 0.05 hop periods per pixel). Across a 2x range (τ = 0.02-0.1) the saving is 71-85 %. Pixel counts alone, ignoring travel, give 88-89 %.
- A lines-only variant for raster instruments saves 45-53 %.
- Sources: `results/replicate_ayar_time/summary.csv`, `results/replicate_ayar/summary.csv`. Timing figures are from the challenge author (personal communication, see section A2).

![Scan time saved vs travel cost](../figures/replicate_ayar_time.png)

## Contents
1. [Challenge and data](#challenge-and-data)
2. [Method](#method)
3. [Results](#results)
4. [What was tried and rejected](#what-was-tried-and-rejected)
5. [Caveats](#caveats)
6. [Related work](#related-work)
7. [How to run and reproduce](#how-to-run-and-reproduce)
8. [Repo layout](#repo-layout)
9. [Open next steps](#open-next-steps)

## Challenge and data
- **Task** (upstream: [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), folder `1. Data Analysis & Reconstruction`, problem 1.2): fill missing scan lines or regions in scanning-probe images, give a per-pixel uncertainty, and predict which lines can be skipped in the next frame. The official mask generator `scar.py` and scorer `evaluate.py` are vendored in `starter_kit/` (MIT licence, upstream commit `bd3e3f7`).
- **Data**: `Images.zip` (44 MB, as provided to participants; not in this repository because no licence is stated for it: put it at `data/Images.zip`). It holds 590 SICM (scanning ion-conductance microscopy) height maps of live cells, 200x300 or 256x256 px. No STEM data is included. Each file is min-max scaled on its own, so consecutive frames differ by an offset and a scale. `src/data.py` matches them back up with `affine_match` in `src/fusion.py`.
- **Sequences**: `src/data.py:index_dataset()` groups the files into 20 time sequences in 5 families. The main ones:
  - `sicm2020` png: 43, 21, 270 and 57 frames, 8.3 min apart;
  - `gwy3`: 80 frames;
  - `gwy2`: 27 frames;
  - `gwyp`: 46 frames;
  - `sicm2022` tif: mostly short sequences.
- **Splits** (whole sequences, no frame leakage):
  - test: `sicm2020_s3`, `gwyp_s0`, `gwy2_s0`;
  - calibration: `sicm2020_s1`;
  - train: the rest.
- **Second test set** ("held-out 2022"): `sicm2022_s0`, `_s6`, `_s7`, `_s8`. For it the whole `sicm2022` family is removed from training, which simulates an unseen recording session.

SICM physics in one paragraph: a glass nanopipette filled with electrolyte approaches the sample. The ion current drops when the tip is about one pipette radius from the surface, and that drop gives the height without touching the soft cell. In hopping mode ([Novak et al., Nat. Methods 6, 279 (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2702483)), every pixel is a separate approach-retract cycle. The paper states that the order of imaging pixels is not pre-determined. That freedom is what lets us measure scattered pixels instead of whole lines.

## Method
A sequential loop simulates a live microscope. Frame 0 is fully scanned. Every later frame measures only a budget of pixels or rows and is reconstructed with the **previous reconstruction** as its prior. It never sees a clean previous frame.

1. **Prior from the previous frame (Kalman-style predict step).** The previous reconstruction is first affine-matched to the current measurements. A drift-variance model `v = w0 + w1 |grad f|^2 + sigma^2` (`src/scan_planning.py:fit_drift_model`), fitted on training pairs, predicts where the image is likely to change. In words: v is the expected squared change of a pixel's height between frames; w0 is a change everywhere (the whole cell rising or sinking); w1 |grad f|^2 is the change caused by sideways motion, large where the surface is steep (cell edges), because a small shift there moves the height a lot; sigma^2 is measurement noise. Pixels with large v are measured first.
2. **Fusion filler** (`src/fusion.py:FusionModel`) combines two fills by inverse variance:
   - a spatial fill: biharmonic, column interpolation, or Delaunay linear for scattered pixels;
   - a temporal fill: the matched previous frame plus the measured change, interpolated into the gaps.
3. **Calibrated uncertainty** (`src/inpaint.py:DistanceConformal`): split conformal prediction, Mondrian-binned by distance to the nearest measured pixel, fitted on the calibration sequence. It targets 90 % coverage.
4. **Staged foveated sampling** (`scripts/run_foveated.py:staged`). The pixel budget is spent in stages of 40/20/20/20 %:
   - stage 1 is a sparse regular grid plus pixels drawn in proportion to the predicted drift variance;
   - after each stage the frame is reconstructed, and the next stage's pixels are drawn in proportion to the new posterior uncertainty.

   A "waterfall" term computes the sampling density on the frame extrapolated from the last two reconstructions, `prev + (prev - prev2)`.
5. **Learned sampling policy** (`src/policy.py:LearnedPolicy`, in the style of SLADS, [Godaliyadda et al., arXiv:1703.04653](https://arxiv.org/abs/1703.04653)). A HistGradientBoosting regressor predicts log Gaussian-smoothed |error| from 6 per-pixel features (σ, drift variance, gradient, change, distance to nearest sample, etc.). It is trained on training sequences only and replaces σ as the sampling score in stages 2-4.
6. **Error budget** (`scripts/run_scan_planning.py`): keep adding the highest-variance rows until the calibrated model predicts that at most 10 % of pixels exceed a height tolerance.
7. **Line-only variant for raster instruments** (`staged_rows`): the same staging, but whole rows are chosen.

## Results
All numbers below come from the CSVs named; assumptions are stated where used. PSNR uses data range 1 on per-file [0, 1] images, so it is not comparable in absolute value to published SICM numbers.

### A. Head-to-head under the paper's protocol (`scripts/replicate_ayar.py`, `scripts/analyse_ayar.py`)
- Setup: random-line masking 10-90 %, whole-image PSNR, 8 frames per sequence.
- Quality bar: their approach's PSNR at its first break-point, found by a 3-segment piecewise fit. The break-point falls at 20 % masking, which gives 46.0 dB on the 2020 test set and 40.9 dB on held-out 2022.

| Scan time saved at that bar | 2020 test | held-out 2022 | PSNR at 30 % skipped (2020 / 2022) | PSNR at 63 % skipped |
|---|---|---|---|---|
| Their approach: random lines + U-Net (our re-implementation) | 20 % | 20 % | 44.2 / 38.4 dB | 38.8 / 33.8 dB |
| Random lines + our fusion filler | 22 % | 24 % | 44.1 / 39.3 | 38.8 / 34.1 |
| Ours, lines only (staged rows) | 45 % | 53 % | 50.9 / 46.9 | 42.2 / 38.5 |
| **Ours: staged foveated + waterfall + learned policy** | **88 %** | **89 %** | **67.4 / 57.8** | **57.8 / 50.5** |

If the bar is set at their PSNR at 30 % or 63 % masking instead, ours stays above it over the whole sweep, so its saving is ≥90 %, the end of the sweep. Lines-only saves 52-81 %. Computed from `results/replicate_ayar/*.csv`.

### A2. With scan-path constraint and travel time (`src/scan_time.py`, `scripts/replicate_ayar_time.py`, `scripts/analyse_ayar_time.py`)
The challenge author's email reply (personal communication, Dec 2026) gave the timing figures and one warning:
- "Generally 5-20 min per frame";
- "Hopping rate can be between 50 to 120 Hz meaning in each second we have average 66 hops";
- "2 ms delay between pipette going back up";
- "8 minutes is a reasonable time per frame";
- "Technically in SICM arbitrary scan is possible but then it comes to mechanical-induced problems such as non-linearity of the scanners which can cause problem of distortion."

**Model.**
- Each hop costs 1/66 s + 2 ms. A full 200x300 raster then takes 17.2 min and a 256x256 raster 18.7 min, inside the stated range.
- The pixels of each stage are visited in **sparse-raster order**: serpentine over the rows that hold samples. The fast axis therefore moves monotonically as in a normal raster scan, with no arbitrary jumps. We expect non-linearity then to behave as in a raster scan, but this is untested.
- Moving the retracted pipette costs τ hop periods per pixel beyond a neighbour step. τ was not given, so it is an assumption; 0.05 is used, and 0-0.2 is reported.

**Variants of ours** (8 frames per sequence, masking 50-95 %):
- 4 stages of single pixels;
- 4 stages of horizontal runs of 4;
- 2 stages of runs of 8;
- 1 pass.

| Scan time saved at their quality bar | 2020 test | held-out 2022 |
|---|---|---|
| Their approach / fusion filler (random lines) | 20 % / 22 % | 20 % / 24 % |
| Ours, lines only | 45 % | 53 % |
| Ours, best variant, τ = 0 (travel ignored) | 88 % (4 stages) | 89 % (4 stages) |
| Ours, best variant, τ = 0.02 | 84 % | 85 % |
| **Ours, best variant, τ = 0.05 (assumed)** | **77 %** (4 stages) | **79 %** (runs of 4) |
| Ours, best variant, τ = 0.1 | 71 % (2 stages, runs of 8) | 72 % (2 stages, runs of 8) |
| Ours, best variant, τ = 0.2 | 60 % | 61 % |

Break-even τ (`results/replicate_ayar_time/break_even.csv`):
- ours beats lines-only for τ < 0.28-0.33;
- ours beats their approach for τ < 0.67-0.70.

At large τ, fewer stages and longer runs win because they travel less. Each variant was run once at masking ≥ 50 %. The τ = 0 result reproduces the first sweep: 88 / 89 % vs 88 / 89 %.

### A3. Scanner distortion stress test (`scripts/replicate_ayar_distortion.py`, `scripts/analyse_ayar_distortion.py`)
The author warned that a non-raster order can distort the image through scanner non-linearity. This test measures each sampled pixel at a displaced tip position, using bilinear values from the recorded frame. Two error types are modelled:
- **kK**, overshoot after a jump: the error is K px per px jumped.
- **sS**, an offset of each later pass: random, with std S px.

Both K and S are assumed values; the author gave none. Settings: 6 frames per sequence, τ = 0.05, the same quality bar as section A. The line methods are left undistorted, which favours them.

| Scan time saved, best variant | 2020 test | held-out 2022 |
|---|---|---|
| no distortion | 78 % | 80 % |
| overshoot 0.01 / 0.03 px per px | 76 % / 73 % | 78 % / 75 % |
| overshoot 0.1 px per px (1 px after a 10 px jump) | 60 % | 55 % |
| pass offset 0.25 / 0.5 px | 74 % / 67 % | 78 % / 67 % |
| pass offset 1 px | bar not reached at 60 % masking (< 54 %) | same (< 53 %) |
| lines only (undistorted) / their approach | 45 % / 20 % | 53 % / 20 % |

- The 2-stage variant with runs of 8 is the most robust, because it makes fewer jumps and fewer passes.
- The method tolerates overshoot up to about 0.1 px per px jumped.
- It is sensitive to misregistration between passes. Above about 0.5 px of offset, lines-only is the safer choice.
- Fix not yet implemented: re-measure a few stage-1 pixels in each later pass and register the pass on them.

**Hop rate 50-120 Hz** (`scripts/analyse_hop_rate.py`, `results/replicate_ayar_distortion/hop_rate.csv`). The table above uses the 66 Hz average. Here the hop rate f varies over the author's range: t_hop = 1/f + 2 ms. The travel time per pixel stays fixed at an assumed 0.86 ms (τ = 0.05 at 66 Hz); at 120 Hz that is τ = 0.083. A full 256x256 raster then takes 23 / 18 / 11 min at 50 / 66 / 120 Hz. Share of the scan time needed at the quality bar, best variant, 2020 / 2022:

| distortion | 50 Hz | 66 Hz | 120 Hz |
|---|---|---|---|
| none | 20 / 18 % | 22 / 20 % | 28 / 24 % |
| overshoot 0.03 px per px | 25 / 23 % | 27 / 25 % | 30 / 28 % |
| pass offset 0.25 px | 24 / 21 % | 26 / 22 % | 29 / 26 % |
| pass offset 0.5 px | 31 / 32 % | 33 / 33 % | 36 / 37 % |
| overshoot 0.1 px per px | 39 / 44 % | 40 / 45 % | 44 / 50 % |
| pass offset 1 px | bar not reached | bar not reached | bar not reached |
| lines only / their approach | 55 / 47 % and 80 % | 55 / 47 % and 80 % | 56 / 47 % and 80 % |

With half or double the travel time, moderate distortion (overshoot 0.03 or offset 0.25 px) needs 17-40 % of the scan time.

### A4. Other quality measures: SSIM and correlation (`scripts/analyse_ayar_metrics.py`)
The challenge asks for MSE, PSNR, SSIM and correlation. Section A2 sets the quality bar by PSNR, as the paper does (MSE gives the same bar, since PSNR is a monotonic function of MSE). Here the bar is set separately for each measure: the mean value of their approach at 20 % masking. Travel τ = 0.05 (assumed). Source: `results/replicate_ayar_time/metrics.csv`.

| Scan time saved at the bar (2020 / 2022) | PSNR | Pearson correlation | SSIM |
|---|---|---|---|
| bar (their approach at 20 % masking) | 46.0 / 40.9 dB | 0.9986 / 0.9891 | 0.9948 / 0.9910 |
| their approach: random lines + U-Net | 20 / 20 % | 20 / 32 % | 20 / 20 % |
| ours, lines only | 45 / 53 % | 50 / 32 % | 33 / 32 % |
| ours, 4-stage pixels | **77 / 79 %** | **80 / 85 %** | **57 / 38 %** |
| ours, 2 stages, runs of 8 | 76 / 78 % | 78 / 85 % | 56 % / below 50 % masking (not swept) |

- Correlation confirms the PSNR result.
- SSIM gives a smaller saving. Their SSIM at 20 % masking is already 0.991-0.995, so the bar is close to 1. SSIM is sensitive to fine pixel-level texture, which interpolation between sparse pixels smooths.
- At every masking level from 10 to 90 %, ours has a higher mean SSIM than their approach (`results/replicate_ayar/<set>.csv`). For example, at 50 % masking on the 2022 session the SSIM is 0.992 vs 0.973.
- Their Pearson value on 2022 is not monotonic in masking, so its own crossing is at 32 %, not 20 %.

### B. Sequential sparse scanning, whole-frame PSNR at 10 % / 25 % of pixels
Source: 2020 test set, 3 sequences x 28 frames (`results/foveated`, `stage_sweep`, `learned`, `rows_only`, `rows_dense`).

| Strategy | 10 % | 25 % |
|---|---|---|
| Regular rows (line skipping) | 35.0 | 38.3 |
| Staged rows (line-only instruments) | 35.8 | 40.2 |
| Uniform pixel grid | 38.2 | 40.0 |
| Foveated, single pass | 40.4 | 43.2 |
| Two-stage foveated | 42.2 | 46.1 |
| Four-stage + waterfall | 42.4 | 47.2 |
| **Four-stage + waterfall + learned policy** | **43.6** | **50.2** |

- Regular rows need 37 / 50 / 70 % of rows to reach 40.4 / 41.7 / 45.3 dB (`rows_dense`). So our 10 % of pixels matches line skipping at roughly 61 % of lines (by interpolation).
- 90 % coverage of the conformal σ on these runs: 0.89-0.94.
- The learned policy beats the rule-based (σ) policy on 95 % of frames.

### C. Held-out recording session (`results/heldout_2022`, 4 sequences, 26 frames, `sicm2022` removed from training)
| Strategy | 10 % | 25 % |
|---|---|---|
| Regular rows | 30.0 | 32.8 |
| Foveated | 35.3 | 38.2 |
| Four-stage + waterfall | 37.6 | 42.7 |
| **+ learned policy** | **39.8** | **45.8** |

- Ours beats line skipping on 100 % of frames.
- Coverage_90 is 0.85-0.92.

### D. Inpainting benchmark with the official `evaluate.py` (`results/baselines/summary.csv`)
24 test frames x 7 damage types; PSNR on missing pixels, in dB.

| damage | biharmonic | U-Net (re-impl.) | fusion | fusion + U-Net | fusion coverage_90 |
|---|---|---|---|---|---|
| random rows 25 % | 37.9 | 38.0 | **38.4** | 38.3 | 0.94 |
| random rows 50 % | 37.7 | 37.7 | **38.1** | 37.6 | 0.93 |
| random rows 75 % | 34.7 | 34.6 | **35.7** | 35.5 | 0.90 |
| regular rows 50 % | 37.6 | 37.5 | 38.6 | **38.8** | 0.94 |
| regular rows 75 % | 37.2 | 37.7 | **38.2** | 37.8 | 0.93 |
| pixel runs | **40.9** | 39.5 | 40.7 | 40.0 | 0.94 |
| lakes | 31.9 | 31.7 | **32.7** | 32.5 | 0.87 |

**Other measures, mean over the 7 damage types** (`results/baselines/all_images.csv`):

| method | PSNR (dB) | SSIM | Pearson | gradient correlation | spectrum error |
|---|---|---|---|---|---|
| biharmonic | 36.8 | 0.961 | 0.973 | 0.725 | 0.169 |
| U-Net (re-impl.) | 36.7 | 0.962 | 0.972 | 0.718 | 0.170 |
| fusion | **37.5** | 0.962 | **0.977** | **0.789** | 0.121 |
| fusion + U-Net | 37.2 | 0.957 | 0.976 | 0.789 | **0.096** |

SSIM is close to equal between fusion and biharmonic (fusion higher on 3 of 7 types). Gradient correlation and spectrum error are the starter kit's texture measures. They are our evidence for **physical plausibility** (realistic SPM texture, as the scoring asks): fusion keeps more of the true high-frequency texture than biharmonic fill on all 7 types.

**The kit's other damage families** (`results/baselines_extra/summary.csv`, same 24 frames, scar.py default settings). The mask tool has 12 methods; `from_file` takes a user mask, so 11 are random families. Sections above cover random rows, regular rows, pixel runs and lakes. Here are the other 7:

| damage | missing | biharmonic | U-Net | fusion | fusion coverage_90 |
|---|---|---|---|---|---|
| cut (aborted scan, 20 %) | 0.20 | 30.0 | 27.0 | **31.9** | 0.89 |
| lines (scratches) | 0.31 | 38.5 | 38.4 | **38.6** | 0.90 |
| blobs (dust) | 0.18 | **38.4** | 36.5 | 37.8 | 0.90 |
| random columns 25 % | 0.25 | 41.2 | 29.6 | **41.6** | 0.94 |
| regular columns 50 % | 0.50 | 40.2 | 26.6 | **41.1** | 0.94 |
| Fibonacci line groups | 0.16 | **43.2** | 40.0 | 41.4 | 0.90 |
| geometric line groups | 0.15 | **45.4** | 42.1 | 43.1 | 0.91 |

- Over all 14 damage settings, fusion beats biharmonic in PSNR and in correlation on 10, and has a lower spectrum error on all 14.
- Fusion loses on dust blobs and on wide Fibonacci or geometric line groups. There, the temporal prior seems to add error that a smooth in-frame fill avoids. We have not investigated further.
- The U-Net was trained on row masks only and fails on column masks (26-30 dB).
- No STEM images are in the provided data, so STEM masks and lattice-preserving fills were not tested.

- The previous frame alone scores about 28.6 dB. Its σ tracks the error better than biharmonic's σ: Pearson about 0.75 vs 0.4.
- Conclusion: the filler alone gives at most about 1 dB. The large gains come from choosing *where* to measure.

### E. Guided rows and error budget (`results/scan_planning`)
- At 25 % of rows: guided 38.7 dB, regular 37.0 dB, random 35.4 dB.
- Error budget: tolerances of 1 / 2 / 5 % of the height range need 39 / 26 / 10 % of rows.
- The realised fraction of pixels over tolerance is 3.5-4.7 % against a 10 % target, so the budget is conservative.

## What was tried and rejected
Each item has code and a CSV.
- **Motion compensation of the prior** (rigid phase-correlation shift, block matching, optical flow; `src/fusion.py`): lowered accuracy on row dropouts.
- **Audio-style gap filling along scan lines** (`src/ar_fill.py`, `scripts/run_audio_fill.py`): on pixel runs, Burg AR scored 31.8 dB and least-squares AR 37.0 dB, against 40.4 dB for column interpolation. Blending gave no gain.
- **Tighter error budget**: no per-frame slack to remove.
- **Scan trajectories**:
  - spiral: 34.1 / 38.7 dB;
  - Lissajous: 30.8 / 37.8 dB, worse than rows;
  - contour-following: 39.5 / 43.9 dB, about equal to foveated (`results/patterns`).
- **Analogies** (`scripts/run_analogies.py`, `results/analogies`; change vs single-pass foveated at 10 / 25 %):
  - "pool" (substrate plane fit): -1.0 / -1.4 dB;
  - "coffee" (revisit stale pixels): -0.9 / -0.6 dB;
  - "puzzle" (block matching): no gain;
  - "titration" (adaptive error-budget step): about 4 % fewer rows;
  - "waterfall": +0.06 / +0.27 dB, kept;
  - "house" (staged scan): +1.8 / +3.9 dB, kept.
- **Stage sizes**: changes are below 1 dB (`results/stage_sweep`).

## Caveats
- **Scan order.** Distortion is stress-tested in section A3. The challenge author confirmed that arbitrary order is technically possible in SICM, but that scanner non-linearity can distort the image. We restrict each pass to sparse-raster order. Repeated passes (one per stage) could add slow-axis hysteresis; this is untested on an instrument. On raster-only instruments, use the lines-only variant (45-53 % saved).
- **Travel time** is modelled (section A2), but the lateral speed τ is an assumption. Results are given for τ = 0-0.2, together with the break-even values.
- **Reduced U-Net.** Ayar et al. released no code. Our partial-conv U-Net has 16..128 channels instead of 64..512 and was trained for 35 CPU-minutes (3148 steps, loss still falling), so their real model may be stronger. A full-width GPU run is set up in `notebooks/colab_train_unet.ipynb` but has not been run.
- **Not replicated**: their fixed-cell data, their weights, their normalisation, and their visual "acceptable image" criterion. Our dB values are on per-file [0, 1] images.
- **Our method uses temporal information** (the previous frame). The paper reconstructs frame by frame. That is part of the contribution, but it means the comparison is not same-input.
- Replication sweep: 8 frames per sequence (CPU time).

## Related work
- Ayar et al., *Small Methods* 9(12) e01080 (2025), [PMC12716206](https://pmc.ncbi.nlm.nih.gov/articles/PMC12716206/): SICM partial scans with a partial-convolution U-Net, frame by frame. They report a 30-63 % scan-time reduction: first break-point at 36 % of lines skipped, acceptable quality up to 63 %, live-cell demonstration at 30 %. This is the challenge author's own paper.
- Novak et al., *Nat. Methods* 6, 279 (2009), [PMC2702483](https://pmc.ncbi.nlm.nih.gov/articles/PMC2702483): hopping-mode SICM.
- Jinschek et al., *Microsc. Microanal.* 30(S1) (2024), [ozae044.1025](https://academic.oup.com/mam/article/30/Supplement_1/ozae044.1025/7720310): STEM subsampling masks from the previous frame's reconstruction.
- Reddy & Kalinin, [arXiv 2609.10638](https://arxiv.org/abs/2609.10638): Kalman filtering with calibrated uncertainty along SPM scan lines (single images, raster).
- Challenge author, personal communication (email, Dec 2026): frame time, hop rate, retract delay, arbitrary scan order.
- Godaliyadda et al., SLADS, [arXiv:1703.04653](https://arxiv.org/abs/1703.04653): supervised learning for dynamic sampling.
- Kelley et al., [arXiv:2004.11817](https://arxiv.org/abs/2004.11817) (2020): sparse spiral PFM scans reconstructed by compressed sensing and GPs.

- Rajani, Seghizzi, Lai, Buchta, Draelos, *Biomed. Opt. Express* 16, 186 (2025), doi 10.1364/boe.545165 ([record](https://scholars.duke.edu/publication/1680906)): dynamics-aware predictive adaptive scanning OCT. A model forecasts the next frame and a kinodynamic planner chooses a travel-aware scan path. **This is the closest prior art.**
- Draelos et al., *Optica* 9, 1276 (2022), [doi 10.1364/optica.472562](https://doi.org/10.1364/optica.472562): scene-reactive point-scan trajectories in OCT.
- Wang et al., *Rev. Sci. Instrum.* 89, 113709 (2018), doi 10.1063/1.5048656 ([PubMed](https://www.pubmed.gov/30053717/)): hopping SICM with low-discrepancy sparse sampling and compressed sensing, for single images.
- Ye et al., [arXiv 2310.16102](https://arxiv.org/abs/2310.16102): uncertainty-driven acquisition with conformal risk control, on static samples.

**What is new here (narrowed claim).** Predictive, travel-aware adaptive scanning exists in OCT, and sparse hopping SICM exists for single images. To our knowledge, this is the first combination for time-lapse SICM of four parts:
- a temporal prior;
- staged pixel selection, driven by uncertainty and by a learned policy;
- conformal-calibrated per-pixel error bars with an error-budget stopping rule;
- a scan-time model from the instrument's hop rate.

## How to run and reproduce
Python >= 3.12. All runs were done on a CPU (no GPU needed).
```bash
git clone https://github.com/jonnyHM/mic-hackathon-2026-1-2.git && cd mic-hackathon-2026-1-2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "from src.data import unzip_images; unzip_images('data/Images.zip')"   # data/Images.zip -> data/Images/
```
Then run the result you want. Trained models are committed, so nothing has to be retrained: `results/unet/unet.pt` (U-Net) and `models/ayar_<set>.pkl` (drift model, fusion calibrations and learned policy, loaded by `scripts/replicate_ayar.py:setup`; delete a file to retrain it in about 1 min).

| Result | Command | Output | CPU time (approx., laptop) |
|---|---|---|---|
| D. official benchmark | `python scripts/run_baselines.py` | `results/baselines/summary.csv` | ~3 min (+U-Net if `results/unet/unet.pt`) |
| D. other damage families | `python scripts/run_baselines.py --damages cut lines blobs random_cols regular_cols fibonacci geometric --out results/baselines_extra` | `results/baselines_extra/summary.csv` | ~6 min |
| A3. hop-rate table | `python scripts/analyse_hop_rate.py` (after the distortion sweep) | `results/replicate_ayar_distortion/hop_rate.csv` | seconds |
| A4. SSIM / correlation | `python scripts/analyse_ayar_metrics.py` (after A and A2) | `results/replicate_ayar_time/metrics.csv` | seconds |
| U-Net training | `python scripts/train_unet.py --device cpu` (or the Colab notebook) | `results/unet/unet.pt` | 35 min (reduced) |
| E. guided rows + error budget | `python scripts/run_scan_planning.py` | `results/scan_planning/` | ~10 min |
| B. foveated / staged / rows | `python scripts/run_foveated.py --strategies rows_regular pixels_foveated pixels_two_stage pixels_four_stage --out results/foveated` | `foveated.csv` | ~20 min |
| B. learned policy | `python scripts/run_foveated.py --strategies pixels_stages_0.4-0.2-0.2-0.2_wf_learned --out results/learned` | | ~30 min |
| B. line-only | `--strategies rows_regular rows_guided rows_staged --out results/rows_only`; dense: `--budgets 0.37 0.5 0.7 --strategies rows_regular --out results/rows_dense` | | |
| C. held-out 2022 | `python scripts/run_foveated.py --test-seqs sicm2022_s0 sicm2022_s6 sicm2022_s7 sicm2022_s8 --strategies rows_regular pixels_foveated pixels_stages_0.4-0.2-0.2-0.2_wf pixels_stages_0.4-0.2-0.2-0.2_wf_learned --out results/heldout_2022` | | ~30 min |
| A. paper protocol | `python scripts/replicate_ayar.py --set test2020 --max-frames 8`, same with `--set heldout2022`, then `python scripts/analyse_ayar.py` | `results/replicate_ayar/`, `figures/replicate_ayar.png` | ~45 min each |
| A2. with travel time | `python scripts/replicate_ayar_time.py --set test2020` (and `--set heldout2022`), then `python scripts/analyse_ayar_time.py` | `results/replicate_ayar_time/`, `figures/replicate_ayar_time.png` | ~70-100 min each |
| Analogies, patterns | `python scripts/run_analogies.py`; `run_foveated.py --strategies pixels_spiral pixels_lissajous pixels_contour` | | |
| Audio-style filling | `python scripts/run_audio_fill.py` | | |
| Figures, demo | `scripts/make_headline_figure.py`, `scripts/make_demo_data.py` | `figures/`, `demo/data.json` | |

Strategy names are parsed in `scripts/run_foveated.py`. `pixels_stages_<f1>-<f2>-...[_wf][_learned]` sets the stage fractions, `_wf` turns on the waterfall term and `_learned` turns on the policy.

Notebooks: `notebooks/01_data.ipynb` (data), `02_baseline.ipynb` (baselines), `03_method.ipynb` (fusion, scan planning) and `colab_train_unet.ipynb` (GPU U-Net). Open on Colab with `https://colab.research.google.com/github/jonnyHM/mic-hackathon-2026-1-2/blob/main/notebooks/<name>.ipynb`; the first cell clones the repo.

**Demo**: `demo/index.html` is a self-contained page that replays line skipping vs the staged foveated scan on held-out `gwy2_s0`, with `demo/data.json`. The data file holds frames of the dataset, so it is not in this repository: build it with `python scripts/make_demo_data.py --seq gwy2_s0 --frames 12` after unpacking `Images.zip`, then open the page in a browser. It shows the four-stage version *without* the learned policy.
**Video**: `video/explainer_scan_where_it_moves.mp4` (110 s) with narration in `video/narration.md`. It is rendered in code by `video/src/` (see `video/README.md`).

## Repo layout
```
src/          data.py (index, sequences, splits), inpaint.py (fillers, conformal), fusion.py (FusionModel),
              scan_planning.py (drift model, row selection), policy.py (learned policy), unet.py (partial-conv U-Net),
              ar_fill.py (audio-style, rejected), plotting.py, loading.py/models.py (generic starter helpers)
scripts/      experiments (run_*.py, replicate_ayar.py, analyse_ayar.py), train_unet.py, figure/demo builders,
              make_notebooks.py (regenerates 01-03 notebooks: OVERWRITES them)
results/      CSVs of every experiment (arrays git-ignored), unet/unet.pt (reduced U-Net weights)
models/       ayar_<set>.pkl: trained drift model, fusion calibrations, learned policy (pickle)
figures/      png + pdf figures
starter_kit/  official scar.py + evaluate.py (MIT, vendored)
data/         put the challenge Images.zip here (not included); Images/ is unpacked here and git-ignored
demo/         interactive replay page
video/        explainer video, narration, renderer
CLAUDE.md     full project context for resuming (people or AI)
```

## AI use
Claude (Anthropic) assisted with coding and refined the texts.

## Open next steps
1. Measure τ (lateral move time of the retracted pipette per pixel) on a real instrument, and test sparse-raster passes for distortion.
2. Run `notebooks/colab_train_unet.ipynb` on a GPU (full-width U-Net) and rerun A and D. This is the one result that could narrow the gap on the filler side.
3. Regenerate `demo/data.json` with the learned policy.
4. Run the replication sweeps on all frames, not only 8 per sequence.
5. Test on a real instrument: closed-loop sparse acquisition on a hopping-mode SICM.
