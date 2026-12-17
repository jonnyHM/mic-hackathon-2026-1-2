# PASS (Predict-And-Scan SICM): scan where it moves, uncertainty-driven sparse scanning for live-cell SICM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jonnyHM/mic-hackathon-2026-1-2/blob/main/notebooks/quickstart.ipynb) Quick start: `notebooks/quickstart.ipynb` runs in a few minutes on the bundled data and trained models (about 1 min of compute after the clone), and compares both approaches on an unseen sequence. To run it on your own computer instead: [setup and commands](#run-it-on-your-own-computer).

Machine Learning for Microscopy Hackathon 3 (2026), challenge **1.2 Fill the Gaps** (numbered 1.2 on the official challenge board; the starter kit's `PROBLEM.md` calls it 1.3). Solo entry by Jonathan Hadji-Minaglou, Luxembourg Institute of Science and Technology (LIST). Full details, every experiment and all caveats: [docs/DETAILS.md](docs/DETAILS.md).

## Problem
Scanning ion conductance microscopy (SICM) images living cells without touching them, but one frame takes 5-20 min. The cells move in that time. Challenge 1.2 asks two things: fill the gaps in partial scans with error bars, and predict which parts of the next frame can be skipped.

## Method in plain words
1. **Predict.** The last frame tells us where the cell is likely to change next.
2. **Measure in stages.** First, a sparse grid of pixels plus the pixels where change is predicted. Then a few more rounds, each placed where the current reconstruction is least certain. A small learned model chooses those places.
3. **Fill and give error bars.** In-frame interpolation and the previous frame are combined. Each pixel gets a calibrated 90 % error bar (conformal prediction).
4. **Respect the instrument.** Pixels are visited in raster order, row by row, as in a normal scan. Travel time between pixels is charged in the time model.

## Results
We re-ran the evaluation protocol of the challenge author's own paper (Ayar et al. 2025) on our data. Their method skips whole scan lines and lets a U-Net fill them in. The paper finds a "break-point": the share of skipped lines up to which the filled image stays good. We use the same rule as the quality bar: the image quality their method gives at its first break-point. The table gives how much of the scan time each method saves while still reaching that quality.

Why "20 %" for their approach, when the paper says 30-63 %: the authors released no code, so we re-implemented their network (smaller, trained on a central processing unit, CPU) and ran it on the challenge's live-cell data. In our runs its first break-point comes at 20 % of lines skipped, so it saves 20 % by construction. In the paper, on their own images with their full network, the first break-point is at 36 % skipped, quality stays acceptable up to 63 % skipped, and their live-cell demonstration skips 30 % (19.3 to 13.5 min per frame). With a stronger re-implementation the bar would be higher, and our saving at that higher bar has not been measured.

| Scan time saved at equal quality | 2020 test set | Unseen 2022 session |
|---|---|---|
| Their approach: skip random lines + U-Net (our re-implementation) | 20 % | 20 % |
| Ours, whole lines only (works on any instrument) | 45 % | 53 % |
| **Ours, pixel scan with travel time** | **77 %** | **79 %** |

- On an 8-min frame, that is about 1.8 min instead of 6.4 min.
- The pixel-scan row assumes a travel speed for the pipette between pixels; the author gave none. With half or double that speed, the saving is 71-85 %.
- The unseen 2022 session was never used for training.
- The table measures quality by peak signal-to-noise ratio (PSNR), as the author's paper does. With Pearson correlation as the measure instead, ours saves 80 / 85 %. With structural similarity (SSIM) it saves 57 / 38 %, because their SSIM at 20 % masking is already 0.991-0.995 and hard to match. At every masking level tested (10-90 %), ours has the highest PSNR, SSIM and correlation of all methods ([details](docs/DETAILS.md#a4-other-quality-measures-ssim-and-correlation)).
- **After scanner distortion, at the author's hop rates.** The author warned that a non-raster order can distort the image, and gave 50-120 hops/s plus a 2 ms retract delay. We simulate the distortion by reading every pixel at a displaced tip position, and charge time per hop and per pixel travelled. The error sizes are assumptions, because the author gave none. With moderate distortion (0.03 px of error per px jumped), ours reaches the same image quality in **about 25 % of the scan time** (23-30 % over 50-120 Hz). Our re-implementation of their approach needs 80 %:

| Share of scan time needed at equal quality (2020 / 2022) | 50 Hz | 66 Hz | 120 Hz |
|---|---|---|---|
| Ours, no distortion | 20 / 18 % | 22 / 20 % | 28 / 24 % |
| Ours, moderate distortion (0.03 px per px jumped) | 25 / 23 % | 27 / 25 % | 30 / 28 % |
| Ours, strong distortion (0.1 px per px jumped) | 39 / 44 % | 40 / 45 % | 44 / 50 % |
| Ours, lines only (normal raster order, not distorted) | 55 / 47 % | 55 / 47 % | 56 / 47 % |
| Their approach (our re-implementation) | 80 % | 80 % | 80 % |

  A faster hop rate makes travel between pixels weigh more, so the saving shrinks at 120 Hz. With half or double the assumed travel speed, moderate distortion gives 21-40 %. At a 1 px offset between passes, the pixel scan no longer reaches the bar and the lines-only scan is the safer choice ([details](docs/DETAILS.md#a3-scanner-distortion-stress-test-scriptsreplicate_ayar_distortionpy-scriptsanalyse_ayar_distortionpy)).
- On the challenge's own inpainting benchmark (`evaluate.py`, 24 held-out frames, all 11 random damage families of the kit's mask tool), our filler beats standard biharmonic inpainting in PSNR and correlation on 10 of 14 damage settings. It loses on dust blobs and on wide Fibonacci or geometric line groups. Its 90 % error bars cover 87-94 % of missing pixels.
- Physical plausibility: the filled texture is closer to real SICM texture than biharmonic fill on all 14 settings (power-spectrum error 0.084 vs 0.116, gradient correlation 0.78 vs 0.73).

![Scan time saved vs travel cost](figures/replicate_ayar_time.png)

*Scan time saved at the same image quality, for different values of the one unknown: how long the pipette takes to move one pixel sideways between hops (the author gave no value). Our results use 0.86 ms per pixel (dashed line, 5 % of one 17.2 ms hop). The pixel scan saves most when moving is fast; the lines-only scan never moves sideways, so its line is flat. Their approach (our re-implementation) saves 20 % by construction (see above).*

## Main limitations
- All results come from simulation on recorded frames. Nothing has been tested on a live instrument.
- The travel speed and the distortion sizes are assumptions.
- Our U-Net copy of the paper's method is smaller and trained for a shorter time. The authors released no code.
- SICM only: the provided data contain no scanning transmission electron microscopy (STEM) images, so the STEM part of the challenge (lattice-preserving fill) is not addressed.

## Run it on your own computer
Tested from a clean clone on Linux (Python 3.13, 4 CPU cores, 15 GB memory (RAM), no graphics processing unit (GPU)) on 17 Dec 2026. No GPU is needed. RAM: 4 GB is enough. Disk: about 70 MB for the checked-out repository (44 MB of it is the bundled dataset) (re-running all experiments writes several hundred MB of arrays to `results/`); the Python packages take about 6.5 GB on Linux because pip's default PyTorch includes GPU libraries (much less on Windows and macOS). The data and all trained models are in the repository, so nothing else is downloaded. Data: the challenge dataset `data/Images.zip` (590 SICM frames from the organisers' challenge 1.2 starter kit, KalininGroup/2026_ML_for_Microscopy; published by Ayar, Penedo, Shi, Drake and Fantner as "SICM images dataset", Zenodo record 24306933, CC BY-SA 4.0, https://zenodo.org/records/24306933; redistributed here unchanged under that licence).

**1. Set up** (about 1 min plus downloads)
```bash
git clone https://github.com/jonnyHM/mic-hackathon-2026-1-2.git
cd mic-hackathon-2026-1-2
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "from src.data import unzip_images; unzip_images('data/Images.zip')"   # 590 SICM frames into data/Images/
```
Python 3.12 or 3.13 (the versions in `requirements.txt` were tested with 3.13).

**2. Quick start** (a few seconds): the headline table and figure from the stored sweep results
```bash
python scripts/analyse_ayar_time.py
```
Expected: it prints the scan time saved per method and travel time (e.g. `ours` 0.775 at 0.05 on the 2020 test set, `unet_lines` 0.200) and redraws `figures/replicate_ayar_time.png` and `.pdf`. On another operating system or font setup the PNG can differ by a few bytes, so `git status` may show it as changed.

**3. Re-run the experiments**
```bash
python scripts/run_baselines.py                          # inpainting benchmark, 7 damage settings, ~7 min on 4 cores
python scripts/run_baselines.py --damages cut lines blobs random_cols regular_cols fibonacci geometric --out results/baselines_extra   # the other 7 settings
python scripts/replicate_ayar_time.py --set heldout2022  # headline sweep (scan time saved, with travel), ~1 h
python scripts/analyse_ayar_metrics.py                   # same with SSIM and correlation
python scripts/analyse_hop_rate.py                       # distortion x hop rate table (needs replicate_ayar_distortion.py)
```
`run_baselines.py` prints a table per damage setting and writes `results/baselines/`; `results/baselines/summary.csv` holds the PSNR per setting, and its mean over the 7 settings is biharmonic 36.84 dB, our fusion 37.47 dB in our clean run.
Everything needed is in the repo: the challenge dataset `data/Images.zip` (590 SICM frames from the organisers' challenge 1.2 starter kit, KalininGroup/2026_ML_for_Microscopy; published by Ayar, Penedo, Shi, Drake and Fantner as "SICM images dataset", Zenodo record 24306933, CC BY-SA 4.0, https://zenodo.org/records/24306933; redistributed here unchanged under that licence), the trained U-Net (`results/unet/unet.pt`), and the trained drift model, fusion calibration and sampling policy (`models/ayar_*.pkl`, loaded by the scripts; delete them to retrain in about 1 min).
The commands for every other result are in [docs/DETAILS.md](docs/DETAILS.md#how-to-run-and-reproduce).

## Credits
- Data and evaluation code: challenge starter kit ([KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), MIT).
- Timing figures: the challenge author, personal communication.
- Prior art and full references: [docs/DETAILS.md](docs/DETAILS.md#related-work).
- AI use: Claude (Anthropic) assisted with coding and refined the texts.
