"""Regenerate the notebooks. Run from the repo root: python scripts/make_notebooks.py [01_data.ipynb ...]
Overwrites the named notebooks (all three without arguments); do not run on notebooks the team has edited."""
from pathlib import Path

import nbformat as nbf

REPO = "jonnyHM/mic-hackathon-2026-1-2"
NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = f'''# Setup: on Colab, clone the repo and install the extra packages; locally, find the repo root.
import os, subprocess, sys
from pathlib import Path

if "google.colab" in sys.modules:
    if not Path("/content/mic-hackathon-2026-1-2").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/{REPO}.git", "/content/mic-hackathon-2026-1-2"], check=True)
    os.chdir("/content/mic-hackathon-2026-1-2")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
    ROOT = Path.cwd()
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "requirements.txt").exists())
sys.path.insert(0, str(ROOT))
print("repo root:", ROOT)'''


def badge(name):
    url = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


NOTEBOOKS = {
    "01_data.ipynb": [
        ("md", "# 01 · Data (challenge 1.2: Fill the Gaps)\nIndex the SICM/SPM master images into time sequences, look at them, and check how much consecutive frames share.\n\n**Owner:** TBD · **Day 1**"),
        ("code", SETUP),
        ("code", "import numpy as np\nimport matplotlib.pyplot as plt\nfrom src import DATA_DIR\nfrom src.data import IMAGE_DIR, index_dataset, load_frame, sequence_summary, unzip_images\nfrom src.plotting import show_images, save_fig"),
        ("md", "## Get the data\nThe next cell downloads the challenge `Images.zip` (590 SICM frames, 44 MB; Ayar, Penedo, Shi, Drake and Fantner, Zenodo record 24306933, CC BY-SA 4.0) to `data/Images.zip` if it is missing. The images are git-ignored."),
        ("code", "ZIP_PATH = DATA_DIR / 'Images.zip'\nif not IMAGE_DIR.exists():\n    if not ZIP_PATH.exists():\n        import urllib.request\n        urllib.request.urlretrieve('https://zenodo.org/records/24306933/files/Images.zip?download=1', ZIP_PATH)\n    unzip_images(ZIP_PATH)\ndf = index_dataset()\nprint(len(df), 'master images')\nsequence_summary(df)"),
        ("md", "Splits (set in `src/data.py`): whole sequences are held out, so the test cells are never seen in training. `cal` is for calibrating the uncertainty."),
        ("code", "df.groupby('split').agg(images=('path', 'size'), sequences=('seq', 'nunique'))"),
        ("md", "## One frame per sequence"),
        ("code", "firsts = df[df.t == 0].groupby('seq').head(1)\nfirsts = firsts[firsts.seq.isin(df.groupby('seq').size().loc[lambda s: s > 3].index)]\nfig = show_images([load_frame(p) for p in firsts.path], list(firsts.seq), ncols=4, size=3)\nsave_fig(fig, '01_sequences')\nplt.show()"),
        ("md", "## Consecutive frames\nCorrelation between frame t and t+1 tells us how much the previous frame can predict the next one (basis for scan prediction)."),
        ("code", "def consecutive_corr(g):\n    a = [load_frame(p).ravel() for p in g.sort_values('t').path]\n    return [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(a, a[1:])]\n\nfor s, g in df.groupby('seq'):\n    if len(g) > 3:\n        c = consecutive_corr(g)\n        print(f'{s:14s} frames={len(g):4d}  corr(t, t+1): median={np.median(c):.3f}  min={np.min(c):.3f}')"),
        ("code", "g = df[df.seq == 'sicm2020_s3'].sort_values('t')\nf = [load_frame(p) for p in g.path.iloc[10:14]]\nfig = show_images(f + [f[1] - f[0]], [f't={t}' for t in range(10, 14)] + ['frame 11 - frame 10'], size=3)\nsave_fig(fig, '01_consecutive')\nplt.show()"),
    ],
    "02_baseline.ipynb": [
        ("md", "# 02 · Baselines\nThree baselines with per-pixel uncertainty, scored with the official `starter_kit/evaluate.py` on held-out sequences:\n- `columns`: linear interpolation along each column across the missing scan lines\n- `biharmonic`: scikit-image biharmonic inpainting\n- `previous_frame`: previous frame of the sequence, offset/scale-matched on the measured pixels (assumes the previous frame is fully measured)\n\nUncertainty is calibrated by split conformal prediction on the `cal` sequence so that 90 % intervals hold.\n\n**Owner:** TBD · **Day 1**"),
        ("code", SETUP),
        ("code", "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nsys.path.insert(0, str(ROOT / 'scripts'))\nimport run_baselines\nfrom src.plotting import plot_benchmark, plot_reconstruction_row, save_fig"),
        ("md", "## Run the benchmark\n`N_TEST=24` takes about 2-3 minutes on a laptop (biharmonic is the slow one). Use `N_TEST=6` for a quick check."),
        ("code", "N_TEST = 24\nOUT = ROOT / 'results' / 'baselines'\nsummary = run_baselines.main(['--n-test', str(N_TEST), '--out', str(OUT)])"),
        ("code", "fig = plot_benchmark(summary)\nsave_fig(fig, '02_baselines')\nplt.show()"),
        ("md", "## Example reconstructions"),
        ("code", "methods = ['columns', 'biharmonic', 'previous_frame']\nname = pd.read_csv(OUT / 'scarred' / 'manifest.csv').query(\"label == 'random_rows_75'\").output.iloc[0][:-4]\nfig = plot_reconstruction_row(OUT, name, methods)\nsave_fig(fig, '02_example_random_rows_75')\nplt.show()"),
    ],
    "03_method.ipynb": [
        ("md", "# 03 · Method: spatial + temporal fusion, guided scanning, error budget\n"
               "1. **Fusion** (`src/fusion.py`): biharmonic in-frame fill and a temporal fill (previous frame, offset/scale-matched, plus the *change* measured on the scanned lines interpolated into the gaps), combined by inverse variance. Uncertainty calibrated by split conformal per distance-to-measured-pixel bin.\n"
               "2. **Guided line selection** (`src/scan_planning.py`): a drift-variance model fitted on training sequences predicts where the next frame will change; rows are picked greedily from it.\n"
               "3. **Error budget**: per frame, add the highest-variance rows until the calibrated model predicts at most 10 % of pixels exceed the tolerance.\n\n**Owner:** TBD · **Day 2**"),
        ("code", SETUP),
        ("code", "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nsys.path.insert(0, str(ROOT / 'scripts'))\nimport run_baselines, run_scan_planning\nfrom src.plotting import plot_benchmark, plot_reconstruction_row, save_fig"),
        ("md", "## 1. Fusion vs baselines (official evaluate.py, previous frame fully measured)\nAbout 4 minutes. Set `RERUN = False` to load the committed CSV instead."),
        ("code", "RERUN = True\nOUT = ROOT / 'results' / 'baselines'\nsummary = run_baselines.main(['--out', str(OUT)]) if RERUN else pd.read_csv(OUT / 'summary.csv', index_col=[0, 1])\nfig = plot_benchmark(summary)\nsave_fig(fig, '03_fusion_vs_baselines')\nplt.show()"),
        ("code", "if RERUN:\n    name = pd.read_csv(OUT / 'scarred' / 'manifest.csv').query(\"label == 'random_rows_75'\").output.iloc[0][:-4]\n    fig = plot_reconstruction_row(OUT, name, ['biharmonic', 'previous_frame', 'fusion'])\n    save_fig(fig, '03_example_fusion')\n    plt.show()"),
        ("md", "## 2-3. Sequential sparse scanning: guided rows and error budget\nEach frame uses the previous *reconstruction* as prior. About 5 minutes for 30 frames per test sequence."),
        ("code", "SP = ROOT / 'results' / 'scan_planning'\nif RERUN:\n    run_scan_planning.main(['--out', str(SP)])\nfb = pd.read_csv(SP / 'fixed_budget.csv')\neb = pd.read_csv(SP / 'error_budget.csv')"),
        ("code", "fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))\nfor strat, g in fb.groupby('strategy'):\n    m = g.groupby('fraction')[['PSNR', 'full_RMSE']].mean()\n    ax[0].plot(m.index * 100, m.PSNR, 'o-', label=strat)\n    ax[1].plot(m.index * 100, m.full_RMSE, 'o-', label=strat)\nax[0].set(xlabel='rows scanned (%)', ylabel='PSNR on unscanned pixels (dB)')\nax[1].set(xlabel='rows scanned (%)', ylabel='RMSE whole frame (fraction of range)')\nax[0].legend()\nfig.tight_layout(); save_fig(fig, '03_strategies'); plt.show()"),
        ("code", "g = eb.groupby('tol')\nfig, ax = plt.subplots(1, 2, figsize=(10, 3.8))\nax[0].bar(g.rows_fraction.mean().index.astype(str), 100 * g.rows_fraction.mean())\nax[0].set(xlabel='tolerance (fraction of height range)', ylabel='rows scanned (%)')\nfor tol, gg in g:\n    ax[1].hist(gg.realised_exceed, bins=20, alpha=0.6, label=f'tol={tol}')\nax[1].axvline(0.10, color='k', ls='--')\nax[1].set(xlabel='realised fraction of pixels with |error| > tol', ylabel='frames')\nax[1].legend()\nfig.tight_layout(); save_fig(fig, '03_error_budget'); plt.show()"),
    ],
}


def build(only=None):
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        if only and name not in only:
            continue
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["colab"] = {"provenance": []}
        out = [nbf.v4.new_markdown_cell(badge(name))]
        for kind, src in cells:
            out.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
        nb.cells = out
        nbf.write(nb, NB_DIR / name)
        print("wrote", NB_DIR / name)


if __name__ == "__main__":
    import sys
    build(sys.argv[1:])  # optional: notebook names to regenerate, e.g. 01_data.ipynb
