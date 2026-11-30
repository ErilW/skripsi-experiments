# Try VapSR yourself — quick test package

VapSR is an edge-preserving super-resolution model (Zhou et al. 2022,
arXiv:2204.08334). It is a small PSNR-oriented CNN (342K parameters)
that upscales an image 4x while trying to keep edges where they
belong — which is exactly what hole-diameter measurement needs.

Decision (30 Nov 2026): VapSR x4 **replaces EDSR** as the CNN
representative in this thesis. HAT and Real-ESRGAN are unchanged, and
the old EDSR results are untouched.

This folder lets you run VapSR on the hole photos yourself, on your
own PC, without Kaggle. It upscales the crops, measures every hole
with the tuned MIC method, and scores the diameters against the
ruler ground truth.

## What is in this folder

| File | What it is |
|---|---|
| `run_vapsr.py` | Quick-try runner (upscale + tuned MIC scoring) |
| `vapsr_standalone.py` | VapSR network code (no BasicSR dependency) |
| `VapSR_X4.pth` | Pretrained VapSR x4 weights, 2,896,561 bytes (bundled copy, fallback) |
| `coba_vapsr.bat` | Windows one-click quick try (11 crops, webcam_4K) |
| `README.md` | This file |

## Setup

1. Extract this zip into the `skripsi-clean` folder, so that `test/`
   sits next to `data/`, `src/` and `run_inference.py`.
2. Install the requirements (once):
   `pip install -r requirements.txt`
   (torch, opencv-python, numpy, scipy, einops, matplotlib, pyyaml,
   gdown. A CPU torch build is fine; GPU is optional.)
3. Get the weights — just run from the repo root:
   `python fetch_data.py`
   This downloads `VapSR_X4.pth` into `data/models/` and checks its
   SHA-256. (Or `python fetch_data.py --weights` for weights only.)
   The copy in this folder (`test/VapSR_X4.pth`) is only a fallback:
   the runner uses `data/models/VapSR_X4.pth` first.
4. The hole data is already there: 286 crops in
   `data/plat/<camera>/` (webcam_4K, webcam_2K, webcam_1080,
   webcam_720, X7, X3, IP17). Do **not** re-download the crops.

## Commands (Windows cmd, from the repo root)

One crop:

    python test\run_vapsr.py --camera webcam_4K --input data\plat\webcam_4K\4K_001046_L01.png

One photo — 11 crops, the fastest check that everything works:

    python test\run_vapsr.py --camera webcam_4K --limit 11

One camera — 44 crops (X3 has 22):

    python test\run_vapsr.py --camera webcam_4K

All cameras — run once per camera:

    for %C in (webcam_4K webcam_2K webcam_1080 webcam_720 X7 X3 IP17) do python test\run_vapsr.py --camera %C

Or double-click `test\coba_vapsr.bat` (same as the 11-crop quick try).

Full wired-in path (same measurement, through the main entry point):

    python run_inference.py --camera webcam_4K --model VapSR --scale 4 --input data\plat\webcam_4K

Force CPU (default is GPU when CUDA is available, otherwise CPU):

    python test\run_vapsr.py --camera webcam_4K --limit 11 --device cpu

## Expected output

For each camera the runner writes to `results/<camera>/VapSR_x4/`:

- `sr/` — the upscaled crops (same file names as the input crops)
- `scores.csv` — one row per hole per measurement variant
  (columns match `scores_ablasi.csv`)

and prints a summary line like:

    app_MIC webcam_4K: n=44 Bias=+0.1234 MAE=0.1234 SD=0.0500 MaxAE=0.3000

`n` is the number of scored holes, errors are in millimetres
against the ruler ground truth (L01 14.23, L02 15.4, L03 3.4,
L04 6.4, L05 13.26, L06 7.29, L07 10.30, L08 10.87, L09 5.4,
L10 8.3, L11 12.3). A hole passes when |error| is within its
tolerance: under 5 mm ±0.05, 5–10 mm ±0.1, over 10 mm ±0.2.
Compare the numbers with EDSR, HAT, Real-ESRGAN, RAW and Bicubic
in the thesis results spreadsheet — VapSR should be judged on
Bias/MAE and pass count, not on how the images look.

## Notes

- **CPU is supported but slower than GPU.** The 11-crop quick try
  is the fastest way to check that everything works; a full camera
  on CPU takes noticeably longer.
- **Weights SHA-256** (checked by the runner at start, and by
  `fetch_data.py` on download):
  `fa6b84a174d8994eaaaa38156c9d751109b27c833bceeeb6018523e4d8a48ea0`
  (2,896,561 bytes). If the SHA does not match, the runner refuses
  to use the file — re-run `python fetch_data.py --weights`.
- **VapSR runs at 4x only** in this package. There are no x2/x3
  weights here, and scales 8x/16x are not used in this thesis.
- **Measurement is the tuned one.** Scoring reuses
  `scoring.score_cell` with the scale-aware kernels from
  `src/scale_params.py` (scale 4: blur 21, close 21, min-area 480),
  the same protocol as the other models — so the numbers are
  directly comparable.
- **Do not upscale an already upscaled crop.** Always start from
  the native crops in `data/plat/<camera>/`.

## Troubleshooting

- `Bobot VapSR_X4.pth tidak ketemu` — run
  `python fetch_data.py --weights` from the repo root.
- `Input tidak ada: data/plat/...` — the crops are missing; run
  `python fetch_data.py` from the repo root.
- `ModuleNotFoundError: torch` (or cv2/numpy) — run
  `pip install -r requirements.txt`.
- `fetch_data.py --check` reports what is present and what is
  missing (crops, weights, ground truth, calibrations), including
  the VapSR weights SHA check.
