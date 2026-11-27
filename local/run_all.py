#!/usr/bin/env python3
"""Satu pintu masuk eksperimen skripsi, jalan lokal.

Pemakaian:
    python run_all.py sr --model EDSR --scale 4
        Upscale semua crop di data/crops/ -> out/sr/EDSR_x4/
    python run_all.py score --model EDSR --scale 4
        Skor MIC folder out/sr/EDSR_x4/ -> out/scores.csv
        (langsung lawan GT baru, pin gauge)
    python run_all.py report
        Cetak tabel Bias/MAE/SD/MaxAE per kamera dari out/scores.csv
    python run_all.py all --model EDSR --scale 4
        sr + score + report sekaligus

    python run_all.py sr --model all --scale 4
        Semua model SR (EDSR, HAT, Real-ESRGAN, BICUBIC) + RAW.

Jalan CPU-first: CUDA dipakai bila ada, kalau tidak CPU (lambat tapi
jalan). Untuk 286 crop x4 di CPU, EDSR ~beberapa menit, HAT lebih lama.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import report, scoring, sr  # noqa: E402


def cmd_sr(args):
    models = config.MODELS[2:] if args.model == "all" else [args.model]
    for model in models:
        out_dir = config.OUT_DIR / "sr" / f"{model}_x{args.scale}"
        print(f"== SR {model} x{args.scale}: {config.CROPS_DIR} -> {out_dir}")
        ok, n_err, errors = sr.upscale_folder(config.CROPS_DIR, out_dir,
                                              model, args.scale)
        print(f"   selesai: {ok} ok, {n_err} error")
        for e in errors[:10]:
            print(f"   ERROR: {e}")
    if args.model == "all":
        # RAW = crop asli (tanpa upscale), untuk baseline.
        out_dir = config.OUT_DIR / "sr" / "RAW_x1"
        ok, n_err, errors = sr.upscale_folder(config.CROPS_DIR, out_dir,
                                              "RAW", 1)
        print(f"== RAW: {ok} ok, {n_err} error")


def cmd_score(args):
    models = config.MODELS[2:] if args.model == "all" else [args.model]
    out_csv = config.OUT_DIR / "scores.csv"
    for model in models:
        in_dir = config.OUT_DIR / "sr" / f"{model}_x{args.scale}"
        if not in_dir.exists():
            print(f"SKIP {model} x{args.scale}: folder {in_dir} belum ada "
                  f"(jalanin `sr` dulu)")
            continue
        print(f"== Skor {model} x{args.scale}")
        scoring.score_cell(in_dir, model, args.scale, output_csv=out_csv)
    print(f"CSV skor: {out_csv}")


def cmd_report(args):
    scores_csv = config.OUT_DIR / "scores.csv"
    if not scores_csv.exists():
        print(f"Belum ada {scores_csv} (jalanin `score` dulu)")
        return 1
    report.report(scores_csv)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("sr", "score", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--model", default="EDSR",
                        choices=["all"] + config.MODELS,
                        help="model (all = semua model SR + RAW)")
        sp.add_argument("--scale", type=int, default=4, choices=[2, 3, 4, 8, 16])
    sub.add_parser("report")
    args = p.parse_args()
    if args.cmd == "sr":
        cmd_sr(args)
    elif args.cmd == "score":
        cmd_score(args)
    elif args.cmd == "report":
        return cmd_report(args)
    elif args.cmd == "all":
        cmd_sr(args)
        cmd_score(args)
        return cmd_report(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
