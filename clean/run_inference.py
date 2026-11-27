#!/usr/bin/env python3
"""Jalankan SATU mode pengukuran: SR + MIC di gambar/crop.

Pemakaian:
    python run_inference.py --camera webcam_4K --model EDSR \\
        --tier baseline --scale 4 --input data/plat/webcam_4K
    python run_inference.py --camera X7 --model HAT --tier M --scale 4 \\
        --input data/plat/X7/X7_123_L01.png
    python run_inference.py --camera IP17 --model RAW \\
        --input data/plat/IP17

Argumen:
    --camera   kamera (webcam_4K, webcam_2K, webcam_1080, webcam_720,
               X7, X3, IP17). Menentukan folder plat + kalibrasi default.
    --model    RAW / BICUBIC / EDSR / HAT / Real-ESRGAN.
    --tier     baseline/full (EDSR), S/M/L (HAT), kosong untuk lainnya.
    --scale    2, 3, atau 4 (bobot native). RAW selalu 1.
    --calib    kalibrasi yang dipakai (default = kalibrasi kamera itu
               sendiri; bisa dipilih lain untuk pengujian).
    --input    satu file gambar, atau folder berisi crop.
    --output   folder hasil (default
               results/<camera>/<model>_<tier>_x<scale>/).
    --keep-sr  simpan juga gambar hasil upscale di <output>/sr/
               (default: disimpan; pakai --no-keep-sr untuk hemat disk).

Hasil: <output>/scores.csv (kolom sama seperti scores_ablasi.csv),
langsung lawan GT baru (pin gauge). Log jalan dicetak ke terminal.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import scoring, sr  # noqa: E402


def mode_name(model, tier, scale):
    if model == "RAW":
        return "RAW_x1"
    tag = f"{model}_{tier}_" if tier else f"{model}_"
    return f"{tag}x{scale}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", required=True, choices=sorted(config.CAMERAS),
                   help="kamera (menentukan folder plat + kalibrasi)")
    p.add_argument("--model", required=True, choices=config.MODELS)
    p.add_argument("--tier", default="")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--calib", default=None,
                   help="kalibrasi yang dipakai (default: kalibrasi kamera)")
    p.add_argument("--input", required=True,
                   help="file gambar atau folder crop")
    p.add_argument("--output", default=None)
    p.add_argument("--no-keep-sr", action="store_true",
                   help="jangan simpan gambar hasil upscale")
    args = p.parse_args()

    cam = config.CAMERAS[args.camera]
    calib = args.calib or cam["calib"]
    if calib not in config.MM_PER_PX:
        print(f"Kalibrasi tidak dikenal: {calib} "
              f"(pilih {sorted(config.MM_PER_PX)})")
        return 1
    model, tier, scale = args.model, args.tier, args.scale
    if model == "RAW":
        scale = 1
        if tier:
            print("RAW tidak punya tier (abaikan --tier)")
            tier = ""
    elif model == "Real-ESRGAN":
        if scale != 4:
            print("Real-ESRGAN hanya punya bobot x4 resmi.")
            return 1
        tier = ""
    elif model == "BICUBIC":
        tier = ""
    else:
        tiers = config.TIERS[model]
        if tier not in tiers:
            print(f"Tier {model} tidak dikenal: {tier!r} "
                  f"(pilih {sorted(tiers)})")
            return 1
        if scale not in tiers[tier]:
            print(f"{model} {tier} tidak punya skala x{scale} "
                  f"(pilih {tiers[tier]})")
            return 1
    if scale not in (1, 2, 3, 4):
        print(f"Skala tidak didukung: {scale} (hanya 2/3/4, RAW=1)")
        return 1

    src = Path(args.input)
    if not src.exists():
        print(f"Input tidak ada: {src}")
        return 1
    out_dir = Path(args.output) if args.output else (
        config.RESULTS_DIR / args.camera / mode_name(model, tier, scale))
    sr_dir = out_dir / "sr"
    out_csv = out_dir / "scores.csv"

    print(f"== {args.camera} | {model} {tier or ''} x{scale} "
          f"| calib {calib} ({config.MM_PER_PX[calib]} mm/px)")
    print(f"   input : {src}")
    print(f"   output: {out_dir}")

    # 1. Upscale (dari crop native — jangan dari hasil upscale).
    try:
        if src.is_file():
            import cv2
            img = cv2.imread(str(src))
            if img is None:
                print(f"Tidak bisa membaca gambar: {src}")
                return 1
            sr_dir.mkdir(parents=True, exist_ok=True)
            out_img = sr.upscale(img, model, scale, tier)
            cv2.imwrite(str(sr_dir / src.name), out_img)
            print(f"   SR: 1 gambar -> {sr_dir / src.name}")
        else:
            ok, n_err, errors = sr.upscale_folder(src, sr_dir, model, scale, tier)
            print(f"   SR: {ok} ok, {n_err} error")
            for e in errors[:10]:
                print(f"   ERROR: {e}")
            if n_err and ok == 0:
                return 1
    except (FileNotFoundError, ValueError) as e:
        print(f"GAGAL: {e}")
        return 1

    # 2. Skor MIC (app_MIC + varian grid; d_mm lawan GT baru).
    #    Kalibrasi yang dipakai = --calib (default: kalibrasi kamera).
    if out_csv.exists():
        out_csv.unlink()  # skor ulang bersih, tidak menumpuk baris lama
    n_ok, n_err, _, _ = scoring.score_cell(sr_dir, model, scale, tier,
                                           output_csv=out_csv, calib=calib)
    print(f"   skor: {n_ok} crop OK, {n_err} error -> {out_csv}")

    # 3. Ringkasan kecil app_MIC per kamera (dari CSV barusan).
    import csv
    import statistics
    errs = []
    with open(out_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("varian_mic") == config.MIC_VARIANT and r.get("status") == "OK":
                errs.append(float(r["error"]))
    if errs:
        n = len(errs)
        print(f"   {config.MIC_VARIANT} {args.camera}: n={n} "
              f"Bias={sum(errs) / n:+.4f} "
              f"MAE={sum(abs(e) for e in errs) / n:.4f} "
              f"SD={statistics.stdev(errs) if n > 1 else 0:.4f} "
              f"MaxAE={max(abs(e) for e in errs):.4f}")
    if not args.no_keep_sr:
        print(f"   gambar SR tersimpan di {sr_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
