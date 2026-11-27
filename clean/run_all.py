#!/usr/bin/env python3
"""Jalankan SEMUA mode eksperimen: semua kamera x model x tier x skala.

Tiap mode terpisah, hasilnya di file sendiri:
    results/<kamera>/<model>_<tier>_x<skala>/scores.csv
    (gambar SR di .../sr/, log jalan di logs/)

Mode yang jalan (lihat config.TIERS):
- EDSR baseline/full x 2/3/4 (bobot native per skala)
- HAT S/M/L x 4 (HAT x2/x3 belum terverifikasi)
- Real-ESRGAN x 4 (hanya 4x, tidak ada bobot x2/x3)
- BICUBIC x 2/3/4, RAW x1

Pemakaian:
    python run_all.py                      # semua mode, semua kamera
    python run_all.py --cameras webcam_4K X7
    python run_all.py --models EDSR HAT
    python run_all.py --scales 4
    python run_all.py --limit 4           # maks 4 crop per mode (tes)
    python run_all.py --dry-run           # cetak daftar mode saja
    python run_all.py --resume            # lewati mode yang scores.csv-nya
                                          # sudah ada (default: timpa bersih)

Log jalan tersimpan di logs/run_all_<waktu>.log (tetap disimpan lokal,
tidak masuk git — lihat .gitignore).
"""
import argparse
import datetime
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import scoring, sr  # noqa: E402


def iter_modes(cameras, models, scales):
    """Daftar (kamera, model, tier, scale) yang akan jalan."""
    modes = []
    for cam in cameras:
        for model in models:
            tiers = config.TIERS[model]
            for tier, tier_scales in tiers.items():
                for scale in tier_scales:
                    if scale not in scales and not (model == "RAW"):
                        continue
                    if model == "RAW":
                        scale = 1
                    modes.append((cam, model, tier, scale))
    # RAW hanya sekali (tier "" scale 1) — hapus duplikat.
    seen, out = set(), []
    for m in modes:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def mode_name(model, tier, scale):
    if model == "RAW":
        return "RAW_x1"
    tag = f"{model}_{tier}_" if tier else f"{model}_"
    return f"{tag}x{scale}"


def run_mode(cam, model, tier, scale, limit=None, log=None):
    """Satu mode: SR semua crop kamera itu, lalu skor MIC."""
    plat_dir = config.PLAT_DIR / cam
    out_dir = config.RESULTS_DIR / cam / mode_name(model, tier, scale)
    # --limit (tes): SR subset ke folder terpisah supaya skornya juga
    # hanya subset itu (bukan seluruh isi sr/ dari run sebelumnya).
    sr_dir = out_dir / "sr" if not limit else out_dir / "sr_mini"
    out_csv = out_dir / "scores.csv"
    calib = config.CAMERAS[cam]["calib"]
    files = sorted(p for p in plat_dir.glob("*.png"))
    if limit:
        files = files[:limit]
    if not files:
        print(f"  SKIP {cam} {mode_name(model, tier, scale)}: "
              f"tidak ada crop di {plat_dir}")
        return False
    print(f"== {cam} | {mode_name(model, tier, scale)} "
          f"| {len(files)} crop | calib {calib}")
    # SR dari crop native. File SR yang sudah ada dilewati.
    if limit:
        ok, n_err, errors = _upscale_subset(files, sr_dir, model, scale, tier)
    else:
        ok, n_err, errors = sr.upscale_folder(plat_dir, sr_dir, model,
                                              scale, tier)
    print(f"   SR: {ok} ok, {n_err} error")
    for e in errors[:5]:
        print(f"   ERROR: {e}")
    if ok == 0:
        return False
    if out_csv.exists():
        out_csv.unlink()  # skor ulang bersih
    n_ok, n_err2, _, _ = scoring.score_cell(sr_dir, model, scale, tier,
                                            output_csv=out_csv, calib=calib)
    print(f"   skor: {n_ok} crop OK, {n_err2} error -> {out_csv}")
    return True


def _upscale_subset(files, sr_dir, model, scale, tier):
    """Upscale hanya file-file di `files` (untuk --limit)."""
    import cv2
    sr_dir.mkdir(parents=True, exist_ok=True)
    net = dev = None
    if model not in ("RAW", "BICUBIC"):
        from src import models as _m
        net, dev = _m.load_model(model, tier, scale)
    ok, errors = 0, []
    for src in files:
        dst = sr_dir / src.name
        if dst.exists():
            ok += 1
            continue
        img = cv2.imread(str(src))
        if img is None:
            errors.append(f"{src.name}: tidak bisa dibaca")
            continue
        try:
            out = sr.upscale(img, model, scale, tier, net, dev)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{src.name}: {e}")
            continue
        cv2.imwrite(str(dst), out)
        ok += 1
    return ok, len(errors), errors


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cameras", nargs="+", default=sorted(config.CAMERAS),
                   choices=sorted(config.CAMERAS))
    p.add_argument("--models", nargs="+", default=config.MODELS,
                   choices=config.MODELS)
    p.add_argument("--scales", nargs="+", type=int, default=[2, 3, 4],
                   choices=[2, 3, 4])
    p.add_argument("--limit", type=int, default=None,
                   help="maks crop per mode (untuk tes cepat)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="lewati mode yang scores.csv-nya sudah ada")
    args = p.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = config.LOGS_DIR / f"run_all_{ts}.log"
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format="%(asctime)s %(message)s")
    logging.info("run_all mulai: cameras=%s models=%s scales=%s limit=%s",
                 args.cameras, args.models, args.scales, args.limit)

    modes = iter_modes(args.cameras, args.models, args.scales)
    print(f"Mode yang akan jalan: {len(modes)}")
    for m in modes:
        print(f"  {m[0]:12s} {mode_name(m[1], m[2], m[3])}")
    if args.dry_run:
        return 0
    done, failed = 0, []
    for cam, model, tier, scale in modes:
        out_csv = (config.RESULTS_DIR / cam / mode_name(model, tier, scale)
                   / "scores.csv")
        if args.resume and out_csv.exists():
            print(f"SKIP (resume) {cam} {mode_name(model, tier, scale)}")
            done += 1
            continue
        try:
            ok = run_mode(cam, model, tier, scale, limit=args.limit)
        except FileNotFoundError as e:
            print(f"  GAGAL {cam} {mode_name(model, tier, scale)}: {e}")
            failed.append((cam, model, tier, scale, str(e)))
            logging.info("GAGAL %s %s: %s", cam,
                         mode_name(model, tier, scale), e)
            continue
        except Exception as e:  # noqa: BLE001 - catat, lanjut mode lain
            print(f"  GAGAL {cam} {mode_name(model, tier, scale)}: "
                  f"{type(e).__name__}: {e}")
            failed.append((cam, model, tier, scale, str(e)))
            logging.info("GAGAL %s %s: %s", cam,
                         mode_name(model, tier, scale), e)
            continue
        if ok:
            done += 1
            logging.info("OK %s %s", cam, mode_name(model, tier, scale))
        else:
            failed.append((cam, model, tier, scale, "0 crop OK"))
    print(f"\nSelesai: {done} mode OK, {len(failed)} gagal. Log: {log_file}")
    for f in failed:
        print(f"  GAGAL: {f[0]} {mode_name(f[1], f[2], f[3])} — {f[4]}")
    print("Lanjut: python summarize.py  (lalu python eda.py)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
