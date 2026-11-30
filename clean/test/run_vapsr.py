#!/usr/bin/env python3
"""Coba cepat VapSR x4 di crop lubang (folder test/).

Runner mandiri untuk mencoba VapSR di PC sendiri, tanpa Kaggle.
Dipakai dari dalam folder test/ (atau dari root repo):
    python test/run_vapsr.py --camera webcam_4K --limit 11
    python test/run_vapsr.py --camera webcam_4K --input data/plat/webcam_4K/4K_001046_L01.png
    python test/run_vapsr.py --camera webcam_4K
    python test/run_vapsr.py --camera IP17 --device cpu

Bobot dipakai dari lokasi hasil fetch (data/models/VapSR_X4.pth);
bila belum ada, fallback ke salinan di folder test/ ini (VapSR_X4.pth).
Bila dua-duanya tidak ada: jalankan `python fetch_data.py --weights`
dari root repo (atau `python fetch_data.py` untuk semua data+bobot).
SHA-256 bobot dicek saat start (fa6b84a1...8ea0, 2896561 byte).

Alur: upscale VapSR x4 (dari crop native) -> simpan SR ke
results/<kamera>/VapSR_x4/sr/ -> skor MIC TUNED (scoring.score_cell,
kernel scale 4 -> blur 21, close 21, min-area 480) -> cetak
Bias/MAE/SD/MaxAE varian app_MIC lawan GT penggaris (config.GT).

Keputusan Eril 30 Nov 2026: VapSR x4 mengganti EDSR; HAT dan
Real-ESRGAN tidak diganti; hasil EDSR lama tidak disentuh.
"""
import argparse
import csv
import hashlib
import statistics
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import models, scoring, sr  # noqa: E402

WEIGHTS_SHA256 = ("fa6b84a174d8994eaaaa38156c9d751109b27c833bceeeb6018523e4d8a48ea0")
WEIGHTS_SIZE = 2896561
SCALE = 4


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_weights():
    """Bobot VapSR: lokasi hasil fetch dulu, fallback salinan test/.

    Mengembalikan path bobot yang SHA-nya cocok, atau None bila tidak
    ada salinan yang benar. Salinan yang SHA-nya salah dilaporkan
    (bukan dipakai diam-diam).
    """
    fetched = config.MODELS_DIR / "VapSR_X4.pth"
    bundled = TEST_DIR / "VapSR_X4.pth"
    for cand in (fetched, bundled):
        if not cand.exists():
            continue
        if cand.stat().st_size != WEIGHTS_SIZE:
            print(f"  PERINGATAN: {cand} ukuran "
                  f"{cand.stat().st_size} != {WEIGHTS_SIZE} (lewati)")
            continue
        if sha256_of(cand) != WEIGHTS_SHA256:
            print(f"  PERINGATAN: {cand} SHA tidak cocok (lewati)")
            continue
        return cand
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", required=True, choices=sorted(config.CAMERAS),
                   help="kamera (menentukan folder plat + kalibrasi)")
    p.add_argument("--input", default=None,
                   help="file gambar atau folder crop "
                        "(default: data/plat/<kamera>)")
    p.add_argument("--limit", type=int, default=None,
                   help="coba cepat: hanya N crop pertama (mis. 11 = 1 foto)")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                   help="auto = CUDA bila ada, kalau tidak CPU")
    p.add_argument("--output", default=None,
                   help="folder hasil (default results/<kamera>/VapSR_x4)")
    args = p.parse_args()

    cam = config.CAMERAS[args.camera]
    calib = cam["calib"]
    src = Path(args.input) if args.input else config.PLAT_DIR / args.camera
    if not src.exists():
        print(f"Input tidak ada: {src}")
        print("  Crop ada di data/plat/<kamera>/ (286 crop). Bila kosong,")
        print("  jalankan dulu dari root repo: python fetch_data.py")
        return 1
    out_dir = Path(args.output) if args.output else (
        config.RESULTS_DIR / args.camera / "VapSR_x4")
    sr_dir = out_dir / "sr"
    out_csv = out_dir / "scores.csv"

    weights = find_weights()
    if weights is None:
        print("Bobot VapSR_X4.pth tidak ketemu (atau SHA salah).")
        print("  Jalankan dari root repo: python fetch_data.py --weights")
        print("  (mengunduh ke data/models/VapSR_X4.pth + cek SHA-256),")
        print("  atau pastikan salinan di test/VapSR_X4.pth masih utuh.")
        return 1
    print(f"== {args.camera} | VapSR x{SCALE} "
          f"| calib {calib} ({config.MM_PER_PX[calib]} mm/px)")
    print(f"   bobot : {weights} (SHA cocok)")
    print(f"   input : {src}")
    print(f"   output: {out_dir}")

    import torch
    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("  --device cuda diminta tapi CUDA tidak ada — pakai CPU.")
            dev = torch.device("cpu")
        else:
            dev = torch.device("cuda")
    elif args.device == "cpu":
        dev = torch.device("cpu")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        print("  PERINGATAN: jalan di CPU — lebih lambat dari GPU. "
              "Coba cepat (--limit 11) dulu untuk memastikan jalan.")
    else:
        print(f"  device: {torch.cuda.get_device_name(0)}")

    # 1. Upscale VapSR x4 (dari crop native).
    net = models.load_vapsr(weights, SCALE).to(dev).eval()
    sr_dir.mkdir(parents=True, exist_ok=True)
    import cv2
    if src.is_file():
        img = cv2.imread(str(src))
        if img is None:
            print(f"Tidak bisa membaca gambar: {src}")
            return 1
        out_img = sr.upscale(img, "VapSR", SCALE, "", net=net, dev=dev)
        cv2.imwrite(str(sr_dir / src.name), out_img)
        print(f"   SR: 1 gambar -> {sr_dir / src.name}")
    else:
        files = sorted(f for f in src.iterdir()
                       if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if args.limit is not None:
            files = files[: args.limit]
        ok, errors = 0, []
        for i, f in enumerate(files):
            dst = sr_dir / f.name
            if dst.exists():
                ok += 1
                continue
            img = cv2.imread(str(f))
            if img is None:
                errors.append(f"{f.name}: tidak bisa dibaca")
                continue
            try:
                out_img = sr.upscale(img, "VapSR", SCALE, "", net=net, dev=dev)
            except Exception as e:  # noqa: BLE001 - catat lalu lanjut
                errors.append(f"{f.name}: {e}")
                continue
            cv2.imwrite(str(dst), out_img)
            ok += 1
            if (i + 1) % 20 == 0:
                print(f"   VapSR x{SCALE}: {i + 1}/{len(files)}", flush=True)
        print(f"   SR: {ok} ok, {len(errors)} error")
        for e in errors[:10]:
            print(f"   ERROR: {e}")
        if errors and ok == 0:
            return 1

    # 2. Skor MIC TUNED (kernel scale = 4 -> blur 21, close 21,
    #    min-area 480; lihat src/scale_params.py). GT penggaris.
    if out_csv.exists():
        out_csv.unlink()  # skor ulang bersih, tidak menumpuk baris lama
    n_ok, n_err, _, _ = scoring.score_cell(sr_dir, "VapSR", SCALE, "",
                                           output_csv=out_csv, calib=calib)
    print(f"   skor: {n_ok} crop OK, {n_err} error -> {out_csv}")

    # 3. Ringkasan kecil app_MIC per kamera (dari CSV barusan).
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
    print(f"   gambar SR tersimpan di {sr_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
