#!/usr/bin/env python3
"""Ringkasan hasil PER FOTO, tanpa rata-rata antar foto.

Perintah Eril 28 Nov 2026 (mengikat): nilai TIDAK BOLEH dirata-rata
antar 4 foto. 1 plat = 1 plat; 4 foto = 4 pengukuran ulang plat yang
sama. Unit laporan = SATU foto. n=4 dilaporkan sebagai REPEATABILITY
(SD + rentang antar foto, dihitung terpisah), bukan rata-rata.
Menggantikan summarize_per_setting.py untuk pelaporan (script lama
tetap ada sebagai arsip; angka mean_err/MAE/Bias-nya adalah rata-rata
4 foto dan tidak boleh dikutip lagi).

Struktur laporan:
- Per lubang dalam tiap setting dan tiap mode: nilai tiap foto
  (d_mm, galat, LOLOS/GAGAL vs 0,05 mm) + repeatability terpisah
  (SD ddof=1, rentang, lolos x/4 foto).
- Per setting dan tiap mode: jumlah foto lolos (dari total foto)
  + rentang SD repeatability antar lubang (min-max, bukan rata-rata).
- TIDAK ADA Bias/MAE/rata-rata di script ini, di tingkat apa pun.

Pemakaian (di PC Eril, dari folder clean/ — membaca scores.csv
hasil run_all.py, 70 file):
    python summarize_per_photo.py
    python summarize_per_photo.py --out results/per_photo.csv
    python summarize_per_photo.py --summary-out results/per_setting_photo.csv
Di VM, membaca scores.csv hasil recompute_raw_bicubic.py.
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.report import load_rows  # noqa: E402

TOL = 0.05


def setting_of(r):
    kam = r.get("kamera", "?")
    res = (r.get("resolusi", "") or "").strip()
    if kam == "WEBCAM" and res:
        return f"WEBCAM_{res}"
    return kam


def collect_csvs(paths):
    csvs = []
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix == ".csv":
            csvs.append(p)
        elif p.is_dir():
            csvs.extend(sorted(p.rglob("scores.csv")))
    return csvs


def repeatability(d_mms):
    """SD (ddof=1) + rentang dari nilai per foto satu lubang."""
    n = len(d_mms)
    sd = statistics.stdev(d_mms) if n > 1 else 0.0
    rng = (max(d_mms) - min(d_mms)) if n > 0 else 0.0
    return sd, rng


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=[str(config.RESULTS_DIR)],
                   help="file CSV atau folder results (default: results/)")
    p.add_argument("--varian", default=config.MIC_VARIANT)
    p.add_argument("--out", default=None,
                   help="tulis tabel per foto (long format) ke CSV ini")
    p.add_argument("--summary-out", default=None,
                   help="tulis ringkasan per setting ke CSV ini")
    args = p.parse_args()

    csvs = collect_csvs(args.paths)
    if not csvs:
        print(f"Tidak ada scores.csv di {args.paths}")
        return 1
    rows = []
    for c in csvs:
        rows.extend(load_rows(c))
    print(f"Baris OK dibaca: {len(rows)} dari {len(csvs)} file "
          f"(varian {args.varian}, GT penggaris, TANPA rata-rata antar foto)")

    # (setting, model, tier, skala, lid) -> foto -> (d_mm, err)
    holes = defaultdict(dict)
    for r, d, lid in rows:
        if r.get("varian_mic", "") != args.varian:
            continue
        s = setting_of(r)
        key = (s, r["model"], r.get("tier", ""), r.get("skala", "?"), lid)
        foto = (r.get("foto", "") or "").replace(".png", "")
        holes[key][foto] = (d, d - config.GT[lid])

    # ---- Per lubang: nilai per foto + repeatability terpisah ----
    print(f"\n===== PER LUBANG, PER FOTO (varian {args.varian}) =====")
    print("Satu baris = satu foto. Repeatability (SD + rentang) dihitung")
    print("terpisah dari 4 foto itu, bukan rata-rata.")
    per_setting = defaultdict(list)  # (setting, model, tier, skala) -> [hole stats]
    out_rows = []
    cur = None
    for key in sorted(holes):
        s, model, tier, skala, lid = key
        fotos = holes[key]
        ds = [v[0] for v in fotos.values()]
        sd, rng = repeatability(ds)
        lolos = sum(1 for _, e in fotos.values() if abs(e) <= TOL)
        tag = f"{model} {tier}" if tier else model
        head = (s, tag, skala)
        if head != cur:
            print(f"\n-- {s} {tag} x{skala} --")
            cur = head
        per_foto = "  ".join(
            f"{f}:{v[0]:.2f}({v[1]:+.2f}{'L' if abs(v[1]) <= TOL else 'G'})"
            for f, v in sorted(fotos.items()))
        print(f"  L{lid:02d} (GT {config.GT[lid]:5.2f}): {per_foto}"
              f"   | SD={sd:.4f} rentang={rng:.4f} lolos={lolos}/{len(fotos)}")
        per_setting[(s, model, tier, skala)].append((lid, sd, rng, lolos, len(fotos)))
        for f, (d_mm, e) in sorted(fotos.items()):
            out_rows.append({
                "setting": s, "model": model, "tier": tier, "skala": skala,
                "lid": lid, "gt": config.GT[lid], "foto": f,
                "d_mm": f"{d_mm:.4f}", "err": f"{e:+.4f}",
                "lolos_0.05": 1 if abs(e) <= TOL else 0,
                "repeat_SD": f"{sd:.4f}", "repeat_range": f"{rng:.4f}",
                "repeat_lolos": f"{lolos}/{len(fotos)}"})

    # ---- Per setting: jumlah foto lolos + rentang SD repeatability ----
    print(f"\n===== PER SETTING (jumlah foto lolos + repeatability) =====")
    print("Lolos = hitung foto, bukan rata-rata. SD = rentang min-max antar")
    print("lubang, bukan rata-rata SD.")
    summary_rows = []
    cur = None
    for (s, model, tier, skala) in sorted(per_setting):
        stats = per_setting[(s, model, tier, skala)]
        tot_foto = sum(n for _, _, _, _, n in stats)
        tot_lolos = sum(l for _, _, _, l, _ in stats)
        sds = [sd for _, sd, _, _, _ in stats]
        tag = f"{model} {tier}" if tier else model
        if s != cur:
            print(f"\n-- {s} --")
            cur = s
        print(f"  {tag:18s} x{skala:<2} lolos {tot_lolos}/{tot_foto} foto"
              f"   SD-repeatability antar lubang: {min(sds):.4f} s.d. {max(sds):.4f}")
        summary_rows.append({
            "setting": s, "model": model, "tier": tier, "skala": skala,
            "n_foto": tot_foto, "lolos_foto": tot_lolos,
            "repeat_SD_min": f"{min(sds):.4f}",
            "repeat_SD_max": f"{max(sds):.4f}"})

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\nTabel per foto: {out} ({len(out_rows)} baris, 1 baris = 1 foto)")
    if args.summary_out:
        out = Path(args.summary_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"Ringkasan per setting: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
