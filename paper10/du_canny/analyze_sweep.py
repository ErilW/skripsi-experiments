#!/usr/bin/env python3
"""Analisis canny_sweep_results.csv: skor per kamera+mode+sigma, sigma
terbaik per kamera vs global, flips gagal->lolos vs sigma default 0.33,
dan cek replikasi lawan measurements_sr_tuned.csv (CANNY_LS sigma 0.33).
Output: ringkasan ke stdout (dipakai untuk laporan).
"""
import csv
import math
import os
import statistics

DU = os.path.expanduser("~/workspace/paper10_techniques/du_canny")
SWEEP = os.path.join(DU, "canny_sweep_results.csv")
TUNED = os.path.expanduser(
    "~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
SIGMAS = [0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5, 0.65, 0.8]


def tol(gt):
    if gt < 5:
        return 0.05
    if gt < 10:
        return 0.1
    return 0.2


def load_sweep():
    rows = []
    with open(SWEEP, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"camera": r["camera"], "photo_id": r["photo_id"],
                         "hole_id": r["hole_id"], "gt_mm": float(r["gt_mm"]),
                         "mode": r["mode"], "sigma": float(r["sigma"]),
                         "diameter_mm": (float(r["diameter_mm"])
                                         if r["diameter_mm"] != "" else None),
                         "pass": int(r["pass"])})
    return rows


def score(rows):
    ds = [r for r in rows if r["diameter_mm"] is not None]
    if not ds:
        return {"n": 0, "n_valid": 0, "mae": float("nan"),
                "mean_bias": float("nan"), "sd": float("nan"),
                "maxae": float("nan"), "passes": 0}
    bs = [r["diameter_mm"] - r["gt_mm"] for r in ds]
    return {"n": len(rows), "n_valid": len(ds),
            "mae": sum(abs(b) for b in bs) / len(bs),
            "mean_bias": sum(bs) / len(bs),
            "sd": statistics.pstdev(bs) if len(bs) > 1 else 0.0,
            "maxae": max(abs(b) for b in bs),
            "passes": sum(r["pass"] for r in ds)}


def main():
    rows = load_sweep()
    print(f"rows: {len(rows)} (harap 5940 = 330 crop x 2 mode x 9 sigma)")
    modes = sorted({r["mode"] for r in rows})
    cams = sorted({r["camera"] for r in rows})
    # --- replikasi: sigma 0.33 vs CSV tuned CANNY_LS
    tuned = {}
    with open(TUNED, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "CANNY_LS" and r["diameter_mm"] != "":
                tuned[(r["camera"], r["photo_id"], r["hole_id"], r["mode"])] = \
                    float(r["diameter_mm"])
    diffs = []
    miss = 0
    for r in rows:
        if r["sigma"] != 0.33:
            continue
        k = (r["camera"], r["photo_id"], r["hole_id"], r["mode"])
        if k not in tuned:
            miss += 1
            continue
        if r["diameter_mm"] is None:
            diffs.append(float("nan"))
        else:
            diffs.append(abs(r["diameter_mm"] - tuned[k]))
    finite = [d for d in diffs if math.isfinite(d)]
    print(f"replikasi sigma=0.33 vs CSV tuned: n_banding={len(diffs)}, "
          f"tanpa_pasangan={miss}, cocok_persis(<=0.0001)="
          f"{sum(1 for d in finite if d <= 0.0001)}/{len(finite)}, "
          f"max_selisih={max(finite):.4f}, "
          f"nan_di_sweep={sum(1 for d in diffs if not math.isfinite(d))}")
    # --- skor per kamera+mode+sigma
    print("\n== MAE / pass per kamera, mode, sigma ==")
    print("camera | mode | sigma | n_valid | MAE | mean_bias | SD | maxAE | pass")
    table = {}
    for mode in modes:
        for cam in cams:
            for sg in SIGMAS:
                sub = [r for r in rows if r["mode"] == mode
                       and r["camera"] == cam and r["sigma"] == sg]
                s = score(sub)
                table[(mode, cam, sg)] = s
                print(f"{cam} | {mode} | {sg} | {s['n_valid']}/{s['n']} | "
                      f"{s['mae']:.4f} | {s['mean_bias']:+.4f} | {s['sd']:.4f} | "
                      f"{s['maxae']:.4f} | {s['passes']}")
    # --- sigma terbaik per kamera (MAE min; seri -> pass max -> sigma kecil)
    print("\n== sigma terbaik per kamera (MAE min) ==")
    for mode in modes:
        for cam in cams:
            cands = [(table[(mode, cam, sg)]["mae"],
                      -table[(mode, cam, sg)]["passes"], sg) for sg in SIGMAS]
            mae, negp, sg = min(cands)
            base = table[(mode, cam, 0.33)]
            print(f"{cam} | {mode} | sigma*={sg} MAE={mae:.4f} pass={-negp}/{base['n']} "
                  f"| default 0.33 MAE={base['mae']:.4f} pass={base['passes']}/{base['n']} "
                  f"| delta_MAE={mae - base['mae']:+.4f} delta_pass={-negp - base['passes']:+d}")
        # global
        cands = []
        for sg in SIGMAS:
            sub = [r for r in rows if r["mode"] == mode and r["sigma"] == sg]
            s = score(sub)
            cands.append((s["mae"], -s["passes"], sg, s))
        mae, negp, sg, s = min(cands)
        base = score([r for r in rows if r["mode"] == mode and r["sigma"] == 0.33])
        print(f"GLOBAL | {mode} | sigma*={sg} MAE={mae:.4f} pass={-negp}/{s['n']} "
              f"| default 0.33 MAE={base['mae']:.4f} pass={base['passes']}/{base['n']} "
              f"| delta_MAE={mae - base['mae']:+.4f} delta_pass={-negp - base['passes']:+d}")
    # --- flips vs default 0.33 pada sigma terbaik per kamera
    print("\n== flips gagal->lolos (dan lolos->gagal) di sigma terbaik per kamera ==")
    for mode in modes:
        for cam in cams:
            cands = [(table[(mode, cam, sg)]["mae"],
                      -table[(mode, cam, sg)]["passes"], sg) for sg in SIGMAS]
            _, _, sg_best = min(cands)
            if sg_best == 0.33:
                print(f"{cam} | {mode} | sigma* = 0.33 (default sudah terbaik): "
                      f"tidak ada flips")
                continue
            fp, pf = [], []
            base = {(r["photo_id"], r["hole_id"]): r for r in rows
                    if r["mode"] == mode and r["camera"] == cam
                    and r["sigma"] == 0.33}
            best = {(r["photo_id"], r["hole_id"]): r for r in rows
                    if r["mode"] == mode and r["camera"] == cam
                    and r["sigma"] == sg_best}
            for k, rb in base.items():
                rt = best[k]
                if rb["pass"] == 0 and rt["pass"] == 1:
                    fp.append(f"{k[1]}@{k[0]}")
                elif rb["pass"] == 1 and rt["pass"] == 0:
                    pf.append(f"{k[1]}@{k[0]}")
            print(f"{cam} | {mode} | sigma {sg_best}: fail->pass {len(fp)} {fp} | "
                  f"pass->fail {len(pf)} {pf}")
    # --- flips pada sigma global terbaik
    print("\n== flips gagal->lolos pada sigma GLOBAL terbaik ==")
    for mode in modes:
        cands = []
        for sg in SIGMAS:
            sub = [r for r in rows if r["mode"] == mode and r["sigma"] == sg]
            s = score(sub)
            cands.append((s["mae"], -s["passes"], sg))
        _, _, sg_best = min(cands)
        fp, pf = [], []
        base = {(r["camera"], r["photo_id"], r["hole_id"]): r for r in rows
                if r["mode"] == mode and r["sigma"] == 0.33}
        best = {(r["camera"], r["photo_id"], r["hole_id"]): r for r in rows
                if r["mode"] == mode and r["sigma"] == sg_best}
        for k, rb in base.items():
            rt = best[k]
            if rb["pass"] == 0 and rt["pass"] == 1:
                fp.append(f"{k[0]}:{k[2]}@{k[1]}")
            elif rb["pass"] == 1 and rt["pass"] == 0:
                pf.append(f"{k[0]}:{k[2]}@{k[1]}")
        print(f"{mode} | sigma global {sg_best}: fail->pass {len(fp)} {fp} | "
              f"pass->fail {len(pf)} {pf}")


if __name__ == "__main__":
    main()
