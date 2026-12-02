#!/usr/bin/env python3
"""Analisis tambahan Bagian B untuk laporan:
- agregat held-out (global delta dan per-kamera delta) vs delta=0;
- flips fail->pass / pass->fail di bawah delta held-out per kamera
  (delta tiap foto = hasil fit dari 3 foto lain kamera yang sama)
  dan di bawah delta global in-sample;
- cek grid diperluas untuk webcam_4K_44cm (optimum di luar grid -0.05).
"""
import csv
import os

CSV_IN = os.path.expanduser(
    "~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
DELTA_CSV = os.path.expanduser(
    "~/workspace/paper10_techniques/du_delta/delta_results.csv")
METHOD = "ZERNIKE_LS"


def tol(gt):
    if gt < 5:
        return 0.05
    if gt < 10:
        return 0.1
    return 0.2


def load(mode):
    rows = []
    with open(CSV_IN, newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] != mode or r["method"] != METHOD or r["diameter_mm"] == "":
                continue
            rows.append({"camera": r["camera"], "photo_id": r["photo_id"],
                         "hole_id": r["hole_id"], "gt_mm": float(r["gt_mm"]),
                         "d": float(r["diameter_mm"])})
    return rows


def score(rows, delta_of):
    n = mae = p = 0
    for r in rows:
        b = r["d"] * (1 + delta_of(r)) - r["gt_mm"]
        mae += abs(b)
        n += 1
        if abs(b) <= tol(r["gt_mm"]):
            p += 1
    return n, mae / n, p


def flips(rows, delta_of):
    fp, pf = [], []
    for r in rows:
        b0 = r["d"] - r["gt_mm"]
        b1 = r["d"] * (1 + delta_of(r)) - r["gt_mm"]
        p0 = abs(b0) <= tol(r["gt_mm"])
        p1 = abs(b1) <= tol(r["gt_mm"])
        if not p0 and p1:
            fp.append(f"{r['camera']}:{r['hole_id']}@{r['photo_id']}")
        elif p0 and not p1:
            pf.append(f"{r['camera']}:{r['hole_id']}@{r['photo_id']}")
    return fp, pf


def main():
    drows = list(csv.DictReader(open(DELTA_CSV)))
    for mode in ["EDSR_x4", "BICUBIC_x4_TUNED"]:
        rows = load(mode)
        print(f"\n===== {mode} =====")
        n0, mae0, p0 = score(rows, lambda r: 0.0)
        print(f"delta=0: n={n0} MAE={mae0:.4f} pass={p0}/{n0}")
        # held-out global: delta per fold
        gfold = {}
        for dr in drows:
            if dr["mode"] == mode and dr["scope"] == "GLOBAL" \
                    and dr["fit"].startswith("heldout-fold"):
                gfold[int(dr["fit"][-1])] = float(dr["delta"])
        photos = {}
        for r in rows:
            photos.setdefault(r["camera"], sorted({x["photo_id"] for x in rows
                                                   if x["camera"] == r["camera"]}))
        n, mae, p = score(rows, lambda r: gfold[photos[r["camera"]].index(r["photo_id"])])
        fp, pf = flips(rows, lambda r: gfold[photos[r["camera"]].index(r["photo_id"])])
        print(f"held-out GLOBAL delta: MAE={mae:.4f} pass={p}/{n} "
              f"(delta0 MAE={mae0:.4f} pass={p0})")
        print(f"  fail->pass {len(fp)}: {fp}")
        print(f"  pass->fail {len(pf)}: {pf}")
        # held-out per kamera
        pcdelta = {}
        for dr in drows:
            if dr["mode"] == mode and dr["scope"] == "PER_CAMERA" \
                    and dr["fit"].startswith("heldout-"):
                pcdelta[(dr["camera"], dr["fit"][len("heldout-"):])] = float(dr["delta"])
        n, mae, p = score(rows, lambda r: pcdelta[(r["camera"], r["photo_id"])])
        fp, pf = flips(rows, lambda r: pcdelta[(r["camera"], r["photo_id"])])
        print(f"held-out PER-KAMERA delta: MAE={mae:.4f} pass={p}/{n}")
        print(f"  fail->pass {len(fp)}: {fp}")
        print(f"  pass->fail {len(pf)}: {pf}")
        # per kamera held-out per-kamera
        for c in sorted({r["camera"] for r in rows}):
            crows = [r for r in rows if r["camera"] == c]
            n0c, mae0c, p0c = score(crows, lambda r: 0.0)
            nc, maec, pc = score(crows, lambda r: pcdelta[(r["camera"], r["photo_id"])])
            fpc, pfc = flips(crows, lambda r: pcdelta[(r["camera"], r["photo_id"])])
            print(f"  {c}: heldout-percam MAE {mae0c:.4f}->{maec:.4f} "
                  f"pass {p0c}->{pc}/{nc} | fail->pass {len(fpc)} {fpc} | "
                  f"pass->fail {len(pfc)} {pfc}")
        # in-sample global flips
        dg = float([dr["delta"] for dr in drows if dr["mode"] == mode
                    and dr["scope"] == "GLOBAL" and dr["fit"] == "in-sample"][0])
        fp, pf = flips(rows, lambda r: dg)
        print(f"in-sample GLOBAL delta={dg}: fail->pass {len(fp)} | "
              f"pass->fail {len(pf)}")
        print(f"  fail->pass: {fp}")
        print(f"  pass->fail: {pf}")
        # grid diperluas 44cm
        crows = [r for r in rows if r["camera"] == "webcam_4K_44cm"]
        for dl in [-0.05, -0.055, -0.06, -0.065, -0.07]:
            nc, maec, pc = score(crows, lambda r, dl=dl: dl)
            print(f"  44cm delta={dl}: MAE={maec:.4f} pass={pc}/{nc}")


if __name__ == "__main__":
    main()
