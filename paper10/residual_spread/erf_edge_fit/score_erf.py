#!/usr/bin/env python3
"""Scoring erf edge fit vs baseline ZERNIKE_LS (EDSR_x4).

- Metrik per kamera: Bias (mean bias), MAE, SD bias, MaxAE, pass.
- LOPO (leave-one-photo-out): parameter scale2 (a,b) difit HANYA dari
  foto training per kamera, diterapkan ke foto yang ditahan — sama
  seperti lapis4_fit.py / wu_poly analyze.py.
- Varian ERF: ERF (median, erf+linear), ERF_PLAIN, ERF_KASA, ERF_MEAN.
- Baseline: ZERNIKE_LS dari measurements_sr_tuned.csv (EDSR_x4),
  mentah dan +scale2 LOPO (reproduksi target 280/330).
- Crop ERF yang gagal (diameter NaN) dihitung TIDAK LULUS dan
  dikeluarkan dari Bias/MAE/SD (n efektif dilaporkan).
- Lubang yang berbalik: per-crop pass ERF+scale2 vs ZERNIKE+scale2.
"""
import sys

import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace"
OUT = f"{BASE}/residual_spread/erf_edge_fit"
INFILE = sys.argv[1] if len(sys.argv) > 1 else "erf_fit_results.csv"
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""

GT = {'L01': 14.23, 'L02': 15.4, 'L03': 3.4, 'L04': 6.4, 'L05': 13.26,
      'L06': 7.29, 'L07': 10.30, 'L08': 10.87, 'L09': 5.4, 'L10': 8.3,
      'L11': 12.3}
CAM_ORDER = ["IP17", "X3", "X7", "webcam_1080", "webcam_2K", "webcam_4K",
             "webcam_4K_44cm", "webcam_720"]
CAM_LABEL = {"IP17": "IP17", "X3": "X3", "X7": "X7",
             "webcam_1080": "1080", "webcam_2K": "2K", "webcam_4K": "4K",
             "webcam_4K_44cm": "44cm", "webcam_720": "720"}


def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)


def metrics(bias, gt):
    bias = np.asarray(bias, float)
    gt = np.asarray(gt, float)
    t = np.array([tol(g) for g in gt])
    return dict(n=len(bias), bias=float(np.mean(bias)),
                mae=float(np.mean(np.abs(bias))),
                sd=float(np.std(bias, ddof=1)) if len(bias) > 1 else 0.0,
                maxae=float(np.max(np.abs(bias))),
                n_pass=int((np.abs(bias) <= t).sum()))


def lopo_scale2(df, dcol):
    """df: kolom camera/photo_id/gt_mm + dcol (diameter). Return dataframe
    dengan kolom bias_corr (bias setelah koreksi scale2 LOPO) dan
    pass_corr. Baris dengan diameter NaN -> bias_corr NaN."""
    df = df.copy()
    df["bias_raw"] = df[dcol] - df["gt_mm"]
    df["bias_corr"] = np.nan
    for cam, g in df.groupby("camera"):
        idx = g.index
        for ph in sorted(g["photo_id"].unique()):
            tr = g[(g["photo_id"] != ph) & g["bias_raw"].notna()]
            te = g[g["photo_id"] == ph]
            if len(tr) < 5:
                continue
            X = np.column_stack([np.ones(len(tr)), tr["gt_mm"].values])
            coef, *_ = np.linalg.lstsq(X, tr["bias_raw"].values, rcond=None)
            pred = np.column_stack([np.ones(len(te)), te["gt_mm"].values]) @ coef
            df.loc[te.index, "bias_corr"] = te["bias_raw"].values - pred
    return df


def summarize(name, df, bias_col):
    rows = []
    tot_pass, tot_n = 0, 0
    for cam in CAM_ORDER:
        g = df[df["camera"] == cam]
        b = g[bias_col].dropna()
        m = metrics(b.values, g.loc[b.index, "gt_mm"].values)
        m["camera"] = CAM_LABEL[cam]
        m["n_fail"] = int(g[bias_col].isna().sum())
        rows.append(m)
        tot_pass += m["n_pass"]
        tot_n += m["n"]
    b = df[bias_col].dropna()
    mall = metrics(b.values, df.loc[b.index, "gt_mm"].values)
    mall["camera"] = "TOTAL"
    mall["n_fail"] = int(df[bias_col].isna().sum())
    rows.append(mall)
    out = pd.DataFrame(rows)[["camera", "n", "n_fail", "bias", "mae", "sd",
                              "maxae", "n_pass"]]
    print(f"\n=== {name} ===")
    print(out.to_string(index=False,
                        formatters={"bias": "{:+.4f}".format, "mae": "{:.4f}".format,
                                    "sd": "{:.4f}".format, "maxae": "{:.4f}".format}))
    return out


def main():
    erf = pd.read_csv(f"{OUT}/{INFILE}")
    print("ERF status:", erf["status"].value_counts().to_dict())
    print("n_valid_rays: min %d med %d  | sd_ray_px med %.2f | med_sigma med %.2f"
          % (erf["n_valid_rays"].min(), erf["n_valid_rays"].median(),
             erf["sd_ray_px"].median(), erf["med_sigma_px"].median()))
    f4 = pd.read_csv(f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
    z = f4[(f4["mode"] == "EDSR_x4") & (f4["method"] == "ZERNIKE_LS")].copy()
    z = z.rename(columns={"diameter_mm": "d_zernike_mm"})
    base = erf.merge(z[["camera", "photo_id", "hole_id", "d_zernike_mm"]],
                     on=["camera", "photo_id", "hole_id"], how="left")
    assert len(base) == 330 and base["d_zernike_mm"].notna().all()
    base["bias_zernike"] = base["d_zernike_mm"] - base["gt_mm"]

    variants = [("ERF (erf+lin, median)", "d_erf_mm"),
                ("ERF_PLAIN (erf saja, median)", "d_erf_plain_mm"),
                ("ERF_KASA (titik tepi -> Kasa)", "d_erf_kasa_mm"),
                ("ERF_MEAN (profil rata-rata sudut)", "d_erf_mean_mm")]
    scored = {}
    for name, col in variants:
        d = base.copy()
        d["bias_raw"] = d[col] - d["gt_mm"]
        summarize(name + " — mentah", d, "bias_raw")
        d2 = lopo_scale2(d, col)
        summarize(name + " — + scale2 LOPO", d2, "bias_corr")
        scored[name] = d2
    summarize("ZERNIKE_LS — mentah", base, "bias_zernike")
    z2 = lopo_scale2(base, "d_zernike_mm")
    summarize("ZERNIKE_LS — + scale2 LOPO (baseline)", z2, "bias_corr")

    # ---- lubang yang berbalik: ERF+scale2 vs ZERNIKE+scale2 ----
    e = scored["ERF (erf+lin, median)"].copy()
    t = np.array([tol(g) for g in e["gt_mm"]])
    e["pass_erf_s2"] = (e["bias_corr"].abs() <= t).astype(int)
    e["pass_erf_s2"] = e["pass_erf_s2"].where(e["bias_corr"].notna(), -1)
    zt = np.array([tol(g) for g in z2["gt_mm"]])
    z2 = z2.copy()
    z2["pass_zer_s2"] = (z2["bias_corr"].abs() <= zt).astype(int)
    m = e[["camera", "photo_id", "hole_id", "gt_mm", "d_erf_mm", "bias_corr",
           "pass_erf_s2"]].merge(
        z2[["camera", "photo_id", "hole_id", "bias_corr", "pass_zer_s2"]],
        on=["camera", "photo_id", "hole_id"], suffixes=("_erf", "_zer"))
    m["camera"] = m["camera"].map(CAM_LABEL)
    flips = m[m["pass_erf_s2"] != m["pass_zer_s2"]]
    up = flips[flips["pass_erf_s2"] == 1]
    down = flips[flips["pass_erf_s2"] == 0]
    failed = m[m["pass_erf_s2"] == -1]
    print(f"\n=== LUBANG BERBALIK (ERF+scale2 vs ZERNIKE+scale2) ===")
    print(f"fail->pass (ERF menyelamatkan): {len(up)}")
    print(up[["camera", "photo_id", "hole_id", "gt_mm", "bias_corr_erf",
              "bias_corr_zer"]].to_string(index=False,
              formatters={"bias_corr_erf": "{:+.4f}".format,
                          "bias_corr_zer": "{:+.4f}".format}))
    print(f"\npass->fail (ERF merusak): {len(down)}")
    print(down[["camera", "photo_id", "hole_id", "gt_mm", "bias_corr_erf",
                "bias_corr_zer"]].to_string(index=False,
                formatters={"bias_corr_erf": "{:+.4f}".format,
                            "bias_corr_zer": "{:+.4f}".format}))
    print(f"\nERF gagal fit (dihitung fail): {len(failed)}")
    if len(failed):
        print(failed[["camera", "photo_id", "hole_id", "gt_mm"]].to_string(index=False))
    m.to_csv(f"{OUT}/erf_vs_zernike_percrop{SUFFIX}.csv", index=False)
    base.to_csv(f"{OUT}/erf_scored_base{SUFFIX}.csv", index=False)
    print(f"\n-> {OUT}/erf_vs_zernike_percrop{SUFFIX}.csv")


if __name__ == "__main__":
    main()
