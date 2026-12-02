#!/usr/bin/env python3
"""Workstream 3 — LANGKAH 3: analisis.
(1) Kontrol: NOCORR vs baseline measurements_sr_tuned.csv (harus ~identik).
(2) Metrik Bias/MAE/SD/MaxAE/pass per kamera x metode x kondisi
    (NOCORR/FLAT) x scale2 (tanpa / LOPO leave-one-photo-out).
(3) SD per lubang (antar foto) — apakah koreksi menurunkan sebaran.
(4) Seberapa besar diameter bergerak akibat koreksi (|Δd| FLAT-NOCORR).
Output: flatfield_summary.csv, flatfield_perhole_sd.csv,
        flatfield_paired_delta.csv, flatfield_control_check.txt
"""
import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace"
OUT = f"{BASE}/residual_spread/flatfield"
GT = {'L01': 14.23, 'L02': 15.4, 'L03': 3.4, 'L04': 6.4, 'L05': 13.26,
      'L06': 7.29, 'L07': 10.30, 'L08': 10.87, 'L09': 5.4, 'L10': 8.3,
      'L11': 12.3}

def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)

def metrics(bias, gt):
    bias = np.asarray(bias, float); gt = np.asarray(gt, float)
    ok = np.isfinite(bias)
    bias, gt = bias[ok], gt[ok]
    t = np.array([tol(g) for g in gt])
    return {"n": int(len(bias)), "n_nan": int((~ok).sum()),
            "bias": float(bias.mean()), "MAE": float(np.abs(bias).mean()),
            "SD": float(bias.std(ddof=1)) if len(bias) > 1 else float("nan"),
            "MaxAE": float(np.abs(bias).max()),
            "pass": int((np.abs(bias) <= t).sum())}

def feats(gt):
    gt = np.asarray(gt, float)
    return np.column_stack([np.ones_like(gt), gt])

def lopo_bias(g):
    """g: DataFrame satu (mode,method,camera) dengan kolom photo_id,
    gt_mm, bias_mm. Kembalikan Series bias terkoreksi scale2 LOPO,
    TERINDEKS pada index asli g (agar assignment via .loc selaras)."""
    out = pd.Series(np.nan, index=g.index, dtype=float)
    for ph in sorted(g["photo_id"].unique()):
        tr = g[g["photo_id"] != ph]; te = g[g["photo_id"] == ph]
        coef, *_ = np.linalg.lstsq(feats(tr["gt_mm"].values),
                                   tr["bias_mm"].values.astype(float), rcond=None)
        pred = feats(te["gt_mm"].values) @ coef
        out.loc[te.index] = te["bias_mm"].values.astype(float) - pred
    return out

def main():
    df = pd.read_csv(f"{OUT}/flatfield_measurements.csv")
    base = pd.read_csv(f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
    lines = []
    # ---- (1) kontrol ----
    for mymode, basemode in [("EDSR_x4_NOCORR", "EDSR_x4"),
                             ("BICUBIC_x4_NOCORR", "BICUBIC_x4_TUNED")]:
        mine = df[df["mode"] == mymode]
        b = base[(base["mode"] == basemode)
                 & (base["method"].isin(["MIC_PY", "ZERNIKE_LS"]))].copy()
        b["photo_id"] = b["photo_id"].astype(str)
        mine = mine.copy(); mine["photo_id"] = mine["photo_id"].astype(str)
        mg = mine.merge(b, on=["camera", "photo_id", "hole_id", "method"],
                        suffixes=("_mine", "_base"))
        assert len(mg) == len(mine), (mymode, len(mg), len(mine))
        d = (mg["diameter_mm_mine"] - mg["diameter_mm_base"]).abs()
        pm = (mg["pass_mine"] != mg["pass_base"]).sum()
        lines.append(f"KONTROL {mymode} vs {basemode}: n={len(mg)} "
                     f"max|Dd|={d.max():.4f} mean|Dd|={d.mean():.5f} "
                     f"nan_mine={mine['diameter_mm'].isna().sum()} "
                     f"pass_mismatch={pm}")
        print(lines[-1], flush=True)
    open(f"{OUT}/flatfield_control_check.txt", "w").write("\n".join(lines) + "\n")

    # ---- (2) ringkasan + LOPO ----
    df["bias_mm"] = pd.to_numeric(df["bias_mm"], errors="coerce")
    df["diameter_mm"] = pd.to_numeric(df["diameter_mm"], errors="coerce")
    df["photo_id"] = df["photo_id"].astype(str)
    df["lopo_bias"] = np.nan
    for (mode, method, cam), idx in df.groupby(["mode", "method", "camera"]).groups.items():
        g = df.loc[idx]
        df.loc[idx, "lopo_bias"] = lopo_bias(g)
    rows = []
    for (mode, method), g in sorted(df.groupby(["mode", "method"])):
        for cam, gc in sorted(g.groupby("camera")):
            for label, col in [("tanpa_scale2", "bias_mm"), ("LOPO_scale2", "lopo_bias")]:
                m = metrics(gc[col].values, gc["gt_mm"].values)
                rows.append({"vehicle": "EDSR" if mode.startswith("EDSR") else "RAW",
                             "mode": mode, "method": method, "camera": cam,
                             "scale2": label, **m})
        for label, col in [("tanpa_scale2", "bias_mm"), ("LOPO_scale2", "lopo_bias")]:
            m = metrics(g[col].values, g["gt_mm"].values)
            rows.append({"vehicle": "EDSR" if mode.startswith("EDSR") else "RAW",
                         "mode": mode, "method": method, "camera": "POOLED",
                         "scale2": label, **m})
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{OUT}/flatfield_summary.csv", index=False)

    # ---- (3) SD per lubang ----
    sdrows = []
    for (mode, method), g in sorted(df.groupby(["mode", "method"])):
        for cam, gc in sorted(g.groupby("camera")):
            for label, col in [("tanpa_scale2", "bias_mm"), ("LOPO_scale2", "lopo_bias")]:
                sds = []
                for hole, gh in gc.groupby("hole_id"):
                    v = gh[col].values.astype(float)
                    v = v[np.isfinite(v)]
                    if len(v) > 1:
                        sds.append(v.std(ddof=1))
                sdrows.append({"vehicle": "EDSR" if mode.startswith("EDSR") else "RAW",
                               "mode": mode, "method": method, "camera": cam,
                               "scale2": label, "n_holes": len(sds),
                               "mean_perhole_SD": float(np.mean(sds)),
                               "median_perhole_SD": float(np.median(sds)),
                               "max_perhole_SD": float(np.max(sds))})
    sddf = pd.DataFrame(sdrows)
    sddf.to_csv(f"{OUT}/flatfield_perhole_sd.csv", index=False)

    # ---- (4) paired |Δd| FLAT vs NOCORR ----
    piv = df.pivot_table(index=["camera", "photo_id", "hole_id", "method"],
                         columns="mode", values="diameter_mm")
    pairs = []
    for (em, fm) in [("EDSR_x4_NOCORR", "EDSR_x4_FLAT"),
                     ("BICUBIC_x4_NOCORR", "BICUBIC_x4_FLAT")]:
        if em not in piv or fm not in piv:
            continue
        d = (piv[fm] - piv[em]).dropna()
        pairs.append({"pair": f"{fm} - {em}", "n": len(d),
                      "mean_abs_Dd_mm": float(d.abs().mean()),
                      "max_abs_Dd_mm": float(d.abs().max()),
                      "mean_Dd_mm": float(d.mean()),
                      "frac_gt_0.01mm": float((d.abs() > 0.01).mean()),
                      "frac_gt_0.05mm": float((d.abs() > 0.05).mean())})
        # per kamera
        for cam, dd in d.groupby(level=0):
            pairs.append({"pair": f"{fm} - {em} | {cam}", "n": len(dd),
                          "mean_abs_Dd_mm": float(dd.abs().mean()),
                          "max_abs_Dd_mm": float(dd.abs().max()),
                          "mean_Dd_mm": float(dd.mean()),
                          "frac_gt_0.01mm": float((dd.abs() > 0.01).mean()),
                          "frac_gt_0.05mm": float((dd.abs() > 0.05).mean())})
    pd.DataFrame(pairs).to_csv(f"{OUT}/flatfield_paired_delta.csv", index=False)

    # ---- cetak ringkas headline ----
    pd.set_option("display.width", 250)
    z = summ[(summ["method"] == "ZERNIKE_LS") & (summ["camera"] == "POOLED")]
    print("\n== ZERNIKE_LS POOLED (n=330; X3 n=22) ==")
    print(z[["mode", "scale2", "bias", "MAE", "SD", "MaxAE", "pass"]].to_string(index=False))
    m = summ[(summ["method"] == "MIC_PY") & (summ["camera"] == "POOLED")]
    print("\n== MIC_PY POOLED ==")
    print(m[["mode", "scale2", "bias", "MAE", "SD", "MaxAE", "pass"]].to_string(index=False))
    print("\n== mean per-hole SD (ZERNIKE_LS, tanpa scale2) ==")
    print(sddf[(sddf["method"] == "ZERNIKE_LS")
               & (sddf["scale2"] == "tanpa_scale2")][
        ["mode", "camera", "mean_perhole_SD", "median_perhole_SD"]].to_string(index=False))
    print("\n== paired |Dd| ==")
    print(pd.DataFrame(pairs).to_string(index=False))

if __name__ == "__main__":
    main()
