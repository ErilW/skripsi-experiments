"""Apakah SR memperbaiki SETELAH rata-rata temporal + kalibrasi scale2?
Prosedur SAMA seperti workstream 4 residual_spread (temporal_avg_analysis.py):
per mode x metode x kamera, LOPO fit bias = a + b*GT di foto lain, koreksi foto
yang ditahan, lalu rata-rata diameter terkoreksi per lubang dan skor lolos per
lubang (/88). Pembanding per baris /330 juga dihitung. Toleransi: GT<5 -> 0.05,
5-10 -> 0.1, >10 -> 0.2.
"""
import numpy as np
import pandas as pd

SRC = "/home/hatch/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"
OUT = "/home/hatch/workspace/residual_spread/sr_after_temporal.csv"
MODES = ["BICUBIC_x4_TUNED", "EDSR_x4", "HAT-S_x4", "HAT-M_x4", "RealESRGAN_x4"]
METHODS = ["MIC_PY", "ZERNIKE_LS"]


def tol(gt):
    if gt < 5:
        return 0.05
    if gt <= 10:
        return 0.1
    return 0.2


df = pd.read_csv(SRC)
df = df[df["mode"].isin(MODES) & df["method"].isin(METHODS)].copy()
df["tol"] = df["gt_mm"].map(tol)

rows = []
for (mode, method, camera), g in df.groupby(["mode", "method", "camera"]):
    photos = sorted(g["photo_id"].unique())
    g = g.copy()
    g["d_corr"] = np.nan
    for p in photos:
        train = g[g["photo_id"] != p]
        test = g["photo_id"] == p
        # fit bias = a + b*GT (least squares) on other photos
        coef = np.polyfit(train["gt_mm"].values, train["bias_mm"].values, 1)
        b_slope, a_inter = coef[0], coef[1]
        g.loc[test, "d_corr"] = (
            g.loc[test, "diameter_mm"].values
            - (a_inter + b_slope * g.loc[test, "gt_mm"].values)
        )
    # per-row pass (LOPO corrected)
    g["pass_row"] = (g["d_corr"] - g["gt_mm"]).abs() <= g["tol"]
    # per-hole: average corrected diameters across photos, then pass
    per_hole = (
        g.groupby("hole_id")
        .agg(d_avg=("d_corr", "mean"), gt=("gt_mm", "first"), t=("tol", "first"))
        .reset_index()
    )
    per_hole["pass_hole"] = (per_hole["d_avg"] - per_hole["gt"]).abs() <= per_hole["t"]
    rows.append({
        "mode": mode, "method": method, "camera": camera,
        "n_photos": len(photos),
        "pass_row": int(g["pass_row"].sum()), "n_row": len(g),
        "mae_row": float((g["d_corr"] - g["gt_mm"]).abs().mean()),
        "pass_hole": int(per_hole["pass_hole"].sum()), "n_hole": len(per_hole),
        "mae_hole": float((per_hole["d_avg"] - per_hole["gt"]).abs().mean()),
    })

res = pd.DataFrame(rows)
tot = res.groupby(["mode", "method"]).agg(
    pass_row=("pass_row", "sum"), n_row=("n_row", "sum"),
    pass_hole=("pass_hole", "sum"), n_hole=("n_hole", "sum"),
    mae_row=("mae_row", "mean"), mae_hole=("mae_hole", "mean"),
).reset_index()
print(tot.to_string(index=False))
print()
print(res.pivot_table(index=["mode", "method"], columns="camera",
                      values="pass_hole", aggfunc="sum").to_string())
res.to_csv(OUT, index=False)
tot.to_csv("/home/hatch/workspace/residual_spread/sr_after_temporal_totals.csv",
           index=False)
print("\nsaved:", OUT)
