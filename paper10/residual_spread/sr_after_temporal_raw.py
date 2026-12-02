"""RAW_x1 setelah temporal + scale2 — prosedur SAMA seperti sr_after_temporal.py.
Sumber: fase2_old + fase2_44cm measurements_raw_bicubic.csv (mode RAW_x1).
Valid: scale 1 -> tuned == untuned (kernel 5/5/30 sama seperti kode lama).
"""
import numpy as np
import pandas as pd

METHODS = ["MIC_PY", "ZERNIKE_LS"]


def tol(gt):
    if gt < 5:
        return 0.05
    if gt <= 10:
        return 0.1
    return 0.2


a = pd.read_csv("/home/hatch/workspace/exp_30nov/results/fase2_old/measurements_raw_bicubic.csv")
b = pd.read_csv("/home/hatch/workspace/exp_30nov/results/fase2_44cm/measurements_raw_bicubic_44cm.csv")
df = pd.concat([a[a["mode"] == "RAW_x1"], b[b["mode"] == "RAW_x1"]], ignore_index=True)
df = df[df["method"].isin(METHODS)].copy()
df["tol"] = df["gt_mm"].map(tol)
print("RAW rows:", len(df), "cameras:", sorted(df["camera"].unique().tolist()))

rows = []
for (method, camera), g in df.groupby(["method", "camera"]):
    photos = sorted(g["photo_id"].unique())
    g = g.copy()
    g["d_corr"] = np.nan
    for p in photos:
        train = g[g["photo_id"] != p]
        test = g["photo_id"] == p
        coef = np.polyfit(train["gt_mm"].values, train["bias_mm"].values, 1)
        b_slope, a_inter = coef[0], coef[1]
        g.loc[test, "d_corr"] = (
            g.loc[test, "diameter_mm"].values
            - (a_inter + b_slope * g.loc[test, "gt_mm"].values)
        )
    g["pass_row"] = (g["d_corr"] - g["gt_mm"]).abs() <= g["tol"]
    per_hole = (
        g.groupby("hole_id")
        .agg(d_avg=("d_corr", "mean"), gt=("gt_mm", "first"), t=("tol", "first"))
        .reset_index()
    )
    per_hole["pass_hole"] = (per_hole["d_avg"] - per_hole["gt"]).abs() <= per_hole["t"]
    rows.append({
        "mode": "RAW_x1", "method": method, "camera": camera,
        "n_photos": len(photos),
        "pass_row": int(g["pass_row"].sum()), "n_row": len(g),
        "mae_row": float((g["d_corr"] - g["gt_mm"]).abs().mean()),
        "pass_hole": int(per_hole["pass_hole"].sum()), "n_hole": len(per_hole),
        "mae_hole": float((per_hole["d_avg"] - per_hole["gt"]).abs().mean()),
    })

res = pd.DataFrame(rows)
print(res.groupby("method").agg(
    pass_row=("pass_row", "sum"), n_row=("n_row", "sum"),
    pass_hole=("pass_hole", "sum"), n_hole=("n_hole", "sum")).to_string())
print()
print(res.pivot_table(index="method", columns="camera", values="pass_hole").to_string())
res.to_csv("/home/hatch/workspace/residual_spread/sr_after_temporal_raw.csv", index=False)
print("\nsaved: sr_after_temporal_raw.csv")
