"""Wu 2026 temporal fusion test (Section 6.3: Kalman filter, first-order constant model A=1, H=1).
CPU only, no .pth loading. Reads measurements_sr_tuned.csv only; writes results in this dir.
Modes: EDSR_x4, BICUBIC_x4_TUNED. Methods: MIC_PY, ZERNIKE_LS.
Per (camera, hole): (a) simple mean over photos, (b) 1D Kalman over photos ordered by photo_id.
Kalman params: Q = 0.0001 mm^2 (Wu 2026 Sec 6.3 value, small random walk).
R = data-driven: median of per-hole variances of diameter_mm across photos, per (camera, mode, method).
Init: x0 = first measurement, P0 = R.
Tolerance: GT<5 -> +-0.05; 5<=GT<=10 -> +-0.1; GT>10 -> +-0.2 mm.
"""
import numpy as np
import pandas as pd

SRC = "/home/hatch/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"
OUTDIR = "/home/hatch/workspace/paper10_techniques/wu_temporal"
Q = 0.0001  # mm^2, Wu 2026 Sec 6.3

def tol(gt):
    if gt < 5:
        return 0.05
    if gt <= 10:
        return 0.1
    return 0.2

df = pd.read_csv(SRC)
df = df[df["mode"].isin(["EDSR_x4", "BICUBIC_x4_TUNED"]) & df["method"].isin(["MIC_PY", "ZERNIKE_LS"])].copy()
df["tol"] = df["gt_mm"].map(tol)
# recompute pass from tolerance to be safe (must match file's pass column).
# File uses STRICT inequality: |bias| == tol counts as FAIL (5 boundary rows in 53,460).
df["pass_calc"] = (df["bias_mm"].abs() < df["tol"]).astype(int)
assert (df["pass_calc"] == df["pass"]).all(), "pass column mismatch vs tolerance rule"
df = df.sort_values(["camera", "mode", "method", "hole_id", "photo_id"])

rows, hole_rows = [], []
for (cam, mode, method), g in df.groupby(["camera", "mode", "method"]):
    # ---- baseline per-photo ----
    n_photo = len(g)
    base_mae = g["bias_mm"].abs().mean()
    base_sd = g["bias_mm"].std(ddof=1)
    base_meanbias = g["bias_mm"].mean()
    base_pass = int(g["pass"].sum())
    base_pass_rate = g["pass"].mean()

    # ---- R estimation: median per-hole variance across photos ----
    per_hole_var = g.groupby("hole_id")["diameter_mm"].var(ddof=1)
    R = float(per_hole_var.median())
    within_sd_median = float(np.sqrt(per_hole_var).median())

    # ---- per-hole combined ----
    for hole, gh in g.groupby("hole_id"):
        gh = gh.sort_values("photo_id")
        gt = gh["gt_mm"].iloc[0]
        t = tol(gt)
        z = gh["diameter_mm"].values
        # (a) simple mean
        mean_d = z.mean()
        mean_bias = mean_d - gt
        mean_pass = int(abs(mean_bias) < t)
        # (b) Kalman, A=1 H=1, x0=z0, P0=R
        x, P = z[0], R
        for zi in z[1:]:
            P_pred = P + Q
            K = P_pred / (P_pred + R)
            x = x + K * (zi - x)
            P = (1 - K) * P_pred
        kal_bias = x - gt
        kal_pass = int(abs(kal_bias) < t)
        hole_rows.append(dict(camera=cam, mode=mode, method=method, hole_id=hole,
                              gt_mm=gt, tol_mm=t, n_photos=len(z),
                              photo_pass_count=int(gh["pass"].sum()),
                              photo_mean_bias=gh["bias_mm"].mean(),
                              mean_diam=mean_d, mean_bias=mean_bias, mean_pass=mean_pass,
                              kalman_diam=x, kalman_bias=kal_bias, kalman_pass=kal_pass))

    h = pd.DataFrame([r for r in hole_rows if r["camera"] == cam and r["mode"] == mode and r["method"] == method])
    assert len(h) == 11
    rows.append(dict(
        camera=cam, mode=mode, method=method,
        n_photo_pairs=n_photo, n_holes=11,
        base_mean_bias=base_meanbias, base_MAE=base_mae, base_SD=base_sd,
        base_pass=base_pass, base_pass_rate=base_pass_rate,
        R_mm2=R, within_hole_SD_median_mm=within_sd_median, Q_mm2=Q,
        mean_mean_bias=h["mean_bias"].mean(), mean_MAE=h["mean_bias"].abs().mean(),
        mean_SD=h["mean_bias"].std(ddof=1), mean_holes_pass=int(h["mean_pass"].sum()),
        mean_pass_rate_holes=h["mean_pass"].mean(),
        kal_mean_bias=h["kalman_bias"].mean(), kal_MAE=h["kalman_bias"].abs().mean(),
        kal_SD=h["kalman_bias"].std(ddof=1), kal_holes_pass=int(h["kalman_pass"].sum()),
        kal_pass_rate_holes=h["kalman_pass"].mean(),
    ))

res = pd.DataFrame(rows).sort_values(["mode", "method", "camera"])
holes = pd.DataFrame(hole_rows).sort_values(["mode", "method", "camera", "hole_id"])
res.to_csv(f"{OUTDIR}/wu_temporal_results.csv", index=False)
holes.to_csv(f"{OUTDIR}/wu_temporal_per_hole.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 50)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print()
print("=== FLIPS (not all photos passed, combined passes) / STILL FAIL ===")
for (cam, mode, method), h in holes.groupby(["camera", "mode", "method"]):
    flip_mean = h[(h["photo_pass_count"] < h["n_photos"]) & (h["mean_pass"] == 1)]["hole_id"].tolist()
    flip_kal = h[(h["photo_pass_count"] < h["n_photos"]) & (h["kalman_pass"] == 1)]["hole_id"].tolist()
    fail_mean = h[h["mean_pass"] == 0]["hole_id"].tolist()
    fail_kal = h[h["kalman_pass"] == 0]["hole_id"].tolist()
    print(f"{cam} {mode} {method}: flip-mean={flip_mean} flip-kal={flip_kal} fail-mean={fail_mean} fail-kal={fail_kal}")
print()
print("=== mean bias: baseline per-photo vs combined (must be ~identical) ===")
print(res[["camera", "mode", "method", "base_mean_bias", "mean_mean_bias", "kal_mean_bias"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print()
print("=== SD shrink: baseline per-photo SD vs combined SD ===")
print(res[["camera", "mode", "method", "base_SD", "mean_SD", "kal_SD"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
