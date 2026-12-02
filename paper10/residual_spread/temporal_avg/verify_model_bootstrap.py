#!/usr/bin/env python3
"""Verifikasi independen model foto-baru (temporal_avg_model.csv):
parametric bootstrap — tarik rata-rata N foto baru dari Normal(mu_h, s_h^2/N)
per lubang (mu_h, s_h dari temporal_avg_flips.csv: mean_bias_all,
within_hole_SD), 20000 ulangan, seed tetap; bandingkan jumlah lubang lolos
ekspektasi vs nilai analitik Phi di temporal_avg_model.csv.
Juga: bucket N* per lubang dan tabel tren SD subset (scale2_held).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(20261202)
OUT = "/home/hatch/workspace/residual_spread/temporal_avg"
f = pd.read_csv(f"{OUT}/temporal_avg_flips.csv")
m = pd.read_csv(f"{OUT}/temporal_avg_model.csv")

print("=== BOOTSTRAP vs ANALITIK (scale2_held + raw, ZERNIKE_LS) ===")
for variant, N in [("scale2_held", 1), ("scale2_held", 4), ("raw", 4)]:
    tot_boot = tot_ana = 0.0
    for (cam), g in f[f.variant == variant].groupby("camera"):
        mu = g[g.method == "ZERNIKE_LS"]["mean_bias_all"].values
        s = g[g.method == "ZERNIKE_LS"]["within_hole_SD"].values
        t = g[g.method == "ZERNIKE_LS"]["tol_mm"].values
        sim = rng.normal(mu[:, None], (s / np.sqrt(N))[:, None],
                         size=(len(mu), 20000))
        p_boot = (np.abs(sim) < t[:, None]).mean(axis=1).sum()
        tot_boot += p_boot
        ma = m[(m.variant == variant) & (m.method == "ZERNIKE_LS")
               & (m.camera == cam) & (m.N == N)]["model_pass_expected_holes"].iloc[0]
        tot_ana += ma
        print(f"  {variant} N={N} {cam:5s}: bootstrap {p_boot:5.2f} vs analitik {ma:5.2f}")
    print(f"  TOTAL {variant} N={N}: bootstrap {tot_boot:.2f} vs analitik {tot_ana:.2f} "
          f"(selisih {tot_boot - tot_ana:+.2f} lubang)")
    print()

print("=== BUCKET N* scale2_held (176 lubang) ===")
s2 = f[f.variant == "scale2_held"].copy()
nstar = pd.to_numeric(s2["N_star_label"], errors="coerce")
buckets = pd.cut(nstar, [-np.inf, 1, 2, 4, 8, 16, np.inf],
                 labels=["1", "2", "3-4", "5-8", "9-16", ">16"])
print("tanpa 'never':", buckets.value_counts().reindex(
    ["1", "2", "3-4", "5-8", "9-16", ">16"]).to_string())
print("never:", int((s2["N_star_label"] == "never").sum()))
print("per metode:")
print(pd.crosstab(s2["method"], buckets).to_string())
print()
print("lubang N*>16 atau never, scale2_held (margin tipis / bias sistematis sisa):")
big = s2[(s2["N_star_label"] == "never") | (nstar > 16)]
print(big[["camera", "method", "hole_id", "tol_mm", "mean_bias_all",
          "within_hole_SD", "margin_mm", "N_star_label"]].to_string(index=False))
