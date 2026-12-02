#!/usr/bin/env python3
"""Workstream 4 — kuantifikasi rata-rata N foto (N=1..4) per lubang, EDSR_x4.

Murni analisis CSV yang sudah ada; tanpa pemrosesan citra, tanpa GPU, tanpa load .pth.
Sumber: ~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv
Rujukan desain: wu_temporal/wu_temporal_analysis.py (jangan diubah), lapis4_fit.py
baris 59-84 (fit scale2 OLS bias = a + b*GT, leave-one-photo-out).

Desain (dipilih konservatif, dicatat di REPORT.md):
- Satuan penilaian setelah rata-rata = PER LUBANG (11/kamera, 88 total).
  Untuk tiap N, semua subset ukuran N dari foto yang ada dienumerasi
  (C(4,N); X3 hanya 2 foto -> N maks 2). Metrik agregat dihitung atas
  SEMUA unit (lubang x subset): Bias/MAE/SD/MaxAE atas bias rata-rata subset,
  dan pass ekspektasi = jumlah lubang yang diharapkan lolos
  = sum_lubang P(subset lolos | lubang)  (pecahan, /11 per kamera, /88 total).
  Sebagai pelengkap deterministik: pass_firstN = pass dari subset N foto
  pertama (photo_id menaik) — bilangan bulat /11; untuk N=P ini = pass
  gabungan semua foto (sama seperti wu_temporal).
- Konvensi lolos: |bias| < tol (KETAT), mengikuti kolom `pass` file sumber
  (bukan <= seperti metrics() di lapis4_fit.py). GT<5 -> 0.05; 5-10 -> 0.10;
  >10 -> 0.20 mm.
- scale2 HELD-OUT (correct-then-average, per foto): tiap foto p dikoreksi
  dengan fit (a,b) OLS dari foto-foto LAIN kamera+metode yang sama
  (leave-one-photo-out, definisi yang sama persis dengan validasi paper10:
  satu foto dikeluarkan, foto lain dari lubang yang sama BOLEH masuk fit).
  Diameter terkoreksi tiap foto lalu dirata-rata per subset. Untuk N=1 ini
  persis sama dengan held-out lapis4 (validasi: harus mereproduksi 280/330
  ZERNIKE_LS). Untuk N=4 tidak ada kebocoran: tidak ada foto yang dipakai
  untuk memfit koreksinya sendiri. Alternatif average-then-correct DITOLAK
  karena untuk N=P tidak ada foto training tersisa.
- scale2 IN-SAMPLE (fit semua foto) hanya sebagai pembanding optimisme;
  angka headline selalu held-out.
- Ekstrapolasi N: (1) regresi SD^2(N) = S_between^2 + S_within^2/N atas
  N=1..4 -> plafon SD saat N->inf dan N* agar SD < target; (2) per lubang,
  N* agar galat acak (s/sqrt(N), s = SD antar foto lubang itu) masuk ke
  dalam margin (tol - |bias mean|), kriteria 1-sigma; lubang dengan
  |bias mean| >= tol TIDAK PERNAH lolos pada N berapapun (plafon N->inf).
  Semua ini dilabeli EKSTRAPOLASI, bukan hasil ukur.
"""
import itertools
import json

import numpy as np
import pandas as pd

SRC = "/home/hatch/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"
OUTDIR = "/home/hatch/workspace/residual_spread/temporal_avg"
SHORT = {"webcam_1080": "1080", "webcam_2K": "2K", "webcam_4K": "4K",
         "webcam_4K_44cm": "44cm", "webcam_720": "720"}

GT = {"L01": 14.23, "L02": 15.4, "L03": 3.4, "L04": 6.4, "L05": 13.26,
      "L06": 7.29, "L07": 10.30, "L08": 10.87, "L09": 5.4, "L10": 8.3, "L11": 12.3}


def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)


def ols_ab(gt, bias):
    X = np.column_stack([np.ones_like(gt, dtype=float), gt.astype(float)])
    coef, *_ = np.linalg.lstsq(X, bias.astype(float), rcond=None)
    return float(coef[0]), float(coef[1])


def main():
    df = pd.read_csv(SRC)
    df = df[(df["mode"] == "EDSR_x4") & (df["method"].isin(["MIC_PY", "ZERNIKE_LS"]))].copy()
    assert len(df) == 330 * 2, f"expected 660 rows, got {len(df)}"
    df["tol"] = df["gt_mm"].map(tol)
    # validasi: kolom pass file = aturan ketat |bias| < tol
    assert ((df["bias_mm"].abs() < df["tol"]).astype(int) == df["pass"]).all()
    df = df.sort_values(["camera", "method", "hole_id", "photo_id"])

    # ---- koreksi scale2 per foto: held-out LOPO dan in-sample ----
    # PENTING: semua agregasi memakai kolom bias_mm yang tersimpan (bukan
    # diameter-gt hasil pengurangan float), supaya baris batas
    # |bias| == tol konsisten dengan kolom `pass` file sumber. Contoh:
    # X3 MIC_PY L01 foto 1795253041343: diameter 14.43 - GT 14.23 =
    # 0.19999999999999929 dalam float (< 0.20) padahal bias_mm tersimpan
    # 0.2000 dan pass=0. Memakai diameter akan salah menghitung 19/22.
    df["bias_corr_held"] = np.nan
    df["bias_corr_ins"] = np.nan
    fits = {}  # (camera, method) -> dict with full-fit a,b and per-photo LOPO a,b
    for (cam, method), g in df.groupby(["camera", "method"]):
        photos = sorted(g["photo_id"].unique())
        a_full, b_full = ols_ab(g["gt_mm"].values, g["bias_mm"].values)
        corr_ins = g["bias_mm"].values - (a_full + b_full * g["gt_mm"].values)
        df.loc[g.index, "bias_corr_ins"] = corr_ins
        lopo = {}
        for p in photos:
            tr = g[g["photo_id"] != p]
            a_p, b_p = ols_ab(tr["gt_mm"].values, tr["bias_mm"].values)
            lopo[p] = (a_p, b_p)
            m = g["photo_id"] == p
            df.loc[g.index[m], "bias_corr_held"] = (
                g.loc[m, "bias_mm"].values
                - (a_p + b_p * g.loc[m, "gt_mm"].values))
        fits[(cam, method)] = dict(a_full=a_full, b_full=b_full, lopo=lopo,
                                   photos=photos)
    assert df["bias_corr_held"].notna().all() and df["bias_corr_ins"].notna().all()

    variants = [("raw", "bias_mm"),
                ("scale2_held", "bias_corr_held"),
                ("scale2_ins", "bias_corr_ins")]
    summary_rows, hole_rows, flip_rows, extra_rows = [], [], [], []

    for (cam, method), g in df.groupby(["camera", "method"]):
        photos = sorted(g["photo_id"].unique())
        P = len(photos)
        holes = sorted(g["hole_id"].unique())
        assert holes == [f"L{i:02d}" for i in range(1, 12)]
        gt_map = {h: g[g["hole_id"] == h]["gt_mm"].iloc[0] for h in holes}
        # matriks diameter per lubang x foto, per varian
        for vname, col in variants:
            piv = g.pivot(index="hole_id", columns="photo_id", values=col)
            piv = piv[photos]  # urut photo_id menaik
            base = g.pivot(index="hole_id", columns="photo_id", values="pass")
            base = base[photos]
            photo_pass_count = {h: int(base.loc[h].sum()) for h in holes}
            # per-lubang: mean bias semua foto + SD antar foto (untuk ekstrapolasi)
            mean_bias_h = {h: float(piv.loc[h].mean()) for h in holes}
            within_sd_h = {h: float(piv.loc[h].std(ddof=1)) if P > 1 else 0.0
                           for h in holes}
            for N in range(1, P + 1):
                subsets = list(itertools.combinations(range(P), N))
                n_sub = len(subsets)
                firstN = tuple(range(N))
                # bias tiap unit (lubang, subset)
                unit_bias, unit_pass = [], []
                per_hole = {}
                for h in holes:
                    t = tol(gt_map[h])
                    vals = piv.loc[h].values.astype(float)
                    b_sub = np.array([vals[list(s)].mean() for s in subsets])
                    p_sub = (np.abs(b_sub) < t)
                    unit_bias.append(b_sub)
                    unit_pass.append(p_sub)
                    first_pass = bool(abs(vals[list(firstN)].mean()) < t)
                    per_hole[h] = dict(mean_bias=float(b_sub.mean()),
                                       sd_bias=float(b_sub.std(ddof=1)) if len(b_sub) > 1 else 0.0,
                                       pass_frac=float(p_sub.mean()),
                                       pass_firstN=int(first_pass))
                    hole_rows.append(dict(
                        camera=SHORT.get(cam, cam), camera_full=cam, method=method,
                        variant=vname, hole_id=h, gt_mm=gt_map[h], tol_mm=t, N=N,
                        n_subsets=n_sub, mean_bias=per_hole[h]["mean_bias"],
                        sd_bias_over_subsets=per_hole[h]["sd_bias"],
                        pass_frac=per_hole[h]["pass_frac"],
                        pass_firstN=per_hole[h]["pass_firstN"],
                        photo_pass_count=photo_pass_count[h], n_photos=P))
                ub = np.concatenate(unit_bias)
                up = np.concatenate(unit_pass)
                pass_exp = float(sum(per_hole[h]["pass_frac"] for h in holes))
                pass_first = int(sum(per_hole[h]["pass_firstN"] for h in holes))
                summary_rows.append(dict(
                    camera=SHORT.get(cam, cam), camera_full=cam, method=method,
                    variant=vname, N=N, n_photos=P, n_subsets_per_hole=n_sub,
                    n_units=len(ub), mean_bias=float(ub.mean()),
                    MAE=float(np.abs(ub).mean()), SD=float(ub.std(ddof=1)),
                    MaxAE=float(np.abs(ub).max()),
                    pass_expected_holes=round(pass_exp, 4),
                    pass_expected_rate=round(pass_exp / 11, 4),
                    pass_firstN_holes=pass_first,
                    pass_firstN_rate=round(pass_first / 11, 4)))
            # ---- flips + ekstrapolasi per lubang (varian ini) ----
            for h in holes:
                t = tol(gt_map[h])
                mb, s = mean_bias_h[h], within_sd_h[h]
                margin = t - abs(mb)
                if margin <= 0:
                    n_star, ceil_pass = np.inf, 0
                else:
                    n_star = int(np.ceil((s / margin) ** 2)) if s > 0 else 1
                    ceil_pass = 1
                flip = (photo_pass_count[h] < P) and (abs(mb) < t)
                flip_fail = (photo_pass_count[h] == P) and (abs(mb) >= t)
                flip_rows.append(dict(
                    camera=SHORT.get(cam, cam), camera_full=cam, method=method,
                    variant=vname, hole_id=h, gt_mm=gt_map[h], tol_mm=t,
                    photo_pass_count=photo_pass_count[h], n_photos=P,
                    mean_bias_all=float(mb), within_hole_SD=float(s),
                    margin_mm=round(float(margin), 4),
                    full_set_pass=int(abs(mb) < t),
                    flip_fail_to_pass=int(flip), flip_pass_to_fail=int(flip_fail),
                    N_star_1sigma=(None if np.isinf(n_star) else int(n_star)),
                    N_star_label=("never" if np.isinf(n_star) else str(int(n_star))),
                    ceiling_pass_inf=int(ceil_pass)))
            # ---- ekstrapolasi SD(N): SD^2 = Sb^2 + Sw^2 / N ----
            srows = [r for r in summary_rows
                     if r["camera_full"] == cam and r["method"] == method
                     and r["variant"] == vname]
            Ns = np.array([r["N"] for r in srows], dtype=float)
            SD2 = np.array([r["SD"] for r in srows], dtype=float) ** 2
            X = np.column_stack([np.ones_like(Ns), 1.0 / Ns])
            coef, *_ = np.linalg.lstsq(X, SD2, rcond=None)
            Sb2, Sw2 = float(coef[0]), float(coef[1])
            Sb2_c = max(Sb2, 0.0)  # varian antar lubang tak boleh negatif
            floor_sd = float(np.sqrt(Sb2_c))
            ceil_pass = int(sum(1 for h in holes if abs(mean_bias_h[h]) < tol(gt_map[h])))
            rec = dict(camera=SHORT.get(cam, cam), camera_full=cam, method=method,
                       variant=vname, n_photos=P,
                       SD_between2=round(Sb2, 6), SD_within2=round(Sw2, 6),
                       SD_floor_Ninf_mm=round(floor_sd, 4),
                       pass_ceiling_Ninf_holes=ceil_pass,
                       pass_ceiling_Ninf_rate=round(ceil_pass / 11, 4))
            for target, tname in [(0.025, "0.025"), (0.05, "0.05"), (0.10, "0.10")]:
                # Sb^2 + Sw^2/N < target^2  ->  N > Sw^2/(target^2-Sb^2)
                if Sb2_c >= target ** 2:
                    rec[f"N_star_SD_lt_{tname}"] = "never"
                elif Sw2 <= 0:
                    rec[f"N_star_SD_lt_{tname}"] = 1
                else:
                    rec[f"N_star_SD_lt_{tname}"] = int(np.ceil(
                        Sw2 / (target ** 2 - Sb2_c)))
            extra_rows.append(rec)

    summary = pd.DataFrame(summary_rows).sort_values(
        ["variant", "method", "camera", "N"])
    holes_df = pd.DataFrame(hole_rows).sort_values(
        ["variant", "method", "camera", "hole_id", "N"])
    flips = pd.DataFrame(flip_rows).sort_values(["variant", "method", "camera", "hole_id"])
    extra = pd.DataFrame(extra_rows).sort_values(["variant", "method", "camera"])
    summary.to_csv(f"{OUTDIR}/temporal_avg_summary.csv", index=False)
    holes_df.to_csv(f"{OUTDIR}/temporal_avg_per_hole.csv", index=False)
    flips.to_csv(f"{OUTDIR}/temporal_avg_flips.csv", index=False)
    extra.to_csv(f"{OUTDIR}/temporal_avg_extrapolation.csv", index=False)
    json.dump({f"{c}|{m}": {k: (v if k != "lopo" else {str(kk): vv for kk, vv in v.items()})
                             for k, v in d.items()}
               for (c, m), d in fits.items()},
              open(f"{OUTDIR}/scale2_fits_used.json", "w"), indent=2, default=float)

    # ---- MODEL foto-baru (normal): ekstrapolasi jujur ke N>4 ----
    # Enumerasi subset meremehkan varians rata-rata N foto BARU: subset-subset
    # berbagi foto yang sama (koreksi populasi-hingga (P-N)/(P-1); di N=P
    # varians antar-subset = 0 menurut konstruksi). Model ini menganggap foto
    # baru sebagai tarikan exchangeable dengan mean sistematis mu_h dan SD
    # antar-foto s_h per lubang (diestimasi dari P foto yang ada):
    #   bias rata-rata N foto ~ Normal(mu_h, s_h^2 / N).
    # Maka P(lolos|h,N) dan SD(N) total = sqrt(Var_h(mu_h) + mean_h(s_h^2)/N)
    # dapat dihitung untuk N=1..8. Ini EKSTRAPOLASI berbasis asumsi
    # exchangeability, bukan hasil ukur foto ke-5..8.
    from math import erf, exp, pi, sqrt as msqrt

    def Phi(x):
        return 0.5 * (1.0 + erf(x / msqrt(2.0)))

    model_rows = []
    for (cam, method), g in df.groupby(["camera", "method"]):
        photos = sorted(g["photo_id"].unique())
        P = len(photos)
        holes = sorted(g["hole_id"].unique())
        for vname, col in variants:
            piv = g.pivot(index="hole_id", columns="photo_id", values=col)[photos]
            mu = np.array([piv.loc[h].mean() for h in holes])
            s = np.array([piv.loc[h].std(ddof=1) if P > 1 else 0.0 for h in holes])
            tols = np.array([tol(g[g["hole_id"] == h]["gt_mm"].iloc[0]) for h in holes])
            var_mu = float(np.var(mu, ddof=1))
            mean_s2 = float(np.mean(s ** 2))
            for N in range(1, 17):
                sd_n = float(msqrt(var_mu + mean_s2 / N))
                p_pass, mae_n = 0.0, 0.0
                for mu_h, s_h, t in zip(mu, s, tols):
                    sig = s_h / msqrt(N) if s_h > 0 else 0.0
                    if sig == 0.0:
                        p_pass += 1.0 if abs(mu_h) < t else 0.0
                        mae_n += abs(mu_h)
                    else:
                        p_pass += Phi((t - mu_h) / sig) - Phi((-t - mu_h) / sig)
                        mae_n += (sig * msqrt(2.0 / pi) * exp(-mu_h ** 2 / (2 * sig ** 2))
                                  + mu_h * (2 * Phi(mu_h / sig) - 1))
                model_rows.append(dict(
                    camera=SHORT.get(cam, cam), camera_full=cam, method=method,
                    variant=vname, N=N, n_photos_data=P,
                    model_SD_mm=round(sd_n, 4), model_MAE_mm=round(float(mae_n / 11), 4),
                    model_pass_expected_holes=round(float(p_pass), 2),
                    model_pass_rate=round(float(p_pass / 11), 4)))
    model_df = pd.DataFrame(model_rows).sort_values(["variant", "method", "camera", "N"])
    model_df.to_csv(f"{OUTDIR}/temporal_avg_model.csv", index=False)

    # ---- VALIDASI silang terhadap hasil yang sudah ada ----
    print("=== VALIDASI ===")
    comp = pd.read_csv("/home/hatch/workspace/paper10_techniques/paper10_comparison.csv")
    comp["cam_s"] = comp["camera"].map(lambda c: SHORT.get(c, c))
    # N=1 raw: harus = baseline per baris (MAE/pass)
    for _, r in comp.iterrows():
        for method, mcol, pcol in [("MIC_PY", "MIC_PY_base_MAE", "MIC_PY_base_pass"),
                                   ("ZERNIKE_LS", "ZERNIKE_base_MAE", "ZERNIKE_base_pass")]:
            s = summary[(summary.camera == r["cam_s"]) & (summary.method == method)
                        & (summary.variant == "raw") & (summary.N == 1)].iloc[0]
            exp_pass_rows = int(round(s["pass_expected_holes"] * s["n_photos"]))
            ok = abs(s["MAE"] - r[mcol]) < 0.0015 and exp_pass_rows == int(r[pcol])
            print(f"N=1 raw {r['cam_s']:5s} {method:10s} MAE {s['MAE']:.4f} vs {r[mcol]:.4f} "
                  f"pass {exp_pass_rows}/{int(r['n'])} vs {int(r[pcol])} -> {'OK' if ok else 'CEK!'}")
    # N=1 scale2_held: harus = held-out lapis4 / paper10 scale2_ZER_pass (total 280/330)
    for method, pcol in [("MIC_PY", "scale2_MIC_pass"), ("ZERNIKE_LS", "scale2_ZER_pass")]:
        tot = 0
        for _, r in comp.iterrows():
            s = summary[(summary.camera == r["cam_s"]) & (summary.method == method)
                        & (summary.variant == "scale2_held") & (summary.N == 1)].iloc[0]
            pr = int(round(s["pass_expected_holes"] * s["n_photos"]))
            tot += pr
            print(f"N=1 scale2_held {r['cam_s']:5s} {method:10s} pass {pr} vs {int(r[pcol])} "
                  f"-> {'OK' if pr == int(r[pcol]) else 'CEK!'}")
        print(f"N=1 scale2_held {method} TOTAL {tot}/330 (target paper10: "
              f"{int(comp[pcol].sum())})")
    # N=P raw deterministik: harus = wu_temporal mean_holes_pass / mean_SD
    wu = pd.read_csv("/home/hatch/workspace/paper10_techniques/wu_temporal/wu_temporal_results.csv")
    wu = wu[wu["mode"] == "EDSR_x4"]
    wu["cam_s"] = wu["camera"].map(lambda c: SHORT.get(c, c))
    for _, r in wu.iterrows():
        s = summary[(summary.camera == r["cam_s"]) & (summary.method == r["method"])
                    & (summary.variant == "raw") & (summary.N == int(r["n_photo_pairs"] // 11))].iloc[0]
        ok = (s["pass_firstN_holes"] == int(r["mean_holes_pass"])
              and abs(s["SD"] - r["mean_SD"]) < 0.002)
        print(f"N=max raw {r['cam_s']:5s} {r['method']:10s} lubang {s['pass_firstN_holes']} "
              f"vs {int(r['mean_holes_pass'])} SD {s['SD']:.4f} vs {r['mean_SD']:.4f} -> {'OK' if ok else 'CEK!'}")
    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print("TOTAL pass ekspektasi /88 per (varian, metode, N):")
    tot = summary.groupby(["variant", "method", "N"])["pass_expected_holes"].sum().reset_index()
    print(tot.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print()
    print("TOTAL pass deterministik firstN /88 (N=P = semua foto):")
    tot2 = summary.groupby(["variant", "method", "N"])["pass_firstN_holes"].sum().reset_index()
    print(tot2.to_string(index=False))
    print()
    print("TOTAL SEBANDING /88 (X3 hanya punya 2 foto -> untuk N>2 dipakai nilai N=2-nya):")
    for (variant, method), gg in summary.groupby(["variant", "method"]):
        for N in [1, 2, 3, 4]:
            tot_e = tot_f = 0.0
            for cam in sorted(gg["camera"].unique()):
                gcam = gg[gg["camera"] == cam]
                n_use = min(N, int(gcam["n_photos"].iloc[0]))
                row = gcam[gcam["N"] == n_use].iloc[0]
                tot_e += row["pass_expected_holes"]
                tot_f += row["pass_firstN_holes"]
            print(f"  {variant:12s} {method:10s} N={N}: expected {tot_e:5.2f}/88 "
                  f"({tot_e / 88 * 100:4.1f}%)  firstN {int(tot_f)}/88 ({tot_f / 88 * 100:4.1f}%)")
    print()
    print("PLAFON N->inf (lubang dgn |mean bias semua foto| < tol) /88 per (varian, metode):")
    print(extra.groupby(["variant", "method"])["pass_ceiling_Ninf_holes"].sum().to_string())
    print()
    print()
    print("MODEL foto-baru: total pass ekspektasi /88 dan SD rata-rata per (varian, metode, N):")
    print(model_df.groupby(["variant", "method", "N"]).agg(
        model_pass_total=("model_pass_expected_holes", "sum"),
        model_SD_mean=("model_SD_mm", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
