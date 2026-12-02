#!/usr/bin/env python3
"""Workstream 1 — HELD-OUT hibrida Canny->Zernike->LSQ (EDSR_x4).

Protokol LOPO (leave-one-photo-out) per kamera, WAJIB:
  - sigma Canny dipilih HANYA dari foto training (fold lain), TIDAK dari
    foto held-out. Aturan utama (pre-registered): sigma* = MAE training
    terkecil; tie-break: pass training terbesar, lalu sigma terkecil.
    Varian sensitivitas: sigma dipilih by pass training terbesar
    (tie-break MAE terkecil, lalu sigma terkecil).
  - scale2 (bias = a + b*GT) difit HANYA dari foto training pada diameter
    hibrida di sigma* fold itu, diterapkan ke foto held-out.
  - Baseline pembanding ZERNIKE_LS + scale2 dihitung ulang dengan LOPO
    yang sama dari measurements_sr_tuned.csv (harus mereproduksi
    280/330 lapis4/paper10_comparison).

Sumber (read-only, tidak diubah):
  - diameter hibrida: ~/workspace/paper10_techniques/du_canny/canny_zernike_results.csv
    (mode EDSR_x4; 330 crop x 9 sigma; diameter_mm sudah dalam mm,
    konversi mm/px skala 4x dari run_canny_zernike.py)
  - baseline ZERNIKE_LS: ~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv
    (mode EDSR_x4, method ZERNIKE_LS)

Metrik: Bias = mean(bias_mm); MAE = mean|bias|; SD = simpangan baku
sampel (ddof=1) dari bias_mm; MaxAE = max|bias|; pass bila
|bias| <= tol, tol: GT<5 -> 0.05; 5<=GT<=10 -> 0.10; GT>10 -> 0.20.
"""
import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace"
OUT = f"{BASE}/residual_spread/hybrid_canny_zernike"

GT = {'L01': 14.23, 'L02': 15.4, 'L03': 3.4, 'L04': 6.4, 'L05': 13.26,
      'L06': 7.29, 'L07': 10.30, 'L08': 10.87, 'L09': 5.4, 'L10': 8.3,
      'L11': 12.3}
CAM_SHORT = {'IP17': 'IP17', 'X3': 'X3', 'X7': 'X7',
             'webcam_1080': '1080', 'webcam_2K': '2K', 'webcam_4K': '4K',
             'webcam_4K_44cm': '44cm', 'webcam_720': '720'}
SIGMAS = [0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5, 0.65, 0.8]


def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)


def metrics(bias, gt):
    b = np.asarray(bias, float)
    g = np.asarray(gt, float)
    t = np.array([tol(x) for x in g])
    return dict(n=len(b), bias=float(np.mean(b)), mae=float(np.mean(np.abs(b))),
                sd=float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                maxae=float(np.max(np.abs(b))),
                pas=int((np.abs(b) <= t).sum()))


def fit_scale2(gt_tr, bias_tr):
    X = np.column_stack([np.ones_like(gt_tr, dtype=float), gt_tr])
    coef, *_ = np.linalg.lstsq(X, bias_tr, rcond=None)
    return float(coef[0]), float(coef[1])


def choose_sigma(train_df):
    """train_df: kolom sigma, bias_mm. Return (sigma_mae, sigma_pass, per-sigma table)."""
    tab = []
    for s in SIGMAS:
        sub = train_df[train_df['sigma'] == s]
        b = sub['bias_mm'].values.astype(float)
        g = sub['gt_mm'].values.astype(float)
        m = metrics(b, g)
        tab.append(dict(sigma=s, train_mae=m['mae'], train_pass=m['pas'],
                        train_n=m['n']))
    t = pd.DataFrame(tab)
    # aturan utama: MAE min, tie pass max, tie sigma min
    s_mae = t.sort_values(['train_mae', 'train_pass', 'sigma'],
                          ascending=[True, False, True]).iloc[0]['sigma']
    # sensitivitas: pass max, tie MAE min, tie sigma min
    s_pass = t.sort_values(['train_pass', 'train_mae', 'sigma'],
                           ascending=[False, True, True]).iloc[0]['sigma']
    return float(s_mae), float(s_pass), t


def main():
    hyb = pd.read_csv(f"{BASE}/paper10_techniques/du_canny/canny_zernike_results.csv")
    hyb = hyb[hyb['mode'] == 'EDSR_x4'].copy()
    hyb['bias_mm'] = hyb['diameter_mm'] - hyb['gt_mm']
    assert len(hyb) == 330 * 9, len(hyb)
    assert hyb['diameter_mm'].notna().all()

    f4 = pd.read_csv(f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
    base = f4[(f4['mode'] == 'EDSR_x4') & (f4['method'] == 'ZERNIKE_LS')].copy()
    assert len(base) == 330, len(base)

    detail_rows, fold_rows, sens_rows = [], [], []
    # baseline LOPO per-hole (untuk flips + verifikasi 280)
    base_detail = {}
    for cam, g in base.groupby('camera'):
        photos = sorted(g['photo_id'].unique())
        for ph in photos:
            tr, te = g[g['photo_id'] != ph], g[g['photo_id'] == ph]
            a, b = fit_scale2(tr['gt_mm'].values.astype(float),
                              tr['bias_mm'].values.astype(float))
            for _, r in te.iterrows():
                corr = r['bias_mm'] - (a + b * r['gt_mm'])
                base_detail[(cam, ph, r['hole_id'])] = (r['bias_mm'], corr, a, b)

    for cam, g in sorted(hyb.groupby('camera')):
        photos = sorted(g['photo_id'].unique())
        for ph in photos:
            tr, te = g[g['photo_id'] != ph], g[g['photo_id'] == ph]
            s_mae, s_pass, tab = choose_sigma(tr)
            # scale2 fit pada train di sigma* (aturan MAE)
            tr_s = tr[tr['sigma'] == s_mae]
            a, b = fit_scale2(tr_s['gt_mm'].values.astype(float),
                              tr_s['bias_mm'].values.astype(float))
            # varian sensitivitas: scale2 pada train di sigma*_pass
            tr_p = tr[tr['sigma'] == s_pass]
            a_p, b_p = fit_scale2(tr_p['gt_mm'].values.astype(float),
                                  tr_p['bias_mm'].values.astype(float))
            te_s = te[te['sigma'] == s_mae].set_index('hole_id')
            te_p = te[te['sigma'] == s_pass].set_index('hole_id')
            fold_rows.append(dict(camera=cam, camera_short=CAM_SHORT[cam],
                                  held_photo=ph, n_train=len(tr_s),
                                  sigma_star_mae=s_mae, sigma_star_pass=s_pass,
                                  train_mae_at_sigma_mae=float(
                                      tab[tab['sigma'] == s_mae]['train_mae'].iloc[0]),
                                  train_pass_at_sigma_mae=int(
                                      tab[tab['sigma'] == s_mae]['train_pass'].iloc[0]),
                                  a_scale2=a, b_scale2=b,
                                  a_scale2_passrule=a_p, b_scale2_passrule=b_p))
            for hole, r in te_s.iterrows():
                bbias, bcorr, ba, bb = base_detail[(cam, ph, hole)]
                corr = r['bias_mm'] - (a + b * r['gt_mm'])
                detail_rows.append(dict(
                    camera=cam, camera_short=CAM_SHORT[cam], photo_id=ph,
                    hole_id=hole, gt_mm=r['gt_mm'],
                    sigma_star=s_mae, sigma_star_passrule=s_pass,
                    a_scale2=a, b_scale2=b,
                    hybrid_bias_mm=round(float(r['bias_mm']), 4),
                    hybrid_scale2_bias_mm=round(float(corr), 4),
                    hybrid_pass=int(abs(r['bias_mm']) <= tol(r['gt_mm'])),
                    hybrid_scale2_pass=int(abs(corr) <= tol(r['gt_mm'])),
                    hybrid_passrule_scale2_bias_mm=round(
                        float(te_p.loc[hole, 'bias_mm'] - (a_p + b_p * r['gt_mm'])), 4),
                    baseline_bias_mm=round(float(bbias), 4),
                    baseline_scale2_bias_mm=round(float(bcorr), 4),
                    baseline_scale2_pass=int(abs(bcorr) <= tol(r['gt_mm']))))
        # sensitivitas per kamera (aturan pass) — agregat dari detail
        # (dihitung ulang di bawah dari detail_rows; placeholder diisi nanti)

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(f"{OUT}/hybrid_lopo_detail.csv", index=False)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(f"{OUT}/hybrid_lopo_folds.csv", index=False)

    # --- ringkasan per kamera + global ---
    def summ(df_bias, df_gt, label, cam):
        m = metrics(df_bias, df_gt)
        return dict(camera=cam, variant=label, **m)

    variants = [('hybrid_raw', 'hybrid_bias_mm', 'hybrid_pass'),
                ('hybrid_scale2', 'hybrid_scale2_bias_mm', 'hybrid_scale2_pass'),
                ('hybrid_passrule_scale2', 'hybrid_passrule_scale2_bias_mm', None),
                ('baseline_ZERNIKE_raw', 'baseline_bias_mm', None),
                ('baseline_ZERNIKE_scale2', 'baseline_scale2_bias_mm',
                 'baseline_scale2_pass')]
    sum_rows = []
    for cam in sorted(detail['camera'].unique()):
        d = detail[detail['camera'] == cam]
        for label, bcol, pcol in variants:
            m = metrics(d[bcol].values, d['gt_mm'].values)
            if pcol is not None:
                assert m['pas'] == int(d[pcol].sum())
            sum_rows.append(dict(camera=cam, camera_short=CAM_SHORT[cam],
                                 variant=label, **m))
    for label, bcol, pcol in variants:
        m = metrics(detail[bcol].values, detail['gt_mm'].values)
        sum_rows.append(dict(camera='GLOBAL', camera_short='GLOBAL',
                             variant=label, **m))
    summ_df = pd.DataFrame(sum_rows)
    summ_df.to_csv(f"{OUT}/hybrid_lopo_summary.csv", index=False)

    # --- flips hybrid+scale2 (aturan MAE) vs baseline+scale2 ---
    flip_rows = []
    for cam in sorted(detail['camera'].unique()):
        d = detail[detail['camera'] == cam]
        fp = d[(d['baseline_scale2_pass'] == 0) & (d['hybrid_scale2_pass'] == 1)]
        pf = d[(d['baseline_scale2_pass'] == 1) & (d['hybrid_scale2_pass'] == 0)]
        flip_rows.append(dict(
            camera=cam, camera_short=CAM_SHORT[cam],
            n=len(d),
            baseline_scale2_pass=int(d['baseline_scale2_pass'].sum()),
            hybrid_scale2_pass=int(d['hybrid_scale2_pass'].sum()),
            fail_to_pass=int(len(fp)), pass_to_fail=int(len(pf)),
            fail_to_pass_list='; '.join(
                f"{r.hole_id}@{r.photo_id}" for r in fp.itertuples()),
            pass_to_fail_list='; '.join(
                f"{r.hole_id}@{r.photo_id}" for r in pf.itertuples())))
    # flips hybrid RAW (tanpa scale2) vs baseline raw — konteks tambahan
    for cam in sorted(detail['camera'].unique()):
        d = detail[detail['camera'] == cam]
        br = (d['baseline_bias_mm'].abs() <= d['gt_mm'].map(tol)).astype(int)
        fp = d[(br == 0) & (d['hybrid_pass'] == 1)]
        pf = d[(br == 1) & (d['hybrid_pass'] == 0)]
        flip_rows.append(dict(
            camera=cam, camera_short=CAM_SHORT[cam], n=len(d),
            baseline_scale2_pass=int(br.sum()),
            hybrid_scale2_pass=int(d['hybrid_pass'].sum()),
            fail_to_pass=int(len(fp)), pass_to_fail=int(len(pf)),
            fail_to_pass_list='; '.join(
                f"{r.hole_id}@{r.photo_id}" for r in fp.itertuples()),
            pass_to_fail_list='; '.join(
                f"{r.hole_id}@{r.photo_id}" for r in pf.itertuples())))
    flips = pd.DataFrame(flip_rows)
    flips['comparison'] = (['hybrid+scale2 vs baseline+scale2'] * 8
                           + ['hybrid_raw vs baseline_raw'] * 8)
    flips = flips[['comparison', 'camera', 'camera_short', 'n',
                   'baseline_scale2_pass', 'hybrid_scale2_pass',
                   'fail_to_pass', 'pass_to_fail',
                   'fail_to_pass_list', 'pass_to_fail_list']]
    flips.to_csv(f"{OUT}/hybrid_lopo_flips.csv", index=False)

    # --- in-sample referensi (bukan headline): sigma terbaik full-data ---
    ins_rows = []
    for cam, g in sorted(hyb.groupby('camera')):
        best = None
        for s in SIGMAS:
            sub = g[g['sigma'] == s]
            m = metrics(sub['bias_mm'].values, sub['gt_mm'].values)
            if best is None or m['mae'] < best[1]['mae']:
                best = (s, m)
        s, m = best
        sub = g[g['sigma'] == s]
        a, b = fit_scale2(sub['gt_mm'].values.astype(float),
                          sub['bias_mm'].values.astype(float))
        corr = sub['bias_mm'].values - (a + b * sub['gt_mm'].values)
        m2 = metrics(corr, sub['gt_mm'].values)
        ins_rows.append(dict(camera=cam, camera_short=CAM_SHORT[cam],
                             sigma_best_insample=s, raw_mae=m['mae'],
                             raw_pass=m['pas'], scale2_mae=m2['mae'],
                             scale2_pass=m2['pas'], a=a, b=b))
    pd.DataFrame(ins_rows).to_csv(f"{OUT}/hybrid_insample_reference.csv",
                                  index=False)

    # --- cetak ringkasan ke stdout ---
    pd.set_option('display.width', 200)
    print(summ_df.pivot(index='camera_short', columns='variant',
                        values=['mae', 'sd', 'pas']).round(4).to_string())
    print()
    print("Folds (sigma* aturan MAE):")
    print(folds[['camera_short', 'held_photo', 'sigma_star_mae',
                 'sigma_star_pass', 'a_scale2', 'b_scale2']].to_string(index=False))
    print()
    print(flips[flips['comparison'] == 'hybrid+scale2 vs baseline+scale2']
          [['camera_short', 'baseline_scale2_pass', 'hybrid_scale2_pass',
            'fail_to_pass', 'pass_to_fail']].to_string(index=False))
    tot_base = int(detail['baseline_scale2_pass'].sum())
    tot_hyb = int(detail['hybrid_scale2_pass'].sum())
    tot_hyb_raw = int(detail['hybrid_pass'].sum())
    print(f"\nGLOBAL held-out: baseline ZERNIKE+scale2 {tot_base}/330 | "
          f"hybrid raw {tot_hyb_raw}/330 | hybrid+scale2 {tot_hyb}/330")


if __name__ == "__main__":
    main()
