#!/usr/bin/env python3
"""EDA 2: analisis agregat pixel budget + shift + bias cancellation.

Membaca eda_pixel_budget_agg.csv dan eda_pixel_budget.csv, mencetak:
 A. Cross-check vs tabel summarize_per_setting (RAW + Bicubic x4 per-hole).
 B. Pixel budget: err_px vs expected_px per setting (konstan px / mm / proporsional?).
 C. Shift Bicubic x4 per setting x lubang + korelasi vs diameter px/mm.
 D. Bias cancellation per setting: RAW bias vs shift Bicubic x4.
"""
import csv
import math
from collections import defaultdict

AGG = "/home/hatch/workspace/skripsi-clean/eda/eda_pixel_budget_agg.csv"
PER = "/home/hatch/workspace/skripsi-clean/eda/eda_pixel_budget.csv"

# Tabel yang ditempel Eril: (setting, lid) -> mean_err RAW, Bicubic x4.
# Disalin dari output summarize_per_setting.py (per-hole mean_err).
PASTED = {
("IP17",1):(-0.3766,-0.5370),("IP17",2):(-0.1626,-0.6946),("IP17",3):(-0.0537,-0.3650),
("IP17",4):(-0.0505,-0.4263),("IP17",5):(0.0022,-0.3573),("IP17",6):(-0.0515,-0.4282),
("IP17",7):(-0.0438,-0.3328),("IP17",8):(-0.0766,-0.3461),("IP17",9):(-0.3105,-0.3623),
("IP17",10):(-0.0416,-0.0739),("IP17",11):(0.0430,0.0412),
("webcam_1080",1):(0.3038,0.3482),("webcam_1080",2):(0.1212,0.1491),("webcam_1080",3):(0.1023,0.0855),
("webcam_1080",4):(0.1080,0.1445),("webcam_1080",5):(0.2171,0.2553),("webcam_1080",6):(0.1848,0.1726),
("webcam_1080",7):(0.1593,0.1875),("webcam_1080",8):(0.1021,0.1711),("webcam_1080",9):(0.1070,0.0777),
("webcam_1080",10):(0.1576,0.2249),("webcam_1080",11):(0.2383,0.3020),
("webcam_2K",1):(0.6371,0.5814),("webcam_2K",2):(0.4118,0.3693),("webcam_2K",3):(0.2964,0.2843),
("webcam_2K",4):(0.3666,0.3380),("webcam_2K",5):(0.4930,0.4706),("webcam_2K",6):(0.4516,0.4003),
("webcam_2K",7):(0.4521,0.4271),("webcam_2K",8):(0.4095,0.3809),("webcam_2K",9):(0.3169,0.2918),
("webcam_2K",10):(0.4973,0.4563),("webcam_2K",11):(0.5322,0.5232),
("webcam_4K",1):(0.2735,-0.2720),("webcam_4K",2):(0.1602,-0.1946),("webcam_4K",3):(0.0924,0.0720),
("webcam_4K",4):(0.0642,0.0899),("webcam_4K",5):(0.2675,0.2657),("webcam_4K",6):(0.1332,0.1361),
("webcam_4K",7):(0.2488,0.2165),("webcam_4K",8):(0.1592,0.1717),("webcam_4K",9):(0.1354,-0.0155),
("webcam_4K",10):(0.2908,0.2658),("webcam_4K",11):(0.2945,0.3002),
("webcam_720",1):(0.2007,0.2983),("webcam_720",2):(-0.0489,0.0437),("webcam_720",3):(0.1253,0.0674),
("webcam_720",4):(0.0972,0.1108),("webcam_720",5):(0.1683,0.2134),("webcam_720",6):(0.2447,0.2088),
("webcam_720",7):(0.1238,0.1432),("webcam_720",8):(0.0937,0.1612),("webcam_720",9):(0.1012,0.0806),
("webcam_720",10):(0.1788,0.1876),("webcam_720",11):(0.2420,0.2994),
("X3",1):(-0.3188,-0.3885),("X3",2):(0.0454,-0.4444),("X3",3):(0.0512,-0.0600),
("X3",4):(0.0174,-0.2651),("X3",5):(0.1599,-0.1857),("X3",6):(0.0497,-0.0436),
("X3",7):(0.1028,-0.1319),("X3",8):(0.0624,-0.2075),("X3",9):(0.0385,-0.2462),
("X3",10):(0.1051,0.0431),("X3",11):(0.1209,-0.0949),
("X7",1):(0.1448,-0.3726),("X7",2):(-0.0578,-0.4970),("X7",3):(-0.0855,-0.2033),
("X7",4):(-0.0693,-0.1235),("X7",5):(0.0031,-0.2744),("X7",6):(-0.0439,-0.1515),
("X7",7):(0.0077,-0.2160),("X7",8):(-0.1478,-0.2438),("X7",9):(-0.2191,-0.3199),
("X7",10):(-0.0348,-0.0087),("X7",11):(0.0943,0.1311),
}
# Bias per setting dari tabel yang ditempel (ringkasan per setting).
PASTED_BIAS = {
"IP17":(-0.1020,-0.3529),"webcam_1080":(0.1638,0.1926),"webcam_2K":(0.4422,0.4112),
"webcam_4K":(0.1927,0.0942),"webcam_720":(0.1388,0.1649),"X3":(0.0395,-0.1841),
"X7":(-0.0371,-0.2072),
}

def load_agg():
    with open(AGG) as f:
        return list(csv.DictReader(f))

def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs)/n, sum(ys)/n
    sx = math.sqrt(sum((x-mx)**2 for x in xs))
    sy = math.sqrt(sum((y-my)**2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys))/(sx*sy)

rows = load_agg()
by_setting = defaultdict(list)
for r in rows:
    by_setting[r["setting"]].append(r)

print("=== A. CROSS-CHECK hitungan saya vs tabel Eril (per-hole mean_err) ===")
d_raw, d_b4 = [], []
for r in rows:
    key = (r["setting"], int(r["lid"]))
    pr, pb = PASTED[key]
    d_raw.append(abs(float(r["err_mm_raw_mean"]) - pr))
    d_b4.append(abs(float(r["err_mm_bic4_mean"]) - pb))
print(f"RAW  : selisih maks {max(d_raw):.4f} mm, rata-rata {sum(d_raw)/len(d_raw):.4f} mm")
print(f"Bic4 : selisih maks {max(d_b4):.4f} mm, rata-rata {sum(d_b4)/len(d_b4):.4f} mm")

print("\n=== B. PIXEL BUDGET per setting ===")
print(f"{'setting':12s} {'mm/px':>7s} {'exp_px min-max':>16s} {'err_px mean':>11s} {'err_px min-max':>16s} {'err_mm mean':>11s} {'err_mm/GT%':>9s}")
for s in sorted(by_setting):
    rs = by_setting[s]
    exp = [float(r["expected_px"]) for r in rs]
    epx = [float(r["err_px_raw_mean"]) for r in rs]
    emm = [float(r["err_mm_raw_mean"]) for r in rs]
    pct = [float(r["err_mm_raw_mean"])/float(r["gt_mm"])*100 for r in rs]
    print(f"{s:12s} {float(rs[0]['mm_per_px']):7.5f} {min(exp):6.1f}-{max(exp):6.1f} "
          f"{sum(epx)/len(epx):+11.2f} {min(epx):+7.2f}..{max(epx):+6.2f} "
          f"{sum(emm)/len(emm):+11.4f} {sum(pct)/len(pct):+9.2f}")
print("\n  err_px per lubang (RAW), per setting:")
print(f"  {'L':>4s} " + " ".join(f"{s:>10s}" for s in sorted(by_setting)))
for lid in range(1, 12):
    line = f"  L{lid:02d} "
    for s in sorted(by_setting):
        r = [x for x in by_setting[s] if int(x["lid"]) == lid][0]
        line += f"{float(r['err_px_raw_mean']):+10.2f}"
    print(line)

print("\n=== C. SHIFT Bicubic x4 (mean_err bic4 - mean_err RAW), mm ===")
print(f"  {'L':>4s} " + " ".join(f"{s:>10s}" for s in sorted(by_setting)))
for lid in range(1, 12):
    line = f"  L{lid:02d} "
    for s in sorted(by_setting):
        r = [x for x in by_setting[s] if int(x["lid"]) == lid][0]
        line += f"{float(r['shift_mm_bic4_mean']):+10.4f}"
    print(line)
print("\n  Korelasi shift (mm) vs peubah, dihitung per setting (11 lubang):")
for s in sorted(by_setting):
    rs = by_setting[s]
    sh = [float(r["shift_mm_bic4_mean"]) for r in rs]
    epx = [float(r["expected_px"]) for r in rs]
    gt = [float(r["gt_mm"]) for r in rs]
    print(f"  {s:12s} vs diameter_px r={corr(epx, sh):+.3f}   vs diameter_mm r={corr(gt, sh):+.3f}")
print("  Korelasi shift (mm) vs diameter_px, SEMUA setting gabung (77 titik):")
allsh = [float(r["shift_mm_bic4_mean"]) for r in rows]
allep = [float(r["expected_px"]) for r in rows]
allgt = [float(r["gt_mm"]) for r in rows]
print(f"    vs diameter_px r={corr(allep, allsh):+.3f}   vs diameter_mm r={corr(allgt, allsh):+.3f}")
print("  Korelasi shift (px native) vs diameter_px, per setting:")
for s in sorted(by_setting):
    rs = by_setting[s]
    sh = [float(r["shift_px_bic4_mean"]) for r in rs]
    epx = [float(r["expected_px"]) for r in rs]
    print(f"  {s:12s} r={corr(epx, sh):+.3f}   shift_px mean={sum(sh)/len(sh):+.2f} min={min(sh):+.2f} max={max(sh):+.2f}")

print("\n=== D. BIAS CANCELLATION per setting (dari hitungan saya, per crop) ===")
print(f"{'setting':12s} {'RAW bias':>9s} {'Bic4 bias':>10s} {'shift':>8s} {'|RAW|-|Bic4|':>12s} {'verdict':>28s}")
for s in sorted(by_setting):
    rs = by_setting[s]
    rb = sum(float(r["err_mm_raw_mean"]) for r in rs)/len(rs)
    b4 = sum(float(r["err_mm_bic4_mean"]) for r in rs)/len(rs)
    sh = b4 - rb
    pb_r, pb_b = PASTED_BIAS[s]
    print(f"{s:12s} {rb:+9.4f} {b4:+10.4f} {sh:+8.4f} {abs(rb)-abs(b4):+12.4f}   (tabel Eril: RAW {pb_r:+.4f} Bic4 {pb_b:+.4f})")
