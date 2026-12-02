# Bagian A — Sweep threshold ganda Canny (Du 2026 kontribusi 1)

Tanggal: 2 Des 2026. Kerja CPU saja (venv `skripsi_audit`, cv2 5.1.0),
tanpa GPU, tanpa load .pth. Tidak ada file di `skripsi-clean/` atau
`exp_30nov/` yang diubah — `battery.py` hanya di-import (read-only).

## Metode (replikasi persis pipeline tuned)

- Gambar: output SR EDSR_x4 Kaggle (`full_4x_330/output/edsr-baseline_x4`,
  330 PNG) dan BICUBIC_x4_TUNED (crop RAW di-`cv2.resize` 4x,
  `INTER_CUBIC`, seperti `measure_tuned.py`).
- Per crop: `hole = max(segment_crop(gray, 0, scale=4.0), key=area)`,
  lalu per sigma: `pts = canny_points(gray, hole, sigma, scale=4.0)`,
  diameter = `2 * kasa(pts)[2]` bila `len(pts) >= 20` (sama seperti
  `sweep_methods` di `battery.py`).
- `diameter_mm = diameter_px * mmpp / 4`, mm/px per kamera dari dict MMPP
  `measure_tuned.py`, GT penggaris, toleransi pass GT<5 mm ±0,05;
  5–10 mm ±0,1; >10 mm ±0,2.
- Grid sigma: [0,1, 0,15, 0,2, 0,25, 0,33, 0,4, 0,5, 0,65, 0,8].
  330 crop × 2 mode × 9 sigma = 5.940 baris di `canny_sweep_results.csv`.
- Skrip: `run_canny_sweep.py` (3m53s, 4 worker), `analyze_sweep.py`.

## Cek replikasi (validasi pipeline)

CANNY_LS sigma 0,33 hasil sweep ini vs kolom CANNY_LS di
`measurements_sr_tuned.csv` (EDSR_x4 + BICUBIC_x4_TUNED, 660 baris):
615/660 cocok persis (≤0,0001 mm), 45/660 berbeda. **Ke-45 selisih itu
dijelaskan penuh oleh `pick_stagnan`**: nilai CSV cocok persis dengan
sigma lain dari sweep ini (0,1/0,2/0,5) — CSV tuned tidak selalu memakai
sigma 0,33, melainkan sigma stagnan pertama bila kriteria stagnansi
0,01 mm terpenuhi. Tak ada selisih yang tak terjelaskan (0/45).
Replikasi dinyatakan **tepat**.

## Hasil: MAE / pass CANNY_LS per sigma

### EDSR_x4 (default sigma 0,33: MAE global 0,7074, pass 53/330)

| kamera | 0,1 | 0,15 | 0,2 | 0,25 | 0,33 | 0,4 | 0,5 | 0,65 | 0,8 | sigma* | MAE* | pass* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IP17 | 0,384 | 0,382 | 0,381 | 0,378 | 0,375 | 0,358 | 0,340 | 0,319 | **0,293** | 0,8 | 0,293 | 7/44 |
| X3 | 0,092 | **0,092** | 0,094 | 0,095 | 0,099 | 0,102 | 0,110 | 0,123 | 0,137 | 0,15 | 0,092 | 18/22 |
| X7 | 0,148 | 0,146 | 0,145 | 0,142 | 0,147 | 0,149 | 0,138 | 0,139 | **0,116** | 0,8 | 0,116 | 31/44 |
| 1080 | 0,852 | 0,794 | 0,567 | 0,587 | 0,587 | 0,584 | 0,358 | **0,314** | 0,316 | 0,65 | 0,314 | 7/44 |
| 2K | 0,480 | 0,480 | 0,479 | **0,479** | 0,479 | 0,479 | 0,479 | 0,479 | 0,480 | 0,25 | 0,479 | 0/44 |
| 4K | 0,690 | 0,690 | 0,690 | 0,690 | 0,690 | 0,690 | 0,690 | 0,690 | **0,689** | 0,8 | 0,689 | 1/44 |
| 44cm | 1,941 | 1,936 | 1,926 | 1,932 | 1,932 | 1,928 | 1,807 | 1,795 | **1,781** | 0,8 | 1,781 | 0/44 |
| 720 | 1,046 | 1,046 | 1,046 | 1,046 | 1,046 | 1,046 | 1,046 | 1,046 | 1,046 | 0,1 | 1,046 | 0/44 |
| **GLOBAL** | 0,745 | 0,736 | 0,704 | 0,707 | 0,707 | 0,705 | 0,655 | 0,646 | **0,638** | **0,8** | **0,638** | **60/330** |

MAE global per sigma (EDSR_x4): 0,1→0,7449 pass 47; 0,15→0,7359 pass 50;
0,2→0,7039 pass 51; 0,25→0,7068 pass 54; 0,33→0,7074 pass 53; 0,4→0,7046
pass 53; 0,5→0,6549 pass 57; 0,65→0,6456 pass 53; 0,8→0,6384 pass 60.
Sigma global terbaik **0,8** (MAE −0,069, pass +7 vs default).

### BICUBIC_x4_TUNED (default sigma 0,33: MAE global 0,7557, pass 44/330)

| kamera | sigma* | MAE* | pass* | default 0,33 (MAE / pass) |
|---|---|---|---|---|
| IP17 | 0,8 | 0,292 | 7/44 | 0,378 / 2 |
| X3 | 0,15 | 0,093 | 16/22 | 0,100 / 16 |
| X7 | 0,8 | 0,133 | 26/44 | 0,176 / 21 |
| 1080 | 0,8 | 0,307 | 7/44 | 0,621 / 5 |
| 2K | 0,2 | 0,489 | 0/44 | 0,489 / 0 |
| 4K | 0,8 | 0,795 | 0/44 | 0,800 / 0 |
| 44cm | 0,8 | 1,852 | 0/44 | 1,982 / 0 |
| 720 | 0,1 | 1,172 | 0/44 | 1,172 / 0 |
| **GLOBAL** | **0,8** | **0,681** | **54/330** | 0,756 / 44 |

## Verdict per kamera (CANNY_LS, EDSR_x4)

- **IP17: sigma besar membantu, tapi tetap buruk.** 0,33→0,8: MAE 0,375→0,293,
  pass 2→7/44. Masih jauh dari MIC_PY (0,101, 35/44) dan ZERNIKE_LS
  (0,060, 40/44). Bias negatif besar (−0,34 pada 0,33; −0,29 pada 0,8):
  titik Canny cenderung di dalam tepi sebenarnya.
- **X3: sigma kecil terbaik.** 0,15: MAE 0,092, pass 18/22 (vs 0,33: 0,099,
  16/22). Satu-satunya kamera yang sigma kecil menang — dan satu-satunya
  yang CANNY_LS mendekati MIC_PY (0,097, 19/22).
- **X7: sigma besar membantu.** 0,33→0,8: MAE 0,147→0,116, pass 27→31/44.
  Tetap di bawah MIC_PY (0,084, 35/44).
- **webcam_1080: sigma besar sangat membantu MAE, tidak untuk pass.**
  0,33→0,65: MAE 0,587→0,314, pass tetap 7/44. Bias positif besar
  (+0,59 pada 0,33; +0,25 pada 0,65): titik Canny mencakup tepi luar /
  tekstur di luar lubang.
- **webcam_2K: sigma TIDAK berpengaruh.** MAE 0,479 di semua sigma, pass 0/44.
  Bias +0,479 konstan — CANNY_LS mengukur lingkaran yang sistematis
  ~0,48 mm terlalu besar, tidak peduli thresholdnya.
- **webcam_4K: sigma TIDAK berpengaruh.** MAE 0,690 di semua sigma, pass 1/44.
  Bias +0,69 konstan.
- **webcam_4K_44cm: sigma besar sedikit membantu, tetap gagal total.**
  0,33→0,8: MAE 1,932→1,781, pass 0/44. Bias +1,93 mm.
- **webcam_720: sigma TIDAK berpengaruh sama sekali.** MAE 1,0456 identik
  di semua 9 sigma, pass 0/44. Titik Canny yang terpilih tidak berubah
  dengan threshold (median blur mendominasi; lo/hi bergerak tapi himpunan
  tepi dalam anulus 0,6r–1,45r sama).

**Kesimpulan Bagian A (utama): optimasi threshold ganda Canny saja TIDAK
menyelamatkan CANNY_LS.** Sigma terbaik per kamera (global 0,8) hanya
memperbaiki MAE global 0,707→0,638 dan pass 53→60/330 — masih jauh di
bawah MIC_PY (pass 35/44 IP17 dst.) dan ZERNIKE_LS. Arah sigma terbaik
tidak konsisten antar kamera (X3 mau kecil 0,15; IP17/X7/1080/44cm mau
besar 0,8; webcam 2K/4K/720 tidak peduli). Penyebabnya bukan threshold,
melainkan titik Canny-nya sendiri: `canny_points` mengambil SEMUA piksel
tepi dalam anulus 0,6r–1,45r (median n_canny ≈ 2.984 per crop, maks 43.303)
— termasuk tepi tekstur, bayangan, dan tepi luar lubang — sehingga kasa
LSQ ter-tarik keluar (webcam, bias positif besar) atau ke dalam (HP,
bias negatif). Du mengoptimasi threshold pada citra yang tepi lubangnya
dominan; di data kita, kontaminasi titik jauh lebih menentukan daripada
threshold.

## Lubang yang berbalik gagal→lolos (sigma terbaik per kamera vs 0,33, EDSR_x4)

- **IP17 (σ 0,8): 5 fail→pass, 0 pass→fail** — L10, L11 @1795257144834;
  L05, L07, L02 @1795257145037.
- **X3 (σ 0,15): 2 fail→pass, 0 pass→fail** — L07, L09 @1795253041471.
- **X7 (σ 0,8): 5 fail→pass, 1 pass→fail** — fail→pass: L02 @1795252271654,
  L02 @1795252271731, L11, L02, L05 @1795252271784; pass→fail: L03 @1795252271654.
- **webcam_1080 (σ 0,65): 1 fail→pass, 1 pass→fail** — fail→pass: L11 @235527;
  pass→fail: L09 @235621. Net 0.
- **webcam_2K (σ 0,25): tidak ada yang berbalik.**
- **webcam_4K (σ 0,8): tidak ada yang berbalik.**
- **webcam_4K_44cm (σ 0,8): tidak ada yang berbalik.**
- **webcam_720 (σ 0,1): tidak ada yang berbalik.**

Pada sigma GLOBAL terbaik 0,8 (EDSR_x4): 18 fail→pass (IP17 5, X3 1, X7 9,
1080 3) dan 8 pass→fail (X3 3, X7 4, 1080 1) — net +10 lubang (53→60/330,
angka agregat; daftar lengkap di output `analyze_sweep.py`).

Untuk BICUBIC_x4_TUNED pola sama: IP17 σ0,8 5↔0 (L10, L11 @1795257144834;
L05, L07, L02 @1795257145037); X3 σ0,15 0↔0; X7 σ0,8 9↔4; 1080 σ0,8 3↔1;
2K/4K/44cm/720 tidak ada yang berbalik.

## STRETCH GOAL — Canny → subpixel Zernike → LSQ (pipeline Du yang sesungguhnya)

Berbeda dari ZERNIKE_LS yang ada (titik Zernike di atas kontur Otsu), di
sini titik awal adalah titik-titik Canny per sigma, lalu tiap titik
di-subpixel-kan lewat `zernike_points(gray, pts, N=17, stride=2)` dan
kasa LSQ (syarat ≥12 titik Zernike; semua crop lolos: n_zernike min 81,
median 670). Hasil di `canny_zernike_results.csv` (5.940 baris).

### EDSR_x4, CANNY→ZERNIKE→LSQ, sigma terbaik per kamera

| kamera | sigma* | MAE* | pass* | CANNY_LS σ0,33 (MAE/pass) | ZERNIKE_LS kontur (MAE/pass) |
|---|---|---|---|---|---|
| IP17 | 0,8 | 0,231 | 11/44 | 0,375 / 2 | 0,060 / 40 |
| X3 | 0,1 | 0,085 | 18/22 | 0,099 / 16 | 0,155 / 11 |
| X7 | 0,8 | 0,097 | 30/44 | 0,147 / 27 | 0,079 / 37 |
| 1080 | 0,65 | 0,178 | 14/44 | 0,587 / 7 | 0,193 / 14 |
| 2K | 0,65 | 0,452 | 0/44 | 0,479 / 0 | 0,501 / 0 |
| 4K | 0,4 | 0,215 | 18/44 | 0,690 / 1 | 0,251 / 4 |
| 44cm | 0,8 | 0,837 | 0/44 | 1,932 / 0 | 0,708 / 0 |
| 720 | 0,1 | 0,320 | 3/44 | 1,046 / 0 | 0,155 / 24 |
| **GLOBAL (σ 0,8)** | **0,8** | **0,319** | **90/330** | 0,707 / 53 | — |

Subpixel Zernike memperbaiki CANNY_LS secara besar (global MAE 0,707→0,319,
pass 53→90) — kontribusi Zernike Du nyata di data kita. Tapi hasil akhir
**campuran** lawan ZERNIKE_LS kontur-Otsu: Canny→Zernike MENANG di 4K
(0,215 vs 0,251; pass 18 vs 4), X3 (0,085 vs 0,155; 18 vs 11), 1080
(0,178 vs 0,193; 14 vs 14), 2K (0,452 vs 0,501; 0 vs 0); KALAH di IP17
(0,231 vs 0,060), X7 (0,097 vs 0,079), 720 (0,320 vs 0,155), 44cm
(0,837 vs 0,708). Polanya: di kamera webcam resolusi rendah/tinggi yang
kontur Otsu-nya bias positif besar, titik Canny + Zernike lebih baik;
di HP (IP17/X7) dan 720, kontur Otsu + Zernike tetap lebih baik — titik
Canny HP terkontaminasi tepi dalam (bias negatif IP17 −0,29) yang
Zernike tidak koreksi.

Flips Canny→Zernike (σ terbaik/kamera) vs CANNY_LS σ 0,33, EDSR_x4:
- **IP17 (σ 0,8): 9 fail→pass, 0 pass→fail** — L07, L10, L11 @1795257144834;
  L01 @1795257144933; L05, L07, L01, L02 @1795257145037;
  L06 @1795257145373.
- **X3 (σ 0,1): 2↔0** — L07, L09 @1795253041471.
- **X7 (σ 0,8): 7↔4** — fail→pass: L07, L02, L10 @1795252271654; L02, L10
  @1795252271731; L02, L05 @1795252271784; pass→fail: L09 @1795252271471,
  L03, L09 @1795252271654, L04 @1795252271784.
- **1080 (σ 0,65): 9↔2** — fail→pass: L04 @235527; L08, L09, L11 @235520;
  L01, L11 @235527; L01, L02 @235621; L09 @235628; pass→fail: L09 @235621,
  L02 @235628.
- **2K (σ 0,65): tidak ada yang berbalik.**
- **4K (σ 0,4): 18↔1** — fail→pass: L01, L02, L03, L04, L08 @001046; L02, L03,
  L04, L07 @001057; L03, L04 @001104; L08, L09, L11 @001110; L01, L02 @001104;
  L04, L07 @001110; pass→fail: L05 @001110.
- **44cm (σ 0,8): tidak ada yang berbalik.**
- **720 (σ 0,1): 3↔0** — L09 @235320, L03 @235338, L02 @235330.

Untuk BICUBIC_x4_TUNED, Canny→Zernike σ terbaik/kamera: IP17 0,238/10,
X3 0,088/19, X7 0,103/30, 1080 0,182/18, 2K 0,463/0, 4K 0,204/20,
44cm 0,841/0, 720 0,295/4; global σ 0,8 MAE 0,319 pass 96/330.
Flips vs CANNY_LS σ0,33: IP17 8↔0, X3 3↔0, X7 10↔1, 1080 14↔1, 2K 0↔0,
4K 20↔0, 44cm 0↔0, 720 4↔0.

## Catatan

- Sigma terbaik CANNY_LS per kamera tidak stabil sebagai "resep": 0,8 adalah
  ujung grid — mungkin optimum di luar grid (belum diuji >0,8 karena
  lo=(1−σ)·median bisa negatif dan hi=(1+σ)·median mendekati saturasi;
  σ>0,8 tidak dicoba).
- Semua angka MAE/pass di atas adalah in-sample (sigma dipilih dari data
  yang sama). Tidak ada held-out untuk Bagian A — sigma per kamera dari
  44 lubang tidak se-stabil δ Bagian B; klaim "sigma terbaik" harus
  dibaca sebagai batas atas potensi, bukan resep siap pakai.
