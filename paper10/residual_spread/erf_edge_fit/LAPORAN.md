# Workstream 2 — Fitting profil tepi erf/Gaussian: LAPORAN

**Pertanyaan:** apakah posisi tepi dari FIT (bukan threshold/Otsu) mengurangi
sebaran (SD) dan mengalahkan ZERNIKE_LS + scale2 (280/330, LOPO)?

**Jawaban singkat: TIDAK.** Varian ERF terbaik (ERF_MEAN + scale2, LOPO)
= **278/330**, ERF primer (median per-sudut + scale2) = **275/330**,
di bawah baseline ZERNIKE_LS + scale2 = **280/330**. SD memang sedikit
lebih kecil di sebagian besar kamera, dan MAE pooled sedikit lebih baik,
tetapi jumlah lulus tetap kalah — kerugiannya terkonsentrasi di kamera
720 (terutama lubang kecil L03) dan 44cm.

## Metode

Per crop SR EDSR_x4 (2632×2632 px):
1. Pusat awal: Kasa fit pada kontur Otsu `battery.segment_crop(gray, 0,
   scale=4.0)` — segmentasi HANYA titik awal; posisi tepi akhir dari fit.
2. Profil intensitas radial di **72 sudut** (tiap 5°), jendela r0 ± 70 px
   (skala 4x), langkah 0,5 px, interpolasi bilinear. Lubang terang di dalam
   (~170) vs plat gelap di luar (~8).
3. Model: `I(r) = a − b·erf((r−r0)/(√2·σ)) + c·(r−r0)` (erf + suku linear
   untuk rim terang/kemiringan latar). Posisi tepi = parameter lokasi r0.
4. Pass 1 → titik tepi per sudut → Kasa → pusat diperbaiki → Pass 2.
   Diameter = 2 × median r_edge 72 sudut; konversi
   `diameter_mm = 2·r_px·mmpp/4` (faktor 4, sama seperti
   `measurements_sr_tuned.csv`).
5. Varian: ERF (primer, erf+linear median), ERF_PLAIN (erf tanpa linear),
   ERF_KASA (radius Kasa dari titik tepi), ERF_MEAN (satu fit pada profil
   rata-rata 72 sudut).
6. Koreksi scale2 (bias = a + b·GT) difit **LOPO** per kamera, persis
   seperti `lapis4_fit.py` (parameter hanya dari foto training).

Kriteria valid satu sudut: fit konvergen, 0,5 ≤ σ ≤ 25 px,
|r0 − r_init| ≤ 25 px, amplitudo b ≥ 20, RMSE ≤ 25.
Crop gagal bila < 36/72 sudut valid.

## Hasil held-out (LOPO), per kamera — pass / n

| Kamera | ERF+scale2 | ERF_MEAN+scale2 | ERF_KASA+scale2 | ZERNIKE+scale2 |
|--------|-----------|-----------------|-----------------|----------------|
| IP17   | 41/44     | 41/44           | 41/44           | 41/44          |
| X3     | 21/22     | 21/22           | 21/22           | 21/22          |
| X7     | 42/44     | 43/44           | 42/44           | 42/44          |
| 1080   | 37/44     | 37/44           | 36/44           | 36/44          |
| 2K     | 35/44     | 34/44           | 35/44           | 34/44          |
| 4K     | 36/44     | 36/44           | 36/44           | 36/44          |
| 44cm   | 31/44     | 33/44           | 33/44           | 33/44          |
| 720    | 32/44     | 33/44           | 32/44           | 37/44          |
| **TOTAL** | **275/330** | **278/330** | **276/330** | **280/330** |

## Bias / MAE / SD / MaxAE (LOPO, setelah scale2)

| Metode | Bias | MAE | SD | MaxAE | Pass |
|--------|------|-----|----|-------|------|
| ERF+scale2 | 0,0000 | 0,0715 | 0,0960 | 0,3921 | 275 |
| ERF_MEAN+scale2 | 0,0000 | 0,0720 | 0,0958 | 0,3806 | 278 |
| ERF_KASA+scale2 | 0,0000 | 0,0721 | 0,0959 | 0,3799 | 276 |
| ZERNIKE+scale2 (baseline) | 0,0000 | 0,0750 | 0,0991 | 0,3762 | 280 |

SD per kamera, ERF+scale2 vs ZERNIKE+scale2: IP17 0,081 vs 0,080 (ERF
sedikit lebih buruk); X3 0,051 vs 0,051 (sama); X7 0,068 vs 0,069;
1080 0,087 vs 0,099; 2K 0,111 vs 0,119; 4K 0,093 vs 0,094;
44cm 0,142 vs 0,141 (sama); 720 0,098 vs 0,101. Jadi SD ERF memang
lebih kecil di 5 dari 8 kamera (1080 dan 2K paling jelas, −12% dan
−7%), tetapi selisihnya kecil dan tidak mengubah jumlah lulus.

## Mentah (tanpa scale2): ERF jauh lebih buruk

ERF mentah 81/330 vs ZERNIKE mentah 130/330. Penyebabnya terukur:
**tepi infleksi erf duduk ~0,05 mm LEBIH LUAR daripada tepi
Zernike/Otsu, hampir konstan di semua lubang** (selisih bias ERF −
ZERNIKE per lubang, rata-rata semua kamera: L01 +0,054; L02 +0,053;
L03 +0,051; L04 +0,053; L05 +0,053; L06 +0,049; L07 +0,048;
L08 +0,052; L09 +0,063; L10 +0,054; L11 +0,057 mm). Karena offsetnya
konstan, scale2 (intersep `a`) menyerapnya habis — itulah mengapa ERF
mentah jelek tapi ERF+scale2 ≈ ZERNIKE+scale2. Ini juga berarti posisi
tepi erf dan tepi Zernike mengukur "tepi" yang sedikit berbeda
definisinya (titik 50% intensitas vs kontur Otsu yang di-subpixel-kan).

## Stabilitas fit

- Run pertama (jendela tetap ±70 px): **326/330 ok, 4 gagal** — semuanya
  720 L03 (keempat foto). Penyebab: r ≈ 23 px @4x < 70 px, jendela
  melewati pusat sampai ke sisi jauh di luar lubang → profil berisi
  DUA tepi (top-hat), model erf satu-step tidak bisa fit (n_valid = 0).
- Perbaikan: jendela adaptif `min(70, max(25, 0,8·r_init))` untuk 51 crop
  dengan r_init < 70 px (`erf_refit_small.py`). Setelah itu **330/330
  berhasil, 0 gagal** (file final `erf_fit_results_v2.csv`).
  720 L03 yang pulih: d_erf 3,54–3,57 mm (n_valid 71–72), tetapi 3 dari
  4 tetap TIDAK LULUS setelah scale2 (bias terkoreksi −0,055 s.d.
  −0,073 mm vs toleransi ±0,05 untuk GT 3,4 mm).
- Kualitas fit (median seluruh crop): sudut valid 72/72, SD radius
  antar-sudut 0,91 px @4x (≈0,23 px skala RAW), σ erf median 1,55 px @4x,
  RMSE median ~5 intensitas. Fit per sudut stabil; yang tidak stabil
  hanyalah lubang sangat kecil di 720.
- ERF_PLAIN (tanpa suku linear) praktis identik dengan ERF (275 vs 275
  v1 / 274 vs 275 v2) — suku linear tidak menentukan.

## Lubang yang berbalik (ERF+scale2 vs ZERNIKE+scale2, v2)

Fail → pass (ERF menyelamatkan), 4 lubang — semuanya L06/L09 di dekat
batas toleransi (selisih bias hanya 0,01–0,03 mm):
- 1080 / 235628 / L09 (GT 5,4): ERF −0,081 vs ZER −0,115
- 2K / 538 / L06 (GT 7,29): ERF +0,095 vs ZER +0,108
- 44cm / 213438 / L06 (GT 7,29): ERF −0,072 vs ZER −0,104
- IP17 / 1795257144933 / L06 (GT 7,29): ERF +0,093 vs ZER +0,105

Pass → fail (ERF merusak), 9 lubang:
- 44cm / 213426 / L03 (GT 3,4): ERF −0,064 vs ZER −0,047
- 44cm / 213433 / L03 (GT 3,4): ERF −0,059 vs ZER −0,050
- 44cm / 213438 / L10 (GT 8,3): ERF +0,101 vs ZER +0,093
- 720 / 235302 / L03 (GT 3,4): ERF −0,073 vs ZER −0,019
- 720 / 235320 / L03 (GT 3,4): ERF −0,055 vs ZER −0,010
- 720 / 235338 / L03 (GT 3,4): ERF −0,067 vs ZER −0,044
- 720 / 235302 / L11 (GT 12,3): ERF +0,206 vs ZER +0,183
- 720 / 235320 / L06 (GT 7,29): ERF +0,110 vs ZER +0,091
- IP17 / 1795257145373 / L01 (GT 14,23): ERF +0,217 vs ZER +0,197

Pola: kerugian ERF terkonsentrasi di **lubang kecil L03 di 720 dan
44cm** (toleransi ±0,05 mm paling ketat; tepi erf untuk lubang kecil
cenderung mengukur lebih besar mentahnya, dan koreksi scale2 linear
tidak menangkap perilaku non-linear di ujung kecil) plus dua lubang
besar yang memang sudah di batas (L01 IP17, L11 720).

## Kesimpulan

1. **ERF tidak menembus 280/330.** Terbaik 278/330 (ERF_MEAN+scale2),
   primer 275/330.
2. **Per kamera:** ERF membantu di 1080 (+1) dan 2K (+1), seri di IP17 /
   X3 / X7 / 4K, merugikan di 44cm (−2) dan 720 (−5).
3. **Sebaran (SD) memang sedikit mengecil** di sebagian besar kamera
   (pooled 0,096 vs 0,099; MAE pooled 0,072 vs 0,075), tetapi
   pengecilannya terlalu kecil untuk menambah jumlah lulus — dan
   tertutup kerugian di lubang kecil 720/44cm.
4. Temuan samping yang penting: **tepi erf = tepi Zernike + offset
   konstan ~+0,05 mm** di semua lubang; definisi tepinya berbeda,
   scale2 menyerap offsetnya. Tanpa scale2, ERF tidak bisa dipakai
   langsung (81/330).
5. Rekomendasi: jangan ganti ZERNIKE_LS dengan ERF sebagai metode utama.
   Yang mungkin masih layak dicoba (di luar workstream ini): hibrida —
   pakai tepi erf hanya untuk kamera 1080/2K, atau koreksi scale2 yang
   tidak linear di lubang kecil; tetapi bukti saat ini tidak mendukung.

## File

- `erf_fit.py` — fitting erf per sudut, 2 pass, 4 varian (run 330 crop,
  ~10 menit, CPU, Pool 4)
- `erf_refit_small.py` — refit 51 crop r<70 px dengan jendela adaptif
- `score_erf.py` — scoring LOPO + lubang berbalik
- `erf_fit_results.csv` — hasil run pertama (v1, 4 gagal)
- `erf_fit_results_v2.csv` — hasil final (v2, 0 gagal)
- `erf_vs_zernike_percrop_v2.csv` — per-crop ERF vs ZERNIKE + scale2
- `erf_scored_base_v2.csv` — tabel gabungan untuk audit ulang
- `score_output.txt`, `score_output_v2.txt` — log lengkap scoring v1/v2

Baseline direproduksi dari `exp_30nov/results/fase4_measure/
measurements_sr_tuned.csv` (EDSR_x4, ZERNIKE_LS): mentah 130/330,
+scale2 LOPO 280/330 — cocok dengan angka tugas. Tidak ada push
GitHub / upload Drive (koordinator yang menggabungkan).
