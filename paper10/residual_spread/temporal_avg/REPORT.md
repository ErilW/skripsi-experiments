# Workstream 4 — Rata-rata N Foto per Lubang (EDSR_x4)

**Pertanyaan:** berapa kenaikan pass dan penurunan SD bila diameter per lubang
dirata-rata dari N=2,3,4 foto — dan apakah itu (+ scale2) menembus 280/330?

**Jawaban singkat: YA, menembus — tapi scale2 yang melakukan sebagian besar
pekerjaan, rata-rata foto yang melipatgandakannya.**
Realisasi pada 4 foto yang ada, scale2 held-out + rata-rata N=4:
**ZERNIKE_LS 86/88 lubang (97,7%), MIC_PY 85/88 (96,6%)**,
dari baseline per-lubang 75,25/88 (85,5%) / 72,25/88 (82,1%).
Tanpa scale2, rata-rata N foto saja TIDAK menembus (33–36/88) — bahkan sedikit
menurunkan pass ekspektasi, karena "lolos karena beruntung" ikut hilang.
Ekspektasi model untuk 4 foto BARU lebih konservatif: 81,5/88 (92,6%) ZERNIKE_LS,
tetap jauh di atas ambang 280/330.

## 0. Satuan — baca dulu supaya angka tidak tercampur

- Baseline **280/330 = 84,8%** adalah **per baris foto** (ZERNIKE_LS + scale2,
  held-out, leave-one-photo-out).
- Setelah rata-rata, satuannya **per lubang: 11 per kamera, 88 total**.
  Ambang yang setara dengan 84,8% dalam satuan ini: 0,848 × 88 = **74,7 →
  ≥ 75/88 lubang**.
- Padanan per-lubang dari baseline itu sendiri (N=1, ekspektasi atas subset):
  **75,25/88 (85,5%)** ZERNIKE_LS — sedikit di atas 84,8% karena X3 hanya
  punya 2 foto sehingga lubangnya berbobot ganda per baris. Jadi ada dua
  pembanding yang sah: ambang-rate 75/88 dan baseline-per-lubang 75,25/88.
  N=4 realisasi (86/88) mengalahkan keduanya; model N=4 (81,5/88) juga
  mengalahkan keduanya.
- "Pass ekspektasi" = Σ_lubang P(subset ukuran N lolos | lubang), pecahan /11
  per kamera. "Pass firstN" = pass deterministik dari N foto pertama
  (photo_id menaik); untuk N=P (= semua foto) ini = pass gabungan penuh.
  X3 hanya punya 2 foto: total "sebanding" /88 memakai nilai N=2 X3 untuk
  N=3,4 (disebut eksplisit di tiap tabel).

## 1. Metode (ringkas; detail di docstring `temporal_avg_analysis.py`)

- Data: `measurements_sr_tuned.csv`, mode EDSR_x4, metode MIC_PY + ZERNIKE_LS
  (660 baris). Lolos: |bias| < tol, ketat (GT<5 → 0,05; 5–10 → 0,10;
  >10 → 0,20 mm), mengikuti kolom `pass` file sumber.
- **Enumerasi subset:** tiap N, semua kombinasi C(P,N) subset foto per lubang
  (P=4; X3 P=2). Agregat atas semua unit (lubang × subset): Bias/MAE/SD/MaxAE
  atas bias rata-rata subset + pass ekspektasi.
- **scale2 held-out (correct-then-average):** tiap foto p dikoreksi dengan fit
  OLS bias = a + b·GT dari foto-foto LAIN kamera+metode yang sama
  (leave-one-photo-out, definisi sama persis dengan validasi paper10).
  Lalu diameter terkoreksi dirata-rata per subset. Untuk N=1 ini persis
  held-out lapis4; untuk N=4 tidak ada foto yang memfit koreksinya sendiri.
  Average-then-correct ditolak karena di N=P tidak ada foto training tersisa.
  scale2 in-sample (fit semua foto) dihitung sebagai pembanding optimisme.
- **Model foto-baru (normal), N=1..16:** foto baru dianggap tarikan
  exchangeable ~ Normal(μ_h, s_h²/N) per lubang (μ_h, s_h dari P foto yang
  ada) → P(lolos) analitik via Φ dan SD(N) = √(Var_h(μ_h) + mean(s_h²)/N).
  Ini yang dipakai untuk ekstrapolasi ke N>4 — dilabeli EKSTRAPOLASI.
  Alasan ada dua estimator: enumerasi subset meremehkan varians rata-rata
  foto BARU (subset berbagi foto; faktor populasi-hingga (P−N)/(P−1); di N=P
  varians antar-subset = 0 menurut konstruksi). Model mengoreksi itu.
- **Ekstrapolasi N\* per lubang (1σ):** N\* = ceil((s_h/margin)²),
  margin = tol − |μ_h|; lubang dengan |μ_h| ≥ tol = "never".

## 2. Tren pass vs N — total sebanding /88

| Varian | Metode | N=1 ekspektasi (firstN) | N=2 | N=3 | N=4 |
|---|---|---|---|---|---|
| raw | MIC_PY | 35,00 (34) | 34,00 (34) | 33,75 (33) | 33,00 (33) |
| raw | ZERNIKE_LS | 35,25 (37) | 35,17 (36) | 35,25 (35) | 36,00 (36) |
| **scale2_held** | **MIC_PY** | 72,25 (70) | 80,17 (73) | 83,75 (83) | **85,00 (85)** |
| **scale2_held** | **ZERNIKE_LS** | 75,25 (74) | 81,17 (77) | 83,75 (81) | **86,00 (86)** |
| scale2_ins | MIC_PY | 74,25 (72) | 81,17 (74) | 84,25 (83) | 85,00 (85) |
| scale2_ins | ZERNIKE_LS | 74,75 (74) | 81,33 (77) | 83,50 (81) | 86,00 (86) |

- Plafon N→∞ (lubang dengan |mean bias semua foto| < tol): raw 33/36;
  **scale2_held 85 (MIC) / 86 (ZER)** — N=4 realisasi sudah TEPAT di plafon.
  Tidak ada lagi yang bisa dimenangkan dengan menambah foto, kecuali
  memperbaiki bias sistematis sisa per lubang (atau kalibrasi yang lebih baik).
- In-sample vs held-out di N=4 IDENTIK (85/85, 86/86): tidak ada celah
  optimisme dari fit scale2.
- Tanpa scale2, pass ekspektasi TIDAK naik dengan N (MIC malah turun
  35,0 → 33,0): lubang yang bias sistematisnya di luar tol kadang lolos per
  foto karena noise; rata-rata menghilangkan keberuntungan itu. Yang naik
  hanya lubang yang mean-nya memang di dalam tol — dan itu sedikit.

### Per kamera, scale2_held — pass ekspektasi /11

ZERNIKE_LS (N=1 → 2 → 3 → 4):
IP17 10,25 → 10,67 → 11,00 → **11**; X3 10,50 → **11** (N maks 2);
X7 10,50 → 11,00 → 11,00 → **11**; 1080 9,00 → 9,83 → 10,25 → **11**;
2K 8,50 → 9,67 → 10,25 → **11**; 4K 9,00 → 9,50 → 9,50 → **9**;
44cm 8,25 → 9,67 → 10,25 → **11**; 720 9,25 → 9,83 → 10,50 → **11**.

MIC_PY: IP17 9,50 → 9,83 → 10,00 → **10**; X3 10,50 → **11**;
X7 9,75 → 10,00 → 10,00 → **10**; 1080 8,25 → 10,33 → 11,00 → **11**;
2K 8,25 → 9,67 → 10,50 → **11**; 4K 10,00 → 10,50 → 10,50 → **10**;
44cm 7,50 → 8,83 → 10,25 → **11**; 720 8,50 → 10,00 → 10,50 → **11**.

Kenaikan terbesar di webcam (1080/2K/44cm/720): dari ~8–9,5/11 di N=1
menjadi 11/11 di N=4 — scale2 menghapus bias sistematis +0,2…+0,7 mm,
rata-rata menghapus noise. Satu-satunya kamera yang tidak monoton: 4K
ZERNIKE_LS 9,50 (N=2,3) → 9,00 (N=4): dua lubang (L03, L10) gagal tipis
pada mean penuh padahal sebagian subset lolos karena beruntung.

## 3. Tren SD dan MAE vs N

SD subset (mm), scale2_held, N=1 → N=4 — ZERNIKE_LS:
IP17 0,080 → 0,057; X3 0,051 → 0,040 (N=2); X7 0,069 → 0,065;
1080 0,099 → 0,060; 2K 0,119 → 0,065; 4K 0,094 → 0,067;
44cm 0,141 → 0,060; 720 0,101 → 0,083.
MIC_PY: IP17 0,153 → 0,086; X3 0,049 → 0,038; X7 0,083 → 0,077;
1080 0,094 → 0,062; 2K 0,111 → 0,067; 4K 0,086 → 0,064;
44cm 0,157 → 0,058; 720 0,103 → 0,077.

MAE subset (mm), scale2_held ZERNIKE_LS, N=1 → N=4:
IP17 0,060 → 0,047; X3 0,041 → 0,035; X7 0,060 → 0,056;
1080 0,076 → 0,048; 2K 0,097 → 0,053; 4K 0,073 → 0,054;
44cm 0,105 → 0,048; 720 0,071 → 0,059.
Tanpa scale2, MAE praktis TIDAK bergerak dengan N (mis. ZERNIKE_LS:
1080 0,193; 2K 0,501; 44cm 0,708; 4K 0,251 di semua N) — MAE didominasi
bias sistematis per lubang yang tidak bisa dirata-rata. Setelah scale2,
residu didominasi noise, sehingga rata-rata menurunkan MAE ~20–55%.
Mean bias tidak berubah dengan N (mean dari mean = mean) di semua varian.

Model foto-baru, scale2_held — total pass ekspektasi /88 dan rerata SD (mm):

| N | ZERNIKE_LS pass | MIC_PY pass | ZERNIKE_LS SD | MIC_PY SD |
|---|---|---|---|---|
| 1 | 74,02 | 72,59 | 0,104 | 0,116 |
| 2 | 78,49 | 77,41 | 0,086 | 0,095 |
| 3 | 80,39 | 79,58 | 0,080 | 0,088 |
| 4 | 81,48 | 80,83 | 0,075 | 0,082 |
| 8 | 83,44 | 83,02 | 0,069 | 0,075 |
| 16 | 84,68 | 84,29 | 0,066 | 0,071 |

Model sudah melewati ambang 74,7/88 sejak **N=2** (78,5 ZER / 77,4 MIC).
Selisih model vs realisasi di N=4 (81,5 vs 86,0) adalah arti yang berbeda:
realisasi menghitung 0/1 dari mean 4 foto YANG ADA (yang kebetulan semua
di dalam tol untuk 86 lubang); model menghitung peluang lolos bila 4 foto
BARU diambil — tiap lubang di dalam tol tetap punya peluang gagal
(1 − P < 1). Ekspektasi yang jujur untuk pemotretan ulang adalah ~81–82,
bukan 86. Keduanya menembus 280/330.

## 4. EKSTRAPOLASI — berapa foto yang dibutuhkan (bukan hasil ukur)

(a) **SD total < setengah toleransi terkecil (0,025 mm): TIDAK TERCAPAI
pada N berapapun di 6 dari 8 kamera.** SD total (antar lubang) punya plafon
= sebaran sistematis antar lubang μ_h, yaitu SD subset di N=4
(ZERNIKE_LS scale2_held: IP17 0,057; X3 0,040; X7 0,065; 1080 0,060;
2K 0,065; 4K 0,067; 44cm 0,060; 720 0,083 — semuanya > 0,025).
Regresi SD²(N) = Sb² + Sw²/N memberikan N\* yang sama: "never" kecuali
X3 (N\*=20 ZER / 22 MIC) dan 44cm (N\*=35/46 — tidak dapat dipercaya,
varians-antar hasil regresi negatif di kamera ini, artefak 4 titik).
Untuk target SD < 0,05 mm: N\* = 8–9 (1080/2K/44cm/IP17 ZERNIKE_LS),
tidak pernah di 4K/720/X7 (plafon 0,054–0,073). Untuk SD < 0,10 mm:
N\* = 1–3 di semua kamera. Catatan: ini SD ANTAR LUBANG (mencampur
sistematis + noise); galat acak PER LUBANG (s_h/√N) turun terus — lihat (b).

(b) **N\* per lubang (kriteria 1σ, scale2_held, 176 lubang):**
N\*=1: 110 lubang; N\*=2: 16; N\*=3–4: 21; N\*=5–8: 9; N\*=9–16: 9;
N\*>16: 6; never: 5. Jadi **147/176 (84%) cukup dengan N≤4** dan
165/176 (94%) dengan N≤16. 110 lubang bahkan sudah lolos tipikal dengan
N=1 (galat acak 1 foto sudah muat di margin setelah scale2) — rata-rata
di sini hanya menstabilkan, bukan menyelamatkan. Lubang N\*>16/never
adalah yang marginnya hampir nol (mis. 2K ZERNIKE_LS L03: margin 0,0023 mm
→ N\*=544, praktis never; 4K ZERNIKE_LS L10: bias +0,1005 vs tol 0,10,
gagal sejauh 0,0005 mm — setara pembulatan).

(c) **Plafon pass N→∞ = 86/88 (ZER) / 85/88 (MIC)** — sudah dicapai di N=4
realisasi. Menambah foto di luar 4 TIDAK menambah lubang lolos yang
sistematis; yang tersisa hanya 5 lubang dengan bias sistematis sisa di luar
tol (lihat §5). Model mendekati plafon ini perlahan dari bawah
(84,7/88 pada N=16).

## 5. Lubang yang berbalik (fail → pass)

Dengan scale2_held, **127 dari 176 lubang berbalik** (tidak lolos di semua
foto, lolos setelah rata-rata penuh); **0 lubang berbalik lolos → gagal**.
Tanpa scale2 hanya 25 berbalik (semua di kamera HP + sedikit webcam).
Hampir semua lubang webcam (1080/2K/44cm/720) berbalik — merekalah
penerima manfaat terbesar kombinasi scale2 + rata-rata.

Lubang yang TETAP GAGAL pada N maks + scale2_held (5 lubang):
- 4K MIC_PY L10: +0,113 vs tol 0,10
- IP17 MIC_PY L09: −0,110 vs 0,10
- X7 MIC_PY L09: −0,122 vs 0,10
- 4K ZERNIKE_LS L03: −0,063 vs 0,05
- 4K ZERNIKE_LS L10: +0,101 vs 0,10 (gagal 0,0005 mm)
Pola: L09 (GT 5,4 mm, tol ketat 0,10) gagal di MIC_PY pada 2 kamera HP;
4K adalah satu-satunya kamera yang tidak mencapai 11/11 pada N=4
(9/11 ZER, 10/11 MIC). Daftar lengkap per lubang ada di
`temporal_avg_flips.csv` (kolom flip_fail_to_pass) dan
`temporal_avg_per_hole.csv` (pass_frac per N).

## 6. Batasan dan catatan jujur

- Hanya 4 foto per lubang (X3: 2). μ_h dan s_h diestimasi dari 4 titik;
  untuk X3 s_h hanya berderajat-bebas 1 — semua angka X3 (termasuk N\* dan
  model) paling tidak pasti.
- IP17 MIC_PY L01: dua foto pertama bias −0,67/−0,49 mm, dua foto berikut
  +0,04/+0,14 (SD antar foto 0,43 mm; N\*=104). Dua foto pertama tampak
  berasal dari kondisi pengambilan yang berbeda; ZERNIKE_LS pada foto yang
  sama stabil. N\* lubang ini jangan dibaca harfiah.
- Konvensi lolos ketat |bias| < tol mengikuti kolom `pass` file sumber.
  Satu baris batas X3 MIC_PY L01 (+0,2000 tepat = tol) dihitung GAGAL;
  menghitung bias dari diameter−GT dalam float akan salah menghitungnya
  lolos (0,19999999999999929) — skrip memakai kolom `bias_mm` tersimpan.
- SD "antar lubang" bukan SD estimasi per lubang yang murni; ia mencampur
  perbedaan sistematis antar lubang. Bukti pengecilan noise yang bersih
  adalah s_h/√N per lubang dan model SD(N).
- Foto adalah 4 pemotretan ulang, bukan frame video berurutan; "temporal"
  di sini longgar, dan model foto-baru mengasumsikan foto baru exchangeable
  dengan yang ada (mean dan varians per lubang sama).

## 7. Validasi (semua lolos, 0 "CEK!")

- N=1 raw: MAE/pass per kamera = baseline `paper10_comparison.csv`
  (16/16; kecuali X3 MIC_PY yang memang 18/22 di file vs 19 dengan `<=`).
- N=1 scale2_held: MIC_PY **268/330**, ZERNIKE_LS **280/330** — reproduksi
  eksak angka paper10 per kamera.
- N=maks raw deterministik: lubang lolos + SD = `wu_temporal_results.csv`
  EDSR_x4 (16/16 kombinasi).
- Model foto-baru vs parametric bootstrap (20.000 ulangan, seed 20261202):
  selisih ≤ 0,03 lubang pada total /88 (N=1, N=4 scale2_held dan N=4 raw,
  ZERNIKE_LS). Skrip: `verify_model_bootstrap.py`.

## File output (`~/workspace/residual_spread/temporal_avg/`)

- `REPORT.md` — laporan ini.
- `temporal_avg_analysis.py` — skrip reproduksi (pandas + numpy + erf saja).
- `temporal_avg_summary.csv` — per (kamera, metode, varian, N): Bias/MAE/SD/
  MaxAE, pass ekspektasi /11, pass firstN /11 (180 baris).
- `temporal_avg_per_hole.csv` — per (kamera, metode, lubang, N, varian):
  mean bias, SD antar-subset, pass_frac, pass_firstN (1.980 baris).
- `temporal_avg_flips.csv` — per (kamera, metode, lubang, varian): flip,
  margin, within-hole SD, N\* 1σ, plafon (528 baris).
- `temporal_avg_extrapolation.csv` — regresi SD²(N), plafon SD N→∞,
  N\* untuk target SD 0,025/0,05/0,10 (48 baris).
- `temporal_avg_model.csv` — model foto-baru N=1..16: SD, MAE, pass
  ekspektasi per kamera (768 baris).
- `scale2_fits_used.json` — koefisien (a,b) full-fit dan LOPO per foto.
- `verify_model_bootstrap.py` + `run.log` — verifikasi model dan log lengkap.

Tidak ada file eksperimen, re-run 26 Nov, atau skripsi-clean yang diubah.
Tidak ada push GitHub / upload Drive (menunggu koordinator).
