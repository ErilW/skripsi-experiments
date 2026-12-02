# Workstream 1 — Held-out hibrida Canny→Zernike→LSQ (EDSR_x4)

**Verdict: TIDAK mengalahkan baseline. Hibrida+scale2 held-out = 247/330,
baseline ZERNIKE_LS+scale2 = 280/330 (selisih −33 lubang).**
Serangan ke sebaran (SD) GAGAL: SD hibrida+scale2 lebih besar dari baseline
di 7 dari 8 kamera; hanya 2K yang SD-nya lebih kecil (dan di sana pun
pass-nya seri 34=34). Tidak ada satu pun kamera yang pass hibrida+scale2
melebihi baseline.

## Protokol (LOPO, tanpa kebocoran)

- Kendaraan EDSR_x4 saja. Diameter hibrida dipakai dari
  `paper10_techniques/du_canny/canny_zernike_results.csv` (330 crop × 9 sigma,
  0 diameter hilang) — pemrosesan ulang citra TIDAK diperlukan.
- Per kamera, per foto held-out: sigma* dipilih HANYA dari foto training
  (aturan utama: MAE training terkecil; tie-break pass training terbesar,
  lalu sigma terkecil). scale2 (bias = a + b·GT) difit HANYA dari foto
  training pada diameter hibrida di sigma* fold itu, diterapkan ke foto
  held-out. Baseline ZERNIKE_LS+scale2 dihitung ulang dengan LOPO yang sama
  dari `measurements_sr_tuned.csv`.
- **Verifikasi baseline: reproduksi persis 280/330** (IP17 41, X3 21, X7 42,
  1080 36, 2K 34, 4K 36, 44cm 33, 720 37) — sama dengan
  `paper10_comparison.csv` kolom `scale2_ZER_pass` dan `lapis4_scale2_fits.csv`.
- Sensitivitas: sigma dipilih by pass training terbesar → hasil IDENTIK
  (247/330, semua kamera sama); sigma* sama di semua 30 fold pada kedua aturan.
- Metrik: Bias = mean(bias); MAE = mean|bias|; SD = simpangan baku sampel
  (ddof=1) dari bias_mm; MaxAE = max|bias|; tol GT<5 → ±0,05; 5–10 → ±0,1;
  >10 → ±0,2 mm.

## Hasil held-out per kamera (Bias / MAE / SD / MaxAE / pass)

### Hibrida saja (raw, sigma* LOPO)

| kamera | Bias | MAE | SD | MaxAE | pass |
|---|---|---|---|---|---|
| IP17 | −0,231 | 0,231 | 0,146 | 0,932 | 11/44 |
| X3 | +0,065 | 0,086 | 0,090 | 0,253 | 18/22 |
| X7 | −0,080 | 0,097 | 0,127 | 0,728 | 30/44 |
| 1080 | +0,173 | 0,179 | 0,109 | 0,422 | 14/44 |
| 2K | +0,452 | 0,452 | 0,122 | 0,762 | 0/44 |
| 4K | +0,215 | 0,216 | 0,138 | 0,628 | 18/44 |
| 44cm | +0,837 | 0,837 | 0,197 | 1,257 | 0/44 |
| 720 | +0,320 | 0,320 | 0,149 | 0,639 | 3/44 |
| **GLOBAL** | **+0,229** | **0,317** | **0,346** | **1,257** | **94/330** |

Raw hibrida tetap menang lawan ZERNIKE_LS raw hanya di X3 (18 vs 11) dan 4K
(18 vs 4) — sama seperti in-sample — tapi kalah telak di IP17 (11 vs 40)
dan 720 (3 vs 24).

### Hibrida+scale2 (LOPO) vs baseline ZERNIKE_LS+scale2 (LOPO)

| kamera | hibrida+scale2 MAE / SD / MaxAE / pass | baseline+scale2 MAE / SD / MaxAE / pass | selisih pass |
|---|---|---|---|
| IP17 | 0,094 / 0,150 / 0,701 / **36/44** | 0,060 / 0,080 / 0,246 / **41/44** | −5 |
| X3 | 0,071 / 0,093 / 0,216 / **20/22** | 0,041 / 0,051 / 0,112 / **21/22** | −1 |
| X7 | 0,077 / 0,128 / 0,663 / **38/44** | 0,060 / 0,069 / 0,126 / **42/44** | −4 |
| 1080 | 0,083 / 0,110 / 0,317 / **33/44** | 0,076 / 0,099 / 0,295 / **36/44** | −3 |
| 2K | 0,087 / **0,106** / 0,266 / **34/44** | 0,097 / 0,119 / 0,293 / **34/44** | 0 |
| 4K | 0,110 / 0,139 / 0,407 / **29/44** | 0,073 / 0,094 / 0,256 / **36/44** | −7 |
| 44cm | 0,144 / 0,179 / 0,425 / **27/44** | 0,105 / 0,141 / 0,376 / **33/44** | −6 |
| 720 | 0,096 / 0,125 / 0,350 / **30/44** | 0,071 / 0,101 / 0,247 / **37/44** | −7 |
| **GLOBAL** | **0,097 / 0,132 / 0,701 / 247/330** | **0,075 / 0,099 / 0,376 / 280/330** | **−33** |

(Bias setelah scale2 ≈ 0 di semua kamera pada kedua metode, sesuai konstruksi
OLS — tidak ditampilkan; yang membedakan adalah SD/MAE.)

**Per kamera membantu/tidak:** tidak ada yang membantu. 2K satu-satunya yang
tidak kalah (seri pass 34=34, MAE 0,087 vs 0,097 dan SD 0,106 vs 0,119
lebih baik) — tapi itu seri, bukan kemenangan. 7 kamera lain kalah
pass (−1 s.d. −7) DAN kalah SD.

## Lubang yang berbalik — hibrida+scale2 vs baseline+scale2 (held-out)

Total: fail→pass 11, pass→fail 44 (net −33).

- **IP17 (36 vs 41): 1↔6.** F→P: L06@1795257144933. P→F: L01@1795257144834,
  L03@1795257144834, L11@1795257144933, L06@1795257145373,
  L01@1795257145373, L09@1795257145373.
- **X3 (20 vs 21): 0↔1.** P→F: L09@1795253041343.
- **X7 (38 vs 42): 1↔5.** F→P: L06@1795252271654. P→F: L06@1795252271471,
  L08@1795252271654, L03@1795252271731, L06@1795252271731, L10@1795252271784.
- **1080 (33 vs 36): 4↔7.** F→P: L02@235527, L06@235621, L06@235628,
  L09@235628. P→F: L11@235520, L04@235527, L01@235527, L03@235621,
  L11@235621, L02@235621, L03@235628.
- **2K (34 vs 34): 1↔1.** F→P: L06@538. P→F: L06@556. (L06 yang sama
  berbalik berlawanan arah di dua foto — sebaran, bukan bias sistematis.)
- **4K (29 vs 36): 1↔8.** F→P: L02@1057. P→F: L02@1046, L04@1046, L06@1046,
  L04@1057, L04@1104, L04@1110, L09@1110, L03@1110.
- **44cm (27 vs 33): 2↔8.** F→P: L01@213426, L11@213426. P→F: L03@213426,
  L03@213433, L06@213433, L08@213433, L04@213438, L09@213438, L01@213444,
  L03@213444.
- **720 (30 vs 37): 1↔8.** F→P: L01@235320. P→F: L03@235302, L11@235302,
  L03@235320, L03@235330, L10@235330, L02@235338, L03@235338, L11@235338.

Pola: lubang kecil L03 (GT 3,4 mm, tol ±0,05) paling sering jatuh
(4K: L04 berulang; 720/44cm: L03 berulang) — konsisten dengan SD besar,
bukan bias yang bisa dikoreksi scale2.

## Kenapa gagal — bukan soal pemilihan sigma

- sigma* LOPO stabil antar fold: IP17 0,8 di 4/4 fold; X7 0,8 di 4/4;
  44cm 0,8 di 4/4; 720 0,1 di 4/4; 4K 0,4 di 3/4 (1 fold 0,1);
  1080 0,65/0,8; 2K 0,15/0,65/0,65/0,8 (lanskap MAE datar).
  Pass raw LOPO per kamera IDENTIK dengan in-sample sigma-terbaik
  (94/330 di keduanya) — tidak ada optimisme pemilihan sigma.
- **Batas atas in-sample pun kalah:** sigma terbaik full-data + scale2
  full-data (bocor, bukan held-out) hanya 251/330
  (IP17 35, X3 20, X7 38, 1080 36, 2K 35, 4K 28, 44cm 27, 720 32).
  Jadi kegagalan bukan artefak LOPO: diameter hibrida sendiri membawa
  sebaran yang lebih besar, dan scale2 (koreksi bias linier lawan GT)
  tidak bisa menghilangkan sebaran — hanya bias. ZERNIKE_LS kontur-Otsu
  memang lebih presisi (SD lebih kecil) di hampir semua kamera; titik
  Canny yang terkontaminasi tetap menyebar walau sudah di-subpixel Zernike.
- Satu-satunya pengecualian parsial: 2K, di mana hibrida+scale2 MAE/SD
  lebih baik dari baseline tapi pass seri — scale2 baseline 2K juga
  sudah bekerja sangat baik (0→34), sehingga tidak ada ruang menang.

## Caveat

- X3 hanya punya 2 foto → tiap fold training = 1 foto (11 lubang) saja;
  sigma* dan (a,b) X3 paling tidak stabil. Hasil X3 (−1) jangan dibaca
  lebih dari itu.
- SD di sini = simpangan baku sampel (ddof=1) dari bias_mm per kamera.
- Semua angka di atas held-out LOPO kecuali baris "batas atas in-sample"
  yang diberi label eksplisit.

## File output (folder ini)

- `analyze_lopo.py` — skrip analisis (pandas+numpy saja, venv
  `~/workspace/calib_layers/.venv`; tanpa cv2/GPU/.pth/Kaggle).
- `hybrid_lopo_detail.csv` — 330 baris per lubang held-out (sigma*, a, b,
  bias hibrida raw/+scale2, bias baseline raw/+scale2, pass masing-masing).
- `hybrid_lopo_summary.csv` — Bias/MAE/SD/MaxAE/pass per kamera + global,
  5 varian (hybrid raw, hybrid+scale2, hybrid pass-rule+scale2,
  baseline raw, baseline+scale2).
- `hybrid_lopo_folds.csv` — 30 fold: sigma* (aturan MAE & pass), a, b.
- `hybrid_lopo_flips.csv` — daftar fail→pass / pass→fail per kamera,
  dua pembanding (hybrid+scale2 vs baseline+scale2; hybrid raw vs
  baseline raw).
- `hybrid_insample_reference.csv` — batas atas in-sample (sigma terbaik
  full-data + scale2 full-data): 251/330.
- `REPORT.md` — laporan ini.

Tidak ada push GitHub / upload Drive (sesuai tugas; koordinator yang
menggabungkan). Tidak ada file eksperimen, re-run 26 Nov, atau
skripsi-clean yang diubah.
