# Bagian B — δadjust Du 2026 pada ZERNIKE_LS (CSV-level)

Tanggal: 2 Des 2026. Kerja CPU saja, tanpa load .pth.

## Pemetaan (eksplisit)

Du 2026: `r_combined = r_Z31 × (1 + δadjust)` — δadjust adalah fine-tune
multiplikatif pada **radius subpixel Zernike orde-3/1 (Z31)** untuk
mengkompensasi systematic bias.

Yang kita pakai: **ZERNIKE_LS** dari `measurements_sr_tuned.csv` =
diameter dari titik subpixel Zernike (patch N=5 default, stride 2, di atas
kontur Otsu) + kasa LSQ. Menerapkan `d' = d × (1 + δ)` pada diameter ini
adalah **analog multiplikatif yang sama bentuknya, BUKAN implementasi Du
yang identik** (Du memakai radius Z31 langsung; kita memakai diameter
Zernike+LSQ). Hasil di bawah mengukur seberapa jauh koreksi multiplikatif
sederhana bisa memperbaiki ZERNIKE_LS, bukan membuktikan δadjust Du.

## Metode

- Sumber: `~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv`,
  method ZERNIKE_LS, mode EDSR_x4 dan BICUBIC_x4_TUNED (330 baris valid per mode).
- Grid δ: −0,05..+0,05 langkah 0,001, lalu perhalus ±0,002 langkah 0,0001 di
  sekitar optimum. Kriteria: MAE terkecil; seri → |δ| terkecil.
- Held-out: leave-one-photo-out per kamera (rotasi). Kamera 4 foto: fit δ di
  3 foto, uji di foto ke-4. X3 (2 foto): fit 1 foto, uji 1 foto.
- Toleransi pass: GT<5 mm ±0,05; 5–10 mm ±0,1; >10 mm ±0,2 (sama seperti FASE 4).
- Skrip: `run_delta.py`, `analyze_delta.py`. Hasil lengkap: `delta_results.csv`.

## Hasil in-sample (δ=0 vs δ terbaik)

### EDSR_x4 — ZERNIKE_LS, δ=0: MAE 0,2699, pass 130/330

| cakupan | δ* | MAE | mean bias | pass |
|---|---|---|---|---|
| GLOBAL | −0,0176 | 0,1848 | +0,0840 | 173/330 |
| IP17 | −0,0024 | 0,0585 | +0,0036 | 40/44 |
| X3 | −0,0148 | 0,0412 | +0,0089 | 21/22 |
| X7 | −0,0055 | 0,0652 | −0,0111 | 38/44 |
| webcam_1080 | −0,0170 | 0,0716 | +0,0244 | 35/44 |
| webcam_2K | −0,0470 | 0,1235 | +0,0199 | 28/44 |
| webcam_4K | −0,0236 | 0,0736 | +0,0147 | 37/44 |
| webcam_4K_44cm | −0,0520* | 0,2107 | +0,1645 | 17/44 |
| webcam_720 | −0,0144 | 0,0709 | +0,0077 | 36/44 |

\* 44cm: optimum di tepi grid (−0,052, hasil fine search di luar grid kasar).
Cek grid diperluas: δ=−0,06 → MAE 0,1841 pass 21/44; δ=−0,065 → MAE 0,1823
pass 20/44; δ=−0,07 → MAE 0,1899 pass 19/44. Jadi optimum sejati 44cm ≈
−0,06..−0,065, di luar grid yang diminta — bias positif 44cm jauh lebih besar
dari kamera lain.

### BICUBIC_x4_TUNED — ZERNIKE_LS, δ=0: MAE 0,2725, pass 125/330

| cakupan | δ* | MAE | mean bias | pass |
|---|---|---|---|---|
| GLOBAL | −0,0177 | 0,1843 | +0,0867 | 171/330 |
| IP17 | −0,0026 | 0,0580 | +0,0034 | 41/44 |
| X3 | −0,0150 | 0,0414 | +0,0075 | 21/22 |
| X7 | −0,0061 | 0,0641 | −0,0112 | 39/44 |
| webcam_1080 | −0,0173 | 0,0719 | +0,0237 | 33/44 |
| webcam_2K | −0,0468 | 0,1248 | +0,0227 | 28/44 |
| webcam_4K | −0,0238 | 0,0741 | +0,0149 | 37/44 |
| webcam_4K_44cm | −0,0520* | 0,2127 | +0,1675 | 17/44 |
| webcam_720 | −0,0157 | 0,0721 | +0,0062 | 33/44 |

EDSR_x4 dan BICUBIC_x4_TUNED hampir identik (δ* dan MAE sama dalam 0,002) —
koreksi δ tidak membedakan SR vs Bicubic.

## Hasil held-out (leave-one-photo-out)

### EDSR_x4

| cakupan | MAE held-out | pass held-out | δ=0 (MAE / pass) |
|---|---|---|---|
| GLOBAL (4 fold digabung) | 0,1855 | 174/330 | 0,2699 / 130 |
| PER-KAMERA (semua fold digabung) | 0,0942 | 254/330 | 0,2699 / 130 |

Per kamera, held-out δ per kamera (MAE δ=0 → held-out):

| kamera | MAE | pass |
|---|---|---|
| IP17 | 0,0604 → 0,0610 | 40 → 40/44 |
| X3 | 0,1554 → 0,0414 | 11 → 21/22 |
| X7 | 0,0786 → 0,0674 | 37 → 39/44 |
| webcam_1080 | 0,1933 → 0,0734 | 14 → 35/44 |
| webcam_2K | 0,5013 → 0,1277 | 0 → 28/44 |
| webcam_4K | 0,2505 → 0,0745 | 4 → 38/44 |
| webcam_4K_44cm | 0,7079 → 0,2107 | 0 → 17/44 |
| webcam_720 | 0,1549 → 0,0709 | 24 → 36/44 |

δ per kamera stabil antar fold (contoh: 1080: −0,0177/−0,0170/−0,0172/−0,0166;
2K: −0,0470/−0,0473/−0,0474/−0,0441; 4K: −0,0246/−0,0233/−0,0246/−0,0246;
720: −0,0144 di semua fold; IP17: −0,0036/−0,0036/−0,0007/−0,0024) —
δ bukan artefak satu foto.

### BICUBIC_x4_TUNED

| cakupan | MAE held-out | pass held-out | δ=0 (MAE / pass) |
|---|---|---|---|
| GLOBAL (4 fold digabung) | 0,1851 | 174/330 | 0,2725 / 125 |
| PER-KAMERA (semua fold digabung) | 0,0947 | 250/330 | 0,2725 / 125 |

Per kamera, held-out δ per kamera: IP17 0,0604→0,0606 pass 40→40/44;
X3 0,1559→0,0415 pass 11→21/22; X7 0,0794→0,0664 pass 37→40/44;
1080 0,1956→0,0736 pass 14→33/44; 2K 0,5021→0,1291 pass 0→28/44;
4K 0,2528→0,0750 pass 4→38/44; 44cm 0,7110→0,2127 pass 0→17/44;
720 0,1648→0,0722 pass 19→33/44.

## Verdict per kamera (EDSR_x4, δ per kamera, held-out)

- **IP17: TIDAK BERGUNA.** δ* ≈ −0,002..−0,004, MAE 0,0604→0,0610, pass tetap
  40/44. ZERNIKE_LS IP17 sudah hampir tanpa bias; δ tidak menambah apa-apa.
- **X3: SANGAT BERGUNA.** δ* ≈ −0,015, MAE 0,1554→0,0414, pass 11→21/22.
  Satu-satunya yang gagal setelah koreksi: L09@1795253041471 (lihat daftar flips).
- **X7: SEDIKIT BERGUNA.** δ* ≈ −0,005..−0,007, MAE 0,0786→0,0674, pass 37→39/44.
- **webcam_1080: SANGAT BERGUNA.** δ* ≈ −0,017, MAE 0,1933→0,0734, pass 14→35/44.
- **webcam_2K: SANGAT BERGUNA tapi tetap buruk.** δ* ≈ −0,047, MAE 0,5013→0,1277,
  pass 0→28/44. MAE setelah koreksi (0,128) masih jauh di atas kamera lain,
  tapi jauh lebih baik dari MIC_PY 2K (MAE 0,459).
- **webcam_4K: SANGAT BERGUNA.** δ* ≈ −0,024, MAE 0,2505→0,0745, pass 4→38/44.
  Setelah koreksi, ZERNIKE_LS+δ (MAE 0,0745) mengalahkan MIC_PY EDSR_x4 4K
  (MAE 0,209, pass 11/44).
- **webcam_4K_44cm: BERGUNA tapi tetap buruk.** δ* ≈ −0,052 (optimum sejati
  ≈ −0,06), MAE 0,7079→0,2107, pass 0→17/44. Sisa bias +0,16 mm: koreksi
  multiplikatif saja tidak cukup — ada bias aditif/posisi yang besar.
- **webcam_720: BERGUNA.** δ* ≈ −0,014, MAE 0,1549→0,0709, pass 24→36/44.

Catatan jujur: δ global (−0,0176) memperbaiki agregat (MAE 0,270→0,186,
pass 130→174) TAPI merugikan IP17/X7 — δ global menggeser lubang-lubang
mereka yang sudah lolos menjadi gagal (49 pass→fail pada EDSR_x4, hampir
semuanya di IP17 dan X7). δ per kamera jauh lebih baik (MAE held-out 0,094
vs 0,186; pass 254 vs 174) karena bias ZERNIKE_LS sangat bergantung kamera
(IP17 hampir nol, 2K −4,7%, 44cm −5..−6%).

## Lubang yang berbalik gagal→lolos (δ per kamera, held-out, EDSR_x4)

Total 134 fail→pass, 10 pass→fail. Per kamera:

- **IP17 (2↔2):** gagal→lolos: L06@1795257144933, L01@1795257145373.
  lolos→gagal: L03@1795257144933, L02@1795257144933. Net 0.
- **X3 (10↔0):** gagal→lolos: L03, L06, L01, L05, L10 @1795253041343;
  L03, L06, L07, L05, L09 @1795253041471. Tidak ada yang berbalik gagal.
- **X7 (5↔3):** gagal→lolos: L01@1795252271471, L01, L06@1795252271654,
  L10@1795252271731, L10@1795252271784. lolos→gagal: L03, L09@1795252271654,
  L09@1795252271731.
- **webcam_1080 (22↔1):** gagal→lolos: L02, L01, L06, L07, L05, L09 @235520;
  L01, L05, L07, L09, L11 @235527; L01, L04, L05, L10, L11 @235621;
  L02, L04, L05, L07, L10, L11 @235628. lolos→gagal: L02@235527.
- **webcam_2K (28↔0):** gagal→lolos: L04, L01, L05, L07, L08, L11 @000538;
  L01, L04, L05, L07, L08, L10, L11 @000548; L01, L05, L07, L08, L09, L10,
  L11 @000556; L01, L02, L06, L05, L07, L08, L09, L11 @000605.
  Tidak ada yang berbalik gagal.
- **webcam_4K (35↔1):** gagal→lolos: L03, L04, L01, L02, L06, L05, L09, L07
  @001046; L03, L04, L11, L01, L05, L09, L07, L08, L10 @001057;
  L03, L04, L01, L02, L06, L05, L07, L09, L11 @001104;
  L04, L01, L02, L06, L05, L07, L09, L10, L11 @001110.
  lolos→gagal: L02@001057.
- **webcam_4K_44cm (17↔0):** gagal→lolos: L05, L07, L08 @213426;
  L02, L05, L08, L07, L10, L11 @213433; L01, L02, L05, L08, L11 @213438;
  L01, L05, L08 @213444. Tidak ada yang berbalik gagal.
- **webcam_720 (15↔3):** gagal→lolos: L01, L03, L10, L11 @235302;
  L03, L04, L05 @235320; L01, L03, L11, L10 @235330;
  L06, L07, L09, L11 @235338. lolos→gagal: L02@235302, L09@235320, L02@235330.

Untuk BICUBIC_x4_TUNED pola flips hampir identik (136 fail→pass, 11 pass→fail;
per kamera: IP17 2↔2, X3 10↔0, X7 5↔2, 1080 21↔2, 2K 28↔0, 4K 35↔1,
44cm 17↔0, 720 18↔4).

Di bawah δ GLOBAL (held-out, EDSR_x4): 93 fail→pass tapi 49 pass→fail —
kerugian terkonsentrasi di IP17 (23 lubang lolos→gagal) dan X7 (17 lubang),
yaitu kamera yang biasnya kecil sehingga δ global −1,8% menggeser mereka
keluar toleransi. Ini alasan δ global TIDAK direkomendasikan.

## Catatan metodologis (jujur)

1. δ di sini dituning pada diameter ZERNIKE_LS yang sama dengan yang diuji
   (in-sample) — angka in-sample optimistis. Angka yang bisa dipercaya adalah
   held-out (leave-one-photo-out), dan itu tetap menunjukkan perbaikan besar
   di 6 dari 8 kamera.
2. δ per kamera adalah kalibrasi per kamera — dalam praktik perlu plat acuan
   per kamera untuk mengestimasi δ. Ini sejalan dengan Du (δadjust dari
   kalibrasi), tapi Du tidak memakai δ per kamera; di data kita δ sangat
   bergantung kamera, jadi satu δ global tidak cukup.
3. Koreksi multiplikatif tidak menghilangkan semua bias: 44cm masih bias
   +0,16 mm setelah koreksi; 2K masih MAE 0,128. Ada komponen bias yang
   bukan multiplikatif murni (kemungkinan kalibrasi mm/px / jarak).
4. Perbandingan dengan baseline MIC_PY EDSR_x4: ZERNIKE_LS+δ per kamera
   (held-out) mengalahkan MIC_PY di 4K (0,0745 vs 0,209), 1080 (0,0734 vs
   0,206), 720 (0,0709 vs 0,196), X3 (0,0414 vs 0,097), 2K (0,1277 vs 0,459),
   44cm (0,2107 vs 0,635); seri/kalah tipis di IP17 (0,0610 vs 0,101 —
   tetap menang) dan X7 (0,0674 vs 0,084 — menang). Jadi ZERNIKE_LS+δ
   mengalahkan MIC_PY di SEMUA kamera pada MAE held-out — tapi dengan
   catatan δ harus dikalibrasi per kamera dari foto lain, bukan dari foto
   yang sama.
