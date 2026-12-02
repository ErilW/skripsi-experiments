# Uji koreksi galat Wu 2026 (Section 4, Error compensation) — ADAPTASI, bukan Wu persis

**Tanggal:** 2 Des 2026. **Mode/metode:** EDSR_x4, MIC_PY (utama) + ZERNIKE_LS.
**Data:** `exp_30nov/results/fase4_measure/measurements_sr_tuned.csv` (53.460 baris).
**Kerja:** CPU saja, tanpa GPU, tanpa load file `.pth`. Tidak ada file diubah di
`skripsi-clean/` atau `exp_30nov/` (baca saja). Semua kerja di `paper10_techniques/wu_poly/`.

## Verdict singkat — HASIL NOL untuk koreksi spasial Wu dalam bentuk literal

**Tidak ada bukti galat yang bergantung pada posisi (x, y) lubang.**
Polinomial kubik bivariat Wu (Eq. 12–13, 9 suku, tanpa intersep) yang di-fit pada
residual diameter memang memperbaiki MAE/pass secara held-out di semua kamera —
tetapi **koreksi 1-parameter (kurang rata-rata bias per kamera) mengalahkannya di
13 dari 16 kombinasi kamera×metode**, dan koreksi 2-parameter (bias ~ diameter)
mengalahkannya di 14 dari 16. Jadi yang ditangkap polinomial itu sebagian besar
**bukan pola spasial, melainkan offset konstan + galat skala** (bias membesar
dengan diameter lubang). Satu-satunya kamera dengan sinyal spasial yang agak
nyata adalah **X7** (di sana poly9 mengalahkan mean-only) dan sebagian kecil
**webcam_720** (korelasi bias–x signifikan). Rekomendasi: **jangan pakai
polinomial spasial Wu untuk koreksi diameter di skripsi ini**; bila koreksi
diperlukan, yang didukung data adalah koreksi offset/skala per kamera
(bias ~ a + b·GT, 2 parameter), bukan polinomial 9 suku dalam posisi.

Per kamera (detail di §4):
- **IP17** — GAGAL sebagai koreksi spasial. Poly9 held-out ≈ baseline
  (MIC 0,097 vs 0,101; ZERNIKE 0,058 vs 0,060), kalah dari mean-only (MIC).
- **X3** — TIDAK DAPAT DINILAI andal (hanya 2 foto; latih 11 titik, 9 parameter,
  dof = 2). Angka held-out-nya bagus tapi tidak dipercaya.
- **X7** — SATU-SATUNYA yang mendukung poly9: held-out 0,066/39 (MIC) dan
  0,045/41 (ZERNIKE), mengalahkan mean-only (0,083/36; 0,072/36). Tetap kalah
  dari oracle per lubang (0,038/42; 0,032/42).
- **webcam_1080 / 2K / 4K / 4K_44cm / 720** — poly9 held-out memperbaiki banyak
  lawan baseline (mis. 2K MIC 0,459 → 0,203; 44cm MIC 0,635 → 0,312), TETAPI
  itu hampir seluruhnya efek offset: mean-only jauh lebih baik (2K 0,100;
  44cm 0,134) dan scale2 lebih baik lagi (2K 0,088; 44cm 0,116). Bukan bukti
  spasial.

## 1. Apa yang sebenarnya diuji (adaptasi — baca ini dulu)

Wu 2026 mengoreksi **posisi titik tepi (dx, dy) SEBELUM fitting lingkaran**,
dengan polinomial kubik bivariat dalam koordinat piksel citra (Eq. 12–13),
koefisien least squares, dari plat kalibrasi grid 25×25 mm; untuk stabilitas
numerik Wu menulis ulang dalam basis Chebyshev (Eq. 19). **Yang diuji di sini
BUKAN itu persis**: yang tersedia hanya diameter akhir per lubang, jadi yang
di-fit adalah **residual diameter (bias_mm) sebagai fungsi posisi lubang**,
dengan suku polinomial yang sama (x³, y³, xy², x²y, x², y², xy, x, y; 9 suku,
tanpa intersep). Jangan klaim ini implementasi Wu yang persis. Konsekuensi
penting: (a) posisi yang dipakai adalah posisi **relatif terhadap plat**
(kanonik, lihat §2), bukan posisi piksel lubang di tiap foto — framing antar
foto satu kamera diasumsikan sama; (b) polinomial tanpa intersep memaksa
koreksi = 0 di tengah plat (u=v=0, dekat L05), padahal bias rata-rata per
kamera jauh dari nol (sampai +0,64 mm di 44cm) — lihat §5 kenapa ini fatal.

Koordinat dinormalisasi ke u, v ∈ [−1, 1] (pusat plat kanonik 963×951 sebagai
nol). Kondisi matriks desain poly9 = 29,4 (tidak ada masalah numerik;
ini setara peran basis Chebyshev Wu untuk stabilitas).

**Bagian iluminasi Wu TIDAK diuji**: Wu juga memodelkan hubungan intensitas
cahaya vs mm/px, tetapi tidak ada data intensitas cahaya per foto — bagian
ini dinyatakan tidak dapat diuji, bukan diada-adakan.

**Toleransi** (dipakai untuk pass): GT < 5 mm → ±0,05; 5–10 mm → ±0,1;
> 10 mm → ±0,2. Aturan ini mereproduksi `baseline.csv` 16/16 dan kolom
`pass` di CSV (99,99%), jadi baseline di bawah ini sama persis dengan angka
tugas. Baseline ter-reproduksi: MIC_PY EDSR_x4 — 4K 0,209/11; 1080 0,206/9;
720 0,196/14; 2K 0,459/0; 44cm 0,635/0; IP17 0,101/35; X7 0,084/35;
X3 0,097/19. ZERNIKE_LS — 4K 0,251/4; IP17 0,060/40; X7 0,079/37;
X3 0,155/11; 1080 0,193/14; 720 0,155/24; 2K 0,501/0; 44cm 0,708/0.

## 2. Posisi lubang — verifikasi pemetaan B→L (JANGAN pakai identitas)

Dipakai koordinat kanonik `registration_PLATE_F6D7492A_GT_fixed.json`
(pemetaan H→L sudah terverifikasi; mm/px tersirat dari 2·radius vs GT:
0,090–0,105, konsisten). Center B01–B11 dari
`PLATE_0F03F9D3/registration.json` **tidak dipakai** sebagai posisi L01–L11.
Verifikasi yang diminta tugas, dikerjakan:

- **Pemetaan identitas B0i = L0i SALAH besar**: mm/px tersirat 0,049–0,380,
  CV 51,4% (tidak mungkin satu skala). Sesuai peringatan tugas.
- **Pasangan urut-diameter** (diameter B terurut ↔ GT terurut) memberi mm/px
  0,175–0,181, CV 1,2% — satu skala yang konsisten. Pasangannya:
  B06=L03, B08=L09, B04=L04, B01=L06, B11=L10, B10=L07, B05=L08, B03=L11,
  B07=L05, B02=L01, B09=L02. Ini **membuktikan** B→L adalah permutasi,
  bukan identitas — tetapi karena analisis memakai koordinat kanonik F6
  (yang pemetaannya sudah terverifikasi dua cara), hasil ini hanya dipakai
  sebagai cek silang, bukan sebagai posisi.

## 3. Apakah bias berkorelasi dengan posisi sama sekali? (cek prasyarat)

Korelasi Pearson bias vs posisi, pooled semua foto (`wu_poly_correlations.csv`):

| kamera | r(bias,x) | r(bias,y) | r(bias,radius) | r(bias,GT) |
|---|---|---|---|---|
| IP17 MIC / Z | 0,05 / 0,32* | 0,26 / 0,20 | −0,13 / 0,30* | −0,07 / 0,15 |
| X3 MIC / Z | 0,07 / −0,04 | 0,04 / −0,08 | 0,09 / 0,24 | 0,54** / 0,57** |
| X7 MIC / Z | 0,31* / 0,28 | −0,09 / −0,01 | 0,32* / 0,57*** | 0,65*** / 0,61*** |
| 1080 MIC / Z | 0,29 / 0,29 | 0,05 / 0,01 | 0,29 / 0,32* | 0,47** / 0,46** |
| 2K MIC / Z | 0,27 / 0,26 | 0,00 / −0,03 | 0,25 / 0,30 | 0,50*** / 0,54*** |
| 4K MIC / Z | 0,01 / 0,02 | 0,27 / 0,31* | 0,33* / 0,39** | 0,53*** / 0,47** |
| 44cm MIC / Z | 0,13 / 0,17 | −0,01 / 0,00 | 0,08 / 0,17 | 0,43** / 0,47** |
| 720 MIC / Z | 0,47** / 0,51*** | 0,19 / 0,10 | 0,19 / 0,20 | 0,28 / 0,33* |

\* p<0,05; \*\* p<0,01; \*\*\* p<0,001. Rata-rata bias per lubang (n=11) vs
GT: r = 0,63–0,79, signifikan di 6 dari 8 kamera (MIC_PY).

Bacaan: korelasi **spasial** lemah dan tidak konsisten antar kamera/metode
(hanya 720–x dan sebagian X7/IP17–x yang signifikan; y praktis nol di
mana-mana). Sebaliknya korelasi bias–**diameter (GT)** signifikan di 13 dari
16 kombinasi. Dan GT **tidak** berkorelasi dengan posisi di plat ini
(r(GT,u) = −0,01; r(GT,v) = −0,22; r(GT,r) = 0,19; semua p > 0,5) — jadi efek
ukuran dan efek posisi **dapat dipisah**, dan yang ada di data adalah efek
ukuran, bukan efek posisi. Struktur bias per lubang (MIC_PY, rata-rata 4 foto):
webcam semua lubang positif (+0,09 s.d. +0,77 mm, membesar dengan GT);
IP17 semua negatif kecuali L05/L11; X7 campur (L09 −0,22 paling negatif
padahal lubang kecil 5,4 mm; L01 +0,15) — X7 inilah yang punya struktur
per-lubang paling nyata, bukan pola spasial mulus.

## 4. Hasil utama — in-sample vs held-out (LOFO per foto)

Fit di 3 foto, uji di foto ke-4 (rotasi semua foto; X3: fit 1 foto, uji 1 foto).
Held-out = prediksi terkumpul dari semua fold (n=44; X3 n=22). File:
`wu_poly_results.csv` (semua varian), `wu_poly_heldout_detail.csv`
(per lubang-foto, poly9 held-out).

### MIC_PY, EDSR_x4 — MAE / pass (n=44, X3 n=22)

| kamera | baseline | in-sample poly9 | held-out poly9 | held-out mean-only (1 par) | held-out scale2 bias~a+b·GT (2 par) | held-out poly9+intersep (10 par) | held-out oracle mean/lubang |
|---|---|---|---|---|---|---|---|
| IP17 | 0,101 / 35 | 0,076 / 35 | 0,097 / 34 | **0,089 / 38** | 0,092 / 38 | 0,094 / 34 | 0,093 / 36 |
| X3 | 0,097 / 19 | 0,044 / 22 | 0,063 / 20 | 0,047 / 22 | **0,039 / 21** | 0,050 / 19 | 0,041 / 20 |
| X7 | 0,084 / 35 | 0,063 / 38 | 0,066 / 39 | 0,083 / 36 | 0,070 / 39 | 0,050 / 42 | **0,038 / 42** |
| 1080 | 0,206 / 9 | 0,092 / 35 | 0,108 / 33 | 0,081 / 33 | **0,070 / 33** | 0,084 / 36 | 0,077 / 36 |
| 2K | 0,459 / 0 | 0,189 / 19 | 0,203 / 16 | 0,100 / 33 | **0,088 / 33** | 0,098 / 29 | 0,094 / 33 |
| 4K | 0,209 / 11 | 0,085 / 35 | 0,097 / 34 | 0,085 / 33 | 0,066 / 40 | 0,073 / 38 | **0,057 / 42** |
| 44cm | 0,635 / 0 | 0,291 / 15 | 0,312 / 9 | 0,134 / 26 | **0,116 / 30** | 0,150 / 28 | 0,136 / 29 |
| 720 | 0,196 / 14 | 0,093 / 33 | 0,105 / 29 | 0,082 / 32 | 0,077 / 34 | 0,074 / 36 | **0,063 / 37** |

### ZERNIKE_LS, EDSR_x4 — MAE / pass

| kamera | baseline | in-sample poly9 | held-out poly9 | held-out mean-only | held-out scale2 | held-out poly9+intersep | held-out oracle |
|---|---|---|---|---|---|---|---|
| IP17 | 0,060 / 40 | 0,045 / 43 | 0,058 / 41 | 0,062 / 39 | 0,060 / 41 | 0,058 / 42 | **0,056 / 43** |
| X3 | 0,155 / 11 | 0,056 / 21 | 0,075 / 19 | 0,051 / 20 | **0,041 / 21** | 0,050 / 19 | 0,043 / 20 |
| X7 | 0,079 / 37 | 0,040 / 41 | 0,045 / 41 | 0,072 / 36 | 0,060 / 42 | 0,039 / 42 | **0,032 / 42** |
| 1080 | 0,193 / 14 | 0,090 / 37 | 0,108 / 32 | 0,085 / 33 | **0,076 / 36** | 0,089 / 37 | 0,083 / 35 |
| 2K | 0,501 / 0 | 0,202 / 19 | 0,217 / 15 | 0,108 / 30 | **0,097 / 34** | 0,107 / 29 | 0,099 / 30 |
| 4K | 0,251 / 4 | 0,100 / 32 | 0,112 / 29 | 0,085 / 33 | 0,073 / 36 | 0,076 / 34 | **0,064 / 40** |
| 44cm | 0,708 / 0 | 0,305 / 13 | 0,324 / 12 | 0,125 / 28 | **0,105 / 33** | 0,140 / 28 | 0,126 / 30 |
| 720 | 0,155 / 24 | 0,071 / 41 | 0,083 / 38 | 0,081 / 34 | 0,071 / 37 | 0,065 / 39 | **0,055 / 41** |

Hitungan kemenangan held-out (MAE): poly9 literal mengalahkan mean-only
hanya di **3/16** (IP17-ZERNIKE, X7-MIC, X7-ZERNIKE); scale2 mengalahkan
mean-only di **15/16** dan mengalahkan poly9 di **14/16**; oracle (batas atas
per-lubang) mengalahkan poly9 di **16/16**. In-sample poly9 terlihat jauh
lebih bagus daripada held-out-nya di semua kamera webcam (mis. 44cm MIC
0,291 in-sample vs 0,312 held-out — dan keduanya jauh dari mean-only held-out
0,134): **in-sample menipu; jangan laporkan angka in-sample saja**.

## 5. Jebakan metodologi — temuan diagnostik

1. **Hanya 11 posisi berbeda per kamera.** Poly9 (9 parameter) di-fit pada
   33 titik latih (3 foto × 11 lubang) — dof efektif 24; X3: 11 titik latih,
   dof **2**. Held-out per foto **tidak menguji generalisasi spasial** sama
   sekali: posisi uji = posisi latih yang sama, foto berbeda. Yang diuji
   sebenarnya hanyalah "apakah rata-rata bias per lubang stabil antar foto".
   Karena itu oracle per-lubang adalah batas atas yang jujur — dan poly9
   tidak pernah mencapainya.
2. **Tanpa intersep = salah spesifikasi untuk residual diameter.**
   R² in-sample poly9 (lawan model rata-rata) **negatif** di 11/16 kombinasi
   (webcam: −0,03 s.d. −4,95; mis. 44cm MIC −3,62): model 9-suku tanpa
   intersep memprediksi bias **lebih buruk daripada sekadar rata-rata** dalam
   MSE, karena ia tidak bisa menyatakan offset konstan dan dipaksa nol di
   tengah plat. Varian diagnostik poly9+intersep langsung jauh lebih baik
   secara held-out (mis. 2K MIC 0,203 → 0,098; 44cm MIC 0,312 → 0,150) —
   tetapi tetap kalah dari scale2 di 11/16. Jadi kegagalan poly9 literal
   sebagian adalah soal intersep, tetapi **bukan seluruhnya**: bahkan dengan
   intersep, pola spasial tidak mengalahkan pola ukuran.
3. **Ridge memperburuk.** Ridge λ=1 ≈ OLS; λ=10 jauh lebih buruk di semua
   kamera (mis. 2K MIC held-out 0,333; 44cm 0,470) karena ridge tanpa
   intersep menyusutkan koreksi ke arah nol — tepat ke arah yang salah saat
   offset konstan besar. Ridge bukan penyelamat di sini.
4. **Versi suku dikurangi (quad5, lin2) tidak membantu.** Quad5 held-out
   ≈ poly9 atau lebih buruk (mis. 44cm MIC 0,315); lin2 praktis = baseline
   di kamera webcam (2K 0,450; 44cm 0,624) — tidak ada gradien linear
   spasial yang berarti.
5. **Bahkan oracle pun terbatas.** Oracle per-lubang (11 parameter) held-out
   MAE 0,032–0,136 — terbaik di 7/16 bila scale2 ikut dihitung (scale2
   terbaik di 9/16 sisanya), tetapi scale2 (2 parameter) kadang
   mengalahkannya (X3-MIC 0,039 vs 0,041; 1080-MIC 0,070 vs 0,077;
   2K-ZERNIKE 0,097 vs 0,099) karena oracle diestimasi dari hanya 3 foto
   per lubang (berisik). Pesan: struktur sistematisnya **halus dan
   berdimensi rendah** (offset + kemiringan terhadap diameter), bukan peta
   spasial 11 titik.

## 6. Varian global (satu polinomial untuk semua kamera + offset per kamera)

LOFO selaras (fold = foto ke-k tiap kamera; latih 242 baris, 17 parameter:
9 suku poly + 8 dummy kamera; dof 225). File `wu_poly_global.csv`.

| kamera | MIC_PY global-poly9 held-out | MIC_PY per-kamera poly9 | ZERNIKE global-poly9 held-out | ZERNIKE per-kamera poly9 |
|---|---|---|---|---|
| IP17 | 0,093 / 37 | 0,097 / 34 | 0,054 / 43 | 0,058 / 41 |
| X3 | 0,039 / 22 | 0,063 / 20 | 0,038 / 22 | 0,075 / 19 |
| X7 | 0,058 / 39 | 0,066 / 39 | 0,040 / 42 | 0,045 / 41 |
| 1080 | 0,071 / 38 | 0,108 / 33 | 0,073 / 40 | 0,108 / 32 |
| 2K | 0,086 / 34 | 0,203 / 16 | 0,094 / 34 | 0,217 / 15 |
| 4K | 0,073 / 36 | 0,097 / 34 | 0,074 / 36 | 0,112 / 29 |
| 44cm | 0,122 / 29 | 0,312 / 9 | 0,115 / 30 | 0,324 / 12 |
| 720 | 0,072 / 37 | 0,105 / 29 | 0,061 / 42 | 0,083 / 38 |

Global mengalahkan poly9 per-kamera di **16/16** dan mengalahkan mean-only
per-kamera di **15/16** (kecuali IP17-MIC: 0,093 vs 0,089) — tetapi hasilnya
kira-kira seri dengan scale2 per-kamera (lihat head-to-head di bawah). Dengan 242 titik latih, polinomial bersama
akhirnya bisa diestimasi — dan yang ia pelajari tampaknya adalah struktur
halus yang sama (offset + kemiringan ukuran) yang sudah ditangkap scale2
dengan 2 parameter: head-to-head, global menang 9/16, scale2 menang 6/16,
seri 1 (X3-MIC, 0,039 = 0,039). Global **tidak membuktikan** adanya pola
spasial yang dapat dipindah antar kamera; ia membuktikan bahwa pooling
menstabilkan estimasi struktur berdimensi rendah. Kontrol global "hanya offset per kamera"
= mean-only per kamera (MIC 2K 0,100; 44cm 0,134).

## 7. Lubang yang berbalik gagal → lolos (held-out poly9 literal)

Lengkap per lubang-foto di `wu_poly_heldout_detail.csv`; ringkas per
kamera/metode (n = jumlah kejadian gagal→lolos; dalam kurung yang
berbalik lolos→gagal):

- **IP17 MIC_PY: 3 (4)** — L02 (2 foto), L04 (1). **IP17 ZERNIKE_LS: 3 (2)** —
  L01, L06, L10 (masing-masing 1 foto). Net pass poly9 vs baseline: MIC
  34 vs 35 (TURUN 1), ZERNIKE 41 vs 40 (naik 1).
- **X3 MIC_PY: 2 (1)** — L03 (2 foto, kedua foto yang ada).
  **X3 ZERNIKE_LS: 8 (0)** — L01, L03, L05, L06, L07, L09 (L05/L06 di
  kedua foto). Peringatan: X3 hanya 2 foto, dof latih 2 — jangan dipercaya.
- **X7 MIC_PY: 4 (0)** — L09 (3 foto — konsisten), L01 (1).
  **X7 ZERNIKE_LS: 5 (1)** — L01 (2 foto), L10 (2 foto), L06 (1).
  Ini satu-satunya kamera yang flips-nya konsisten dan net-positif tanpa
  tandingan mean-only yang lebih baik — tapi oracle tetap jauh lebih baik.
- **webcam_1080 MIC_PY: 25 (1)** — L01 (4 foto), L06/L07/L09/L11 (3 foto),
  L02/L03/L10 (2 foto), L04/L05 (1). **ZERNIKE_LS: 18 (0)** — L01/L06/L07/L11
  (3 foto), L02/L09 (2 foto), L05/L10 (1).
- **webcam_2K MIC_PY: 16 (0)** — L01/L07/L11 (3 foto), L02/L06/L09 (2 foto),
  L10 (1). **ZERNIKE_LS: 15 (0)** — L01/L07/L11 (3 foto), L06/L09 (2 foto),
  L02/L10 (1).
- **webcam_4K MIC_PY: 23 (0)** — L01 (4 foto), L03/L06/L07/L09/L10/L11
  (3 foto), L02 (1). **ZERNIKE_LS: 26 (1)** — L01/L07/L09 (4 foto),
  L02/L06/L10 (3 foto), L04/L11 (2 foto), L03 (1).
- **webcam_4K_44cm MIC_PY: 9 (0)** — L07/L10 (2 foto), L01/L02/L06/L09/L11
  (1). **ZERNIKE_LS: 12 (0)** — L01/L02/L06/L07/L10 (2 foto), L09/L11 (1).
- **webcam_720 MIC_PY: 19 (4)** — L01/L06/L11 (3 foto), L03/L04/L09/L10
  (2 foto), L07/L08 (1). **ZERNIKE_LS: 16 (2)** — L06 (4 foto), L01/L11
  (3 foto), L03/L10 (2 foto), L05/L07 (1).

**Tafsir yang jujur:** flips di kamera webcam tersebar di hampir semua lubang
dan foto — persis pola yang diharapkan dari koreksi **offset konstan**, bukan
dari pola spasial per lubang. Buktinya: mean-only membalikkan **lebih banyak**
lubang daripada poly9 di 12/16 kombinasi (seri 1, kalah 3: IP17-ZERNIKE,
X7-MIC, 720-ZERNIKE; mis. 2K-MIC 33 vs 16; 44cm-MIC 26 vs 9; 4K-ZERNIKE
29 vs 26). Flips poly9 bukan bukti spasial.

## 8. Kesimpulan per kamera (verdict)

| kamera | verdict |
|---|---|
| IP17 | **Tolak.** Tidak ada sinyal spasial; poly9 ≈ baseline; mean-only lebih baik (MIC). ZERNIKE sudah bagus tanpa koreksi (40/44). |
| X3 | **Tidak dapat dinilai.** 2 foto, dof latih 2 — angka apa pun di sini tidak dipercaya, termasuk yang terlihat bagus. |
| X7 | **Satu-satunya sinyal lemah.** Poly9 held-out mengalahkan mean-only dan scale2 (dengan intersep: 0,050/42 MIC, 0,039/42 ZERNIKE). Layak disebut sebagai pengecualian, bukan aturan; oracle tetap lebih baik. |
| webcam_1080 | **Tolak sebagai spasial.** Perbaikan besar poly9 = efek offset; scale2 (0,070/0,076) dan mean-only mengalahkannya. |
| webcam_2K | **Tolak sebagai spasial.** Kasus paling jelas: in-sample R² −2,5; poly9 held-out 0,203 vs mean-only 0,100 vs scale2 0,088. |
| webcam_4K | **Tolak sebagai spasial.** Scale2 0,066/0,073 dan oracle 0,057/0,064 jauh di depan poly9 0,097/0,112. |
| webcam_4K_44cm | **Tolak sebagai spasial.** Offset terbesar (+0,64/+0,71 mm); poly9 literal paling buruk di sini (0,312/0,324) justru karena tanpa intersep. |
| webcam_720 | **Tolak sebagai spasial (dengan catatan).** Satu-satunya kamera dengan korelasi bias–x signifikan (r ≈ 0,5), tetapi scale2 dan poly9+intersep tetap mengalahkan poly9 literal, dan oracle terbaik. |

**Rekomendasi:** bila skripsi memakai koreksi, pakai koreksi **offset +
skala per kamera (bias = a + b·GT, 2 parameter)** — itu yang didukung data
(held-out MAE 0,039–0,116, pass 21–42/44) — dan laporkan sebagai koreksi
kalibrasi skala, **bukan** sebagai koreksi Wu. Polinomial spasial Wu tidak
didukung data ini, dan bentuk literalnya (tanpa intersep) secara aktif
merugikan di kamera webcam.

## 9. Batasan

- Posisi = posisi relatif plat (kanonik F6), bukan piksel di tiap foto;
  framing/rotasi antar foto tidak dimodelkan. Wu memakai posisi piksel
  titik tepi dari plat kalibrasi grid — data itu tidak ada di sini.
- Hanya 11 posisi berbeda per kamera; generalisasi spasial ke posisi baru
  **tidak teruji** dan tidak dapat diuji dari data ini.
- Iluminasi Wu tidak teruji (tidak ada data intensitas cahaya).
- X3 hanya 2 foto — semua angka X3 bertanda seru.
- Ini adaptasi (residual diameter, pasca-pengukuran), bukan implementasi
  Wu persis (§1).

## File keluaran (di `~/workspace/paper10_techniques/wu_poly/`)

- `wu_poly_results.csv` — per kamera/mode/metode: baseline MAE/pass,
  in-sample poly9 MAE/pass (+R², kondisi matriks), held-out poly9 /
  ridge1 / ridge10 / quad5 / lin2 / poly9+intersep / quad5+intersep /
  scale2 / mean-only / oracle MAE/pass, dof efektif latih.
- `wu_poly_correlations.csv` — korelasi bias vs x, y, radius, GT (pooled
  dan rata-rata per lubang) + nilai-p.
- `wu_poly_flips.csv` — hitungan gagal→lolos dan lolos→gagal held-out
  (poly9, mean-only, oracle) per kamera/metode.
- `wu_poly_heldout_detail.csv` — 660 baris: tiap lubang-foto held-out
  (bias, bias terkoreksi poly9, base_pass, corr_pass, flip).
- `wu_poly_global.csv` + `wu_poly_global_folds.csv` — varian global
  (poly9 bersama + offset per kamera) vs kontrol offset-saja, per fold.
- `analyze.py`, `global.py` — skrip reproduksi (sistem python3 + pandas;
  baca CSV/JSON saja; tidak ada load `.pth`, tidak ada GPU).
