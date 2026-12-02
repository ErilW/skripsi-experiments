# Verdict 10 Paper — 7 Paper yang TIDAK Dites Sekarang

**Konteks:** skripsi Eril — pengukuran diameter lubang lembaran logam dari foto
statis, protokol skor: 330 crop, skala 4x, per kamera (IP17, X3, X7, webcam_1080,
webcam_2K, webcam_4K, webcam_4K_44cm, webcam_720), GT penggaris
(L01 14,23; L02 15,4; L03 3,4; L04 6,4; L05 13,26; L06 7,29; L07 10,30; L08 10,87;
L09 5,4; L10 8,3; L11 12,3 mm), toleransi GT<5 mm ±0,05; 5–10 mm ±0,1;
>10 mm ±0,2; metrik Bias/MAE/SD/MaxAE + pass count.
**Studi no. 10 yang benar adalah Duba-Sullivan 2026, BUKAN paper satelit.**
**Tanggal verdict:** 2 Des 2026. Pengecekan web dilakukan 2 Des 2026.
**Batasan kerja:** CPU saja, tanpa GPU, tanpa load file `.pth`; tidak ada push ke
Kaggle (kuota GPU habis sejak 1 Des 04:30 WIB — push Kaggle diurus watchdog).

Dari 10 paper, 3 sudah berstatus lain: **Wu 2026** (model SR + koreksi offset,
sudah diuji/dianalisis terpisah), **Du 2026** (Canny+Zernike+δadjust, sudah dites
sebagai DU_CANNY/DU_DELTA), **Lin 2026** (verdict terpisah:
`~/workspace/paper10_techniques/lin/LIN_VERDICT.md` — tercakup ZERNIKE_LS,
tidak diimplementasi ulang). Tujuh paper di bawah ini TIDAK dites sekarang,
dengan alasan konkret per paper.

## Ringkasan

| # | Paper | Verdict | Alasan satu baris |
|---|---|---|---|
| 1 | Tan 2026 PHT | TIDAK BISA dites | Tidak ada kode/bobot publik; retraining butuh dataset mereka + GPU |
| 2 | Zhou 2026 LaESR-Diff | TIDAK BISA / TIDAK COCOK | Difusi, khusus DIC 3D (speckle, displacement), tanpa kode/bobot; skala headline ×8 |
| 3 | Cao 2026 MSCA-EDSR | SR-nya BISA prinsip, TIDAK BISA sekarang; KLT-nya TIDAK RELEVAN | Tanpa bobot publik, SR-nya butuh reimplementasi + retraining + GPU; KLT ukur displacement video, bukan diameter statis |
| 4 | Saif 2026 | TIDAK ADA yang bisa direplikasi | CNN-nya klasifikasi interference, bukan ukur diameter; ukur diameternya Canny+Hough (sudah ada di battery) |
| 5 | Pfann 2026 | TIDAK COCOK | Sistem hardware in-motion (array 5 kamera + stitching + CAD), bukan metode software untuk foto statis |
| 6 | Duba-Sullivan 2026 | TIDAK COCOK | SR 2,5D pada volume X-ray CT (butuh slice tetangga); pada foto 2D tunggal runtuh jadi ESRGAN 2D yang sudah dites |
| 7 | Park 2023 SRGAN 16x | TIDAK DITES sekarang | Model Park sendiri tanpa bobot publik (bukan SRGAN Ledig); 16x di luar cakupan (hanya 2x/3x/4x); butuh retraining + GPU — JANGAN push Kaggle sekarang |

---

## 1. Tan 2026 — PHT (Progressive Hybrid Transformer)

**Paper:** Xinlei Tan, Fupei Wu, Yuchen Li, Weilin Ye, "Progressive hybrid transformer
of image super-resolution for precision measurement", *Measurement* 257 (2026)
118642, DOI 10.1016/j.measurement.2025.118642.
**PDF lokal:** `~/workspace/thesis_knowledge/papers_10/Tan-2026-PHT.pdf`.

### Apa isi papernya sebenarnya

- Model SR Transformer ringan: **PHT, 802K parameter, 3,4 GFLOPs, latensi
  29,8 ms** (Tabel 4, Urban100 ×4) — sekelas SwinIR-light (897K) dan HAT-light
  (886K). Arsitektur (§3.2): Multiple Windows Progressive Attention (MWPA) +
  Single Window Self-Attention (SWSA) + Sliding Window Attention (SWA) +
  Channel Aggregation Attention / CAA (Eq. 11).
- Dua komponen khusus pengukuran (§3.3): **edge loss** (§3.3.3, tambahan di
  atas MSE) dan **sub-pixel edge localization** (§3.3.2, Eq. 12) — tepi
  single-pixel dari EDTER disempurnakan ke sub-pixel dengan interpolasi
  parabola pada peta magnitudo gradien sepanjang arah gradien.
- Eksperimen ukur (§4.3–§4.4, Tabel 3, dataset objek kecil custom mereka):
  PHT MER 0,4349 / MAER 0,2895, terbaik dari 8 model; klaim akurasi ukur
  objek kecil **39% lebih tinggi** dari model suboptimal (Omni-SR).
  Keterbatasan yang diakui penulis (§5): modul lokalisasi tepi sub-pixel
  melibatkan post-processing yang "relatively complex, which may hinder its
  deployment in real-world industrial scenarios".

### Mengapa tidak bisa dites sekarang

1. **Tidak ada kode dan tidak ada bobot publik.** Pernyataan data availability
   di paper: "Data will be made available on request." Tidak ada link GitHub /
   Hugging Face / Zenodo di naskah.
2. **Verifikasi web 2 Des 2026:** pencarian "Progressive Hybrid Transformer
   PHT super-resolution Tan Wu github", "PHT Measurement 118642 github",
   dan variannya TIDAK menemukan repo/kode/bobot Tan dkk. Hasil yang muncul
   hanya "PHT" lain (vehicle re-ID, dan Progressive Focused Transformer /
   PFT-SR — model lain, CVPR 2025) serta HAT (XPixelGroup) yang tidak
   berhubungan. Jadi ketiadaan kode/bobot terkonfirmasi sejauh pencarian
   publik, bukan sekadar asumsi.
3. **Satu-satunya jalan adalah reimplementasi + retraining penuh:** arsitektur
   MWPA/CAA + edge loss harus ditulis ulang dari paper, lalu dilatih pada
   dataset pengukuran mereka — yang juga tidak publik (custom-built
   measurement dataset). Itu pekerjaan training GPU (kuota Kaggle habis;
   dan training SR dari nol berada di luar cakupan komparasi pretrained
   skripsi ini). Tanpa bobot penulis, "PHT" yang dites nantinya bukan PHT
   Tan dkk., melainkan reimplementasi Luffy — tidak bisa diklaim sebagai
   hasil Tan.
4. **Catatan jujur — satu komponen yang berdiri sendiri:** Eq. (12) lokalisasi
   sub-pixel Tan adalah post-processing pada tepi hasil SR, dan secara
   teknis BISA ditulis ulang tanpa PHT. Tapi paper hanya memvalidasinya
   sebagai bagian dari pipeline PHT; mengujinya di atas crop EDSR_x4 akan
   menjadi metode "terinspirasi Tan", bukan "Tan dites", dan perlu
   keputusan + verdict tersendiri. Bukan pekerjaan sekarang.

### Yang dibutuhkan bila suatu saat dites

Kode/bobot resmi penulis (atau izin + dataset training mereka), lalu kernel
Kaggle mengikuti protokol VapSR (330 crop, 4x, MIC_PY tuned + BEST, per
kamera, GT penggaris). Perkiraan beban: model ringan (802K param), inferensi
murah; beban sebenarnya ada di retraining bila bobot tidak ada.

---

## 2. Zhou 2026 — LaESR-Diff (difusi untuk DIC 3D)

**Paper:** Dan Zhou, Hao Li, Chenxi Yao, Hao Chen, "Application research of image
super-resolution reconstruction technology based on diffusion model in 3D digital
image correlation", *Scientific Reports* 16 (2026) 15767,
DOI 10.1038/s41598-026-44638-7.
**PDF lokal:** `~/workspace/thesis_knowledge/papers_10/Zhou-2026-LaESR-Diff.pdf`.

### Apa isi papernya sebenarnya

- **LaESR-Diff = diffusion SR untuk 3D-DIC** (digital image correlation):
  ESRGAN yang dioptimasi (RRDB) menghasilkan input kondisional, lalu proses
  difusi dengan **Laplacian noise schedule** (bukan linear/cosine) + loss
  **ZNCC** (zero-mean normalized cross-correlation) khusus citra speckle.
- Dievaluasi pada dataset **"Stereo-DIC Challenge 1.0"** pada skala ×2/×4/×8,
  headline **×8: PSNR 26,13, SSIM 0,7423**; galat tinggi permukaan −58,6%
  dan galat displacement −67,2% vs bicubic; uji tarik laboratorium (sistem
  stereo virtual QVSS): galat displacement full-field 4,25% → 1,71%.
- Tugasnya: mengkompensasi kehilangan resolusi pada **single-camera stereo
  vision** — mengukur **medan displacement 3D dan tinggi permukaan** dari
  pola speckle yang dicat pada benda uji yang berdeformasi.

### Mengapa tidak bisa / tidak cocok dites

1. **Tidak ada kode/bobot publik.** Data availability: "datasets … available
   from the corresponding author on reasonable request." Pencarian web
   2 Des 2026 hanya menemukan artikel Nature-nya sendiri; tidak ada repo
   LaESR-Diff, tidak ada bobot.
2. **Tugasnya salah untuk skripsi ini.** Yang diukur Zhou adalah displacement
   full-field dan tinggi permukaan 3D dari pola speckle via stereo-DIC —
   butuh pipeline DIC (stereo matching, pola speckle, kalibrasi stereo,
   benda yang berdeformasi). Eril mengukur **diameter statis satu lubang
   pada satu foto**; tidak ada speckle, tidak ada stereo, tidak ada
   deformasi, tidak ada displacement. Tidak ada cara memetakan LaESR-Diff
   ke protokol 330 crop tanpa membangun harness DIC baru — itu proyek lain.
3. **Skala headline ×8.** Protokol Eril mengunci 4x (dan 8x/16x DILARANG
   dalam skripsi-clean). Model ini dievaluasi terutama pada ×8; klaim
   utamanya tidak hidup pada ×4.
4. **Model generatif/difusi — risiko tepi.** Difusi adalah sampling iteratif
   yang mensintesis detail; untuk pengukuran presisi ini berisiko
   menggeser tepi. Ironisnya, Tan dkk. (§1) menyatakan model generatif
   "generally unsuitable for precision measurement, as the additional
   synthesized details can inadvertently alter critical edge features" —
   peringatan yang tepat berlaku untuk LaESR-Diff bila dipakai untuk
   diameter. (Untuk DIC, sintesis speckle justru dibantu loss ZNCC;
   untuk lubang, tidak ada yang menjamin tepi tidak bergeser.)
5. **Beban komputasi:** inferensi difusi = puluhan–ratusan langkah sampling
   per gambar, GPU-berat; jauh lebih mahal dari EDSR/HAT/Real-ESRGAN yang
   sudah dites — tanpa bobot publik, biayanya tidak terbayar oleh
   relevansi yang nol.

### Yang dibutuhkan bila suatu saat dites

Kode/bobot resmi + harness evaluasi DIC (dataset Stereo-DIC Challenge 1.0 +
metrik displacement/height error) — dan tetap bukan protokol diameter 330
crop. Singkatnya: paper ini relevan sebagai preseden "SR membantu pengukuran"
di Bab 2, bukan sebagai kandidat tes.

---

## 3. Cao 2026 — MSCA-EDSR (SR + KLT untuk displacement)

**Paper:** Mingye Cao, Xijun Ye, Wenzhi Zheng, Yuanwen Li, Yonghui Huang,
Jianming Li, "Accuracy enhancement for vision-based displacement measurement by
deep learning-based image super-resolution", *Engineering Applications of
Artificial Intelligence* 177 (2026) 114847.
**PDF lokal:** `~/workspace/thesis_knowledge/papers_10/Cao-2026-displacement.pdf`.

### Apa isi papernya sebenarnya (tiga komponen, §Abstract & §2)

1. **Dataset LR-HR real-world** — pasangan citra LR-HR yang dibangun sendiri
   lewat akuisisi, registrasi, template matching, dan augmentasi (§2, Step 1).
   Bukan dataset sintetik; bukan dataset publik.
2. **MSCA-EDSR** (§3.2) — EDSR baseline yang dimodifikasi: residual block
   pertama diganti **PMSC ResBlock** (Parallel Multi-Scale Convolutional),
   lalu **CAB ResBlock** (Channel Attention Block); urutan PMSC → CAB
   dinyatakan kritis. Klaim: PSNR +3,2% (indoor) / +2,6% (outdoor) dan
   SSIM +2,5% / +0,6% vs EDSR asli.
3. **KLT** (Kanade-Lucas-Tomasi) — tracking titik fitur pada sekuens video
   SR untuk identifikasi displacement struktur (uji geser indoor pada
   bridge bearing; uji vibrasi outdoor pada model jembatan gantung).
   Hasil (Tabel 9, outdoor): MSCA-EDSR-KLT RMSE 0,30 mm vs LR-KLT 0,42 mm
   (−27%; indoor −37,4%).

### Penilaian KLT — TIDAK RELEVAN untuk diameter statis

KLT melacak titik fitur **sepanjang waktu pada video** dan menghasilkan
deret waktu displacement (berapa mm struktur bergeser). Eril memotret
**satu foto statis** dan mengukur **diameter lubang** — tidak ada gerakan,
tidak ada video, tidak ada titik yang dilacak, tidak ada displacement.
Tidak ada bagian KLT yang bisa masuk ke protokol 330 crop. KLT di sini
adalah alat ukur gerak jembatan, bukan alat ukur diameter. Titik.

### Penilaian bagian SR-nya saja — BISA secara prinsip, TIDAK BISA sekarang

- **Secara prinsip bisa:** MSCA-EDSR adalah varian EDSR (keluarga CNN,
  sama seperti EDSR-baseline yang sudah dites). Bila bobotnya ada, protokol
  yang sama berlaku tanpa perubahan: 330 crop, 4x, MIC_PY tuned + BEST,
  per kamera, GT penggaris. Tidak ada yang perlu diubah pada scorer.
- **Tapi sekarang tidak bisa:**
  1. **Tidak ada kode/bobot publik.** Data availability: "Data will be made
     available on request." Pencarian web 2 Des 2026 tidak menemukan repo
     MSCA-EDSR / kode / bobot.
  2. **Mengetesnya berarti reimplementasi + retraining.** Modul PMSC/CAB
     harus ditulis dari deskripsi §3.2, lalu model harus dilatih ulang —
     dan latihannya memakai dataset LR-HR real-world milik Cao (foto lokasi
     jembatan mereka), yang tidak publik. Melatih ulang pada crop Eril
     adalah proyek training baru (GPU Kaggle, kuota habis; dan di luar
     cakupan "komparasi pretrained tanpa fine-tuning" skripsi ini) —
     butuh keputusan eksplisit Eril, bukan jalan pintas.
  3. **Nilai marjinalnya kecil.** EDSR-baseline SUDAH dites (MIC_PY IP17
     MAE 0,101 pass 35/44; ZERNIKE_LS IP17 MAE 0,060 pass 40/44).
     Klaim Cao hanyalah +3,2% PSNR pada data mereka, tanpa bukti diameter
     apa pun. Bila suatu saat ada bobot resmi, ini kandidat antrean
     belakang — bukan prioritas.

### Syarat bila suatu saat dites

Bobot resmi penulis (atau reimplementasi §3.2 + retraining pada dataset
LR-HR yang sebanding + GPU). KLT tetap tidak ikut — hanya SR-nya yang
masuk protokol diameter.

---

## 4. Saif 2026 — kualitatif saja, tidak ada metode yang bisa direplikasi

**Paper:** Yazid Saif et al., "Advancing workpiece dimension measurement:
Integrating AI-based edge detection with machine vision and coordinate
measuring systems", *PLOS ONE* 21(3) (2026) e0342797,
DOI 10.1371/journal.pone.0342797.
**PDF lokal:** `~/workspace/thesis_knowledge/papers/K_saif.pdf`.

### Apa isi papernya sebenarnya

- **CNN-nya adalah classifier, bukan alat ukur.** Arsitektur deep CNN
  transfer-learning (DenseNet-style, Huang et al. 2017, 201 lapisan,
  Eq. 1–2) yang dilatih untuk **mendeteksi dan mengoreksi "interference
  regions"** — cairan pemotong (cutting fluid), serpihan/chips, permukaan
  kasar pasca-roughing — pada citra benda kerja, serta **memprediksi
  circularity**. Outputnya klasifikasi, bukan diameter.
- **Diameternya sendiri diukur oleh CMM dan vision system konvensional:**
  CMM (probe kontak) sebagai acuan, dan vision system dengan pipeline
  **Gaussian blur → Canny edge detection → Hough transform** (Fig. 4,
  §"The implementation of image analysis with algorithms"). Ablasi mereka:
  menghilangkan Gaussian blur menaikkan MAE diameter 0,02–0,03 mm;
  mengubah parameter Hough menimbulkan galat s.d. 0,05 mm.
- **Datanya buatan sendiri:** dua model yang didesain di SolidWorks dan
  di-milling CNC (Prolight 3-axis), plus retraining ~200 citra untuk
  material Delrin. Hasil: CNN akurasi klasifikasi 100% (confusion matrix);
  semua metode deviasi ≤0,05 mm dari nilai aktual; CNN menyamai presisi
  CMM (r = 1,000) pada pengukuran multi-lubang Model 2; ANOVA F =
  34.514.683, p < 0,001.
- Data availability: "All relevant data are within the manuscript and its
  Supporting Information files" — artinya hanya tabel ringkasan, bukan
  dataset/kode/bobot. Tidak ada repo.

### Mengapa tidak ada yang bisa direplikasi

1. **Bagian novelnya (CNN interference classifier) tidak berlaku di setup
   Eril.** Plat Eril difoto backlit sebagai siluet bersih — tidak ada
   cutting fluid, chips, atau tekstur roughing yang perlu diklasifikasi.
   Tidak ada label interference region, tidak ada training set, dan
   tidak ada yang perlu "dikoreksi" sebelum pengukuran.
2. **Bagian ukur diameternya sudah ada di battery.** Canny + Hough
   adalah metode **CANNY_LS** dan **HOUGH** di `battery.py`, sudah terskor
   pada 330 crop EDSR_x4 (mis. HOUGH IP17 MAE 0,087 pass 35/44;
   CANNY_LS IP17 MAE 0,375 pass 2/44 — dari
   `measurements_sr_tuned.csv`). Tidak ada yang baru untuk
   diimplementasi; Saif hanya memakai kombinasi standar itu.
3. **Tidak ada artefak yang bisa diuji ulang.** Tanpa kode, bobot, maupun
   dataset citra milling mereka, klaim "100% akurasi klasifikasi" dan
   "r = 1,000 vs CMM" tidak bisa diverifikasi pada data Eril — dan
   kalaupun bisa, itu menguji classifier mereka pada benda mereka,
   bukan pengukuran diameter pada plat Eril.

### Nilai untuk skripsi

Preseden Bab 2 saja: contoh integrasi deep learning + machine vision + CMM
untuk inspeksi benda kerja, dan bukti bahwa tiap tahap pipeline klasik
(blur, Canny, Hough) berkontribusi 0,02–0,05 mm pada MAE diameter.
Bukan kandidat metode.

---

## 5. Pfann 2026 — sistem hardware + stitching untuk inspeksi in-motion

**Paper:** Eugen Pfann, Santiago Gerling Konrad, Clemens Gamsjäger, "Rapid high
resolution optical sheet metal part dimensioning for in-motion inspection",
*Engineering Research Express* 8 (2026) 186001,
DOI 10.1088/2631-8695/aea3bc.
**PDF lokal:** `~/workspace/thesis_knowledge/papers_10/Pfann-2026-in-motion.pdf`.

### Apa isi papernya sebenarnya

- **Ini sistem hardware, bukan metode software.** Array **5 kamera area-scan**
  (Basler a2A4200-40µm 9 Mpx, lensa 35 mm f/8, 37,6 fps) + panel LED biru
  (~1 kW peak) memotret **lembaran logam yang bergerak 0,4 m/s** di atas
  robot transport / conveyor (§2, Fig. 1–2). Target: part s.d. 1 m, fitur
  s.d. 25 µm, piksel objek nominal **15 µm**.
- **Kontribusi intinya adalah kompensasi gerak + stitching** (§3, Eq. 1–2):
  overlap stereo antar kamera + phase correlation mengukur perpindahan
  vertikal Δz (getaran/jitter transport), lalu deformasi getaran
  "diratakan" pada seksi datar; snapshot berurutan dijahit (stitching)
  menjadi citra utuh part; model CAD menentukan region mana yang layak
  untuk korelasi. Kalibrasi: target distorsi Thorlabs, reprojection error
  ~0,02 px (single) / ~0,2 px (antar kamera).
- **Dimensioning-nya sendiri sederhana:** deteksi tepi pada citra hasil
  jahitan + **virtual CMM (VCMM)** — lingkaran seukuran probe CMM 3 mm
  disentuhkan ke kontur lubang, 4 titik sentuh → least-squares fit pusat
  dan radius (§5, Fig. 6d). Hasil: RMS error **20 µm** pada seksi datar,
  **54 µm** pada seksi 3D s.d. 160 mm (Tabel 1, jarak antar pusat lubang
  vs CMM fisik). §4 membahas limitasi deteksi tepi pada kerf laser /
  chamfer punch.
- Data availability: "The data cannot be made publicly available upon
  publication because the cost of preparing, depositing and hosting the
  data would be prohibitive… available upon reasonable request."
  Tidak ada kode.

### Mengapa tidak bisa dites pada foto statis Eril

1. **Seluruh kontribusi mengandaikan benda bergerak + array kamera + CAD.**
   Eril punya satu foto statis per plat dari satu webcam — tidak ada gerak
   yang perlu dikompensasi, tidak ada snapshot berurutan untuk dijahit,
   tidak ada kamera tetangga untuk stereo, tidak ada model CAD. Tidak ada
   input yang bisa diberikan ke metode Pfann.
2. **Satu-satunya potongan software yang memetakan ke protokol Eril adalah
   VCMM 4-point LSQ circle fit** — dan itu pada dasarnya fitting lingkaran
   aljabar 4 titik, yang sudah tercakup semangatnya oleh LS_KONTUR/Kasa
   di battery (LS_KONTUR IP17 MAE 0,068 pass 38/44 pada EDSR_x4).
   Akurasi 20 µm yang diklaim Pfann didominasi hardware + stitching-nya,
   bukan oleh fit 4 titiknya — jadi meniru VCMM di atas foto statis
   tidak menguji Pfann.
3. **Regim yang berbeda:** piksel 15 µm, part A4 (297×210 mm), kecepatan
   0,4 m/s, lingkungan lini produksi (Magna Automotive). Eril: webcam
   4K/1080/720, plat kecil, foto statis, toleransi 0,05–0,2 mm.
4. **Tidak ada artefak untuk direplikasi** (tanpa kode/data), dan kalaupun
   ada, perangkat kerasnya (5× Basler + LED 1 kW + robot transport)
   tidak ada di lab Eril.

### Nilai untuk skripsi

Preseden Bab 2 untuk inspeksi in-motion dan untuk fakta bahwa deteksi tepi
pada kerf/chamfer punya limitasi (§4) — relevan sebagai pembanding rezim
pengukuran, bukan kandidat tes.

---

## 6. Duba-Sullivan 2026 — SR 2,5D pada X-ray CT (modalitas salah)

**Paper:** Haley Duba-Sullivan, Obaidullah Rahman, Venkatakrishnan Singanallur,
Amirkoushyar Ziabari, "Using 2.5D super-resolution to improve flaw detection
in metal additive manufacturing parts", *Nondestructive Testing and
Evaluation* (2026), DOI 10.1080/10589759.2026.2672578.
**PDF lokal:** `~/workspace/thesis_knowledge/papers/Duba-Sullivan-2026-NDTE-2.5D-Flaw-Detection.pdf`.
**Klarifikasi:** ini studi no. 10 yang benar. Paper satelit (Thegeya dkk.)
BUKAN bagian dari 10 paper dan tidak dipakai di verdict ini.

### Apa isi papernya sebenarnya

- **SR 2,5D pada volume X-ray CT (XCT) part metal additive manufacturing
  (316L stainless steel).** Input: **7 slice LR tetangga** (tengah + 3 di
  tiap sisi) → super-resolve slice tengah saja (Fig. 1); lalu interpolasi
  linear 1D sepanjang sumbu-z untuk resolusi isotropik (§2).
- Backbone **ESRGAN** (generator 23 RRDB + relativistic discriminator;
  loss L1 + perceptual VGG-19 + adversarial), latih 100 epoch, Adam
  lr 1e-4, batch 8. Varian 2,5D hanya mengubah layer konvolusi pertama
  (7 channel input); varian 3D mengganti semua konvolusi ke 3D.
  Tabel 1: 2,5D = 31.197.386 parameter / memori 6,2010 GB — praktis sama
  dengan 2D (31.193.930 / 6,2007 GB); 3D = 124.151.050 parameter /
  75,8162 GB (+1.122,70% memori).
- **Metriknya deteksi cacat, bukan pengukuran dimensi:** porositas
  disegmentasi (Laplacian of Gaussian + hysteresis thresholding +
  connected component + morfologi), lalu precision/recall/F1 vs referensi
  HR. 2,5D menangkap cacat kecil yang dilewatkan 2D, tanpa beban 3D (§4).
- **Datanya XCT asli:** HR = dense-view MBIR 2.132 views (akuisisi ~1,2 jam
  + rekonstruksi 3–4 jam pada sistem 2-GPU); LR = detector binning 4× +
  sparse-view FDK 147 views (voxel 17,28 µm HR / 69,12 µm LR). Sampel
  dibuat via laser powder bed fusion (ORNL).

### Mengapa modalitasnya salah untuk foto optik lubang

1. **Inputnya volume 3D, bukan foto 2D.** Trik "2,5D" hanya bermakna bila
   ada slice tetangga sepanjang sumbu-z yang membawa kontinuitas
   antar-slice. Foto Eril adalah satu citra 2D tunggal per plat — tidak
   ada slice tetangga. Diterapkan pada foto tunggal, metode ini runtuh
   menjadi **ESRGAN 2D biasa — yang sudah dites** (Real-ESRGAN_x4:
   MIC_PY IP17 MAE 0,099 pass 36/44). Tidak ada yang tersisa untuk diuji.
2. **Targetnya salah.** Yang dioptimasi dan dilaporkan adalah F1 deteksi
   porositas internal (cacat volumetrik di dalam logam AM). Tidak ada
   ground truth diameter, tidak ada lubang, tidak ada toleransi —
   tidak ada yang bisa masuk ke protokol Bias/MAE/SD/MaxAE + pass count.
3. **Tidak ada kode/bobot publik** (tidak ada repo di naskah; data latih
   adalah scan XCT ORNL, tidak publik). Backbone-nya pun ESRGAN — sudah
   ada di set naskah Eril.
4. **Analogi yang tidak berlaku:** satu-satunya ide yang bisa "ditransfer"
   adalah konteks tetangga — dan analog terdekat di data Eril adalah
   4 foto per plat, yang BUKAN slice volumetrik melainkan pemotretan
   ulang yang berbeda (posisi/pencahayaan bisa bergeser); protokol
   memang men-skor per foto, bukan menggabungkannya. Jadi tidak ada
   varian 2,5D yang bermakna di sini.

### Nilai untuk skripsi

Preseden Bab 2 bahwa konteks antar-slice membantu SR volumetrik dengan
biaya nyaris nol (+0,01% parameter, +0,005% memori) — dan contoh bersih
bahwa PSNR bukan ukuran keberhasilan inspeksi (mereka menilai dengan
F1 deteksi, §1). Bukan kandidat tes.

---

## 7. Park 2023 — SRGAN 16x (bobot Park sendiri vs SRGAN asli Ledig)

**Paper:** Jun Su Park, Hyo Seon Park, "High-precision dimensional measurement
of a curtain wall cross-section using image super-resolution", *Materials
Research Proceedings* 27 (2023) 223–227,
DOI 10.21741/9781644902455-28.
**PDF lokal:** `~/workspace/thesis_knowledge/papers_10/Park-2023-curtain-wall.pdf`.

### Apa yang sebenarnya dilakukan Park (bukan SRGAN Ledig mentah)

- **Model Park ≠ SRGAN Ledig.** Park memodifikasi SRGAN asli [Ledig dkk.,
  CVPR 2017]: **upscaling 16x** (dua upscale block tambahan, bukan 4x);
  **residual block generator dipangkas 16 → 4**; loss dimodifikasi
  Eq. (1): `l_modified = l_VGG + 10⁻¹·l_MSE + 10⁻²·l_Gen` (VGG + MSE +
  adversarial sekaligus, dengan rasio berbeda dari perceptual loss asli).
  Diskriminator dan detail lain mengikuti SRGAN asli.
- **Training dari nol pada DUA citra saja:** crop 8K dari penampang profil
  curtain wall + kubus referensi; random crop 384×384, batch 5, augmentasi
  flip/rotasi, **30.000 epoch**, Adam lr 1e-4 (s.d. 15.000 epoch) → 1e-5.
- **Pengukuran MANUAL pada level piksel** (belum otomatis — diakui penulis
  sebagai limitasi, bersama asumsi foto harus tepat dari depan /
  fronto-parallel). Kubus referensi mengonversi piksel → mm.
- **Hasil (Tabel 1, 6 dimensi, 1,8–149,2 mm):** MAE **0,4 mm** / MRAE 1,1%
  pada citra SR 16x vs MAE 3,0 mm / MRAE 9,1% pada LR (VGA → 8K).
  Konteks: toleransi tipikal profil curtain wall < 1 mm — jadi 0,4 mm
  "berarti" di konteks mereka, tapi skala galatnya 10× lipat toleransi
  Eril (0,05–0,2 mm) dan objeknya puluhan–ratusan mm, bukan lubang 3,4–15,4 mm.

### Cek sumber bobot publik — bedakan keduanya

| | SRGAN asli (Ledig dkk. 2017) | Model Park 2023 |
|---|---|---|
| Skala | **4x** | **16x** |
| Arsitektur | Generator ResNet 16 residual block, perceptual loss VGG | Generator 4 residual block + 2 upscale block ekstra, loss Eq. (1) |
| Bobot penulis | Link Box di paper (`twitter.box.com/s/lcue6vlrd01ljkdtdkhmfvk7vtjhetog`) — **sudah mati** | **Tidak ada bobot publik** (paper konferensi 5 hlm., tanpa link/repo) |
| Bobot yang beredar | Reimplementasi komunitas + port pihak ketiga, mis. `dongheehand/SRGAN-PyTorch`; Hugging Face `qualcomm/SRGAN` (checkpoint `SRGAN_x4-ImageNet.pth`, dioptimasi untuk device Qualcomm) | Tidak ada — hanya bisa retraining |
| Status verifikasi | Bobot komunitas **bukan bobot penulis terverifikasi SHA**; asal-usulnya retraining/re-upload pihak ketiga. Tidak memenuhi standar "bobot publik terverifikasi" yang dipakai skripsi ini (bandingkan EDSR/HAT/Real-ESRGAN yang SHA-nya terverifikasi) | — |

Verifikasi web 2 Des 2026: arXiv 1609.04802 + ar5iv mengonfirmasi link Box
asli di paper Ledig; pencarian tidak menemukan bobot resmi Ledig yang
masih hidup, dan tidak menemukan apa pun atas nama Park (tidak ada repo,
tidak ada bobot, tidak ada dataset 2 citra latihnya).

### Apa yang dibutuhkan bila suatu saat dites (dan mengapa JANGAN sekarang)

1. **Putuskan dulu model mana yang dites** — keduanya berbeda:
   - *Ledig 4x:* butuh bobot komunitas yang SHA-nya diverifikasi dan
     provenance-nya didokumentasi (bukan bobot penulis); lalu protokol
     standar berlaku (330 crop, 4x, MIC_PY tuned + BEST, per kamera).
     Nilai marjinal rendah: Real-ESRGAN (keturunan SRGAN, GAN
     representative naskah) SUDAH dites; SRGAN asli adalah GAN
     generasi 2017 yang secara PSNR kalah dari SRResNet-nya sendiri,
     dan Tan dkk. (§1) memperingatkan model generatif dapat mengubah
     geometri tepi — risiko nyata untuk diameter.
   - *Park 16x:* butuh **retraining penuh dari nol** (arsitektur modif
     + 30.000 epoch + 2 citra latih Park yang tidak publik). Selain itu
     **16x di luar cakupan skripsi** (skala yang dikunci hanya 2x/3x/4x;
     8x/16x DILARANG di skripsi-clean) — mengujinya butuh protokol baru
     (crop 16x, gambar hasil raksasa, penanganan GT baru), bukan
     sekadar menjalankan scorer yang ada.
2. **Kebutuhan GPU:** inferensi SRGAN = kerja GPU; training 30.000 epoch
   jauh lebih berat. **JANGAN push ke Kaggle sekarang:** kuota GPU Kaggle
   habis sejak 1 Des 04:30 WIB, dan antrean push Kaggle diurus watchdog
   (cron edge-watchdog-10m) untuk SPSR/CFSR/EFDN. Tes SRGAN/Park — bila
   Eril memerintahkannya nanti — masuk antrean lewat watchdog, bukan
   push manual sekarang.
3. **Kebutuhan data:** untuk Park-16x, dua citra latih 8K profil curtain
   wall tidak publik; retraining pada crop Eril akan menjadi model
   berbeda (bukan model Park) dan butuh desain training sendiri.

### Verdict

**TIDAK DITES sekarang.** Park-16x tidak bisa dites tanpa retraining +
GPU + protokol baru di luar cakupan; Ledig-4x secara teknis paling
mungkin (bobot komunitas ada) tapi bobotnya tidak terverifikasi sebagai
bobot penulis, nilai marjinalnya rendah terhadap Real-ESRGAN yang sudah
dites, dan tetap butuh GPU Kaggle yang saat ini habis. Catat di atas
sebagai spesifikasi bila Eril memerintahkan tes ini nanti.

---

## Catatan penutup

- Ketujuh paper di atas tetap berguna sebagai **preseden Bab 2** (masing-masing
  dengan alasan yang tertulis di seksinya), bukan sebagai kandidat tes.
  Yang membedakan "preseden" dari "kandidat tes" di verdict ini: ada tidaknya
  kode/bobot publik yang terverifikasi, cocok tidaknya modalitas/tugas
  dengan foto statis + diameter lubang, dan masuk tidaknya ke protokol
  330 crop / 4x yang berlaku.
- Bila satu paper di atas merilis kode/bobot resmi di kemudian hari,
  verdict per paper harus dibuka ulang — yang berubah hanya status
  ketersediaan artefaknya, bukan penilaian kecocokan tugasnya (khususnya
  Zhou, Saif, Pfann, Duba-Sullivan yang tugasnya memang berbeda).
