# LAPORAN AKHIR — Misi Re-run SR (25–26 Nov 2026)

**Perintah:** Eril, 25 Nov 23:50 WIB ("MIC + grid search parameter + model SR + pembanding GT", tanpa training) dan 26 Nov 08:09 WIB ("jalan kan sampai bisa semua model", "kan ada kaggle", "gas, jangan alasan").
**Status misi: SELESAI PENUH.** Inference 1.716/1.716 jalan, semua 6 model bisa di semua kamera/resolusi. Skoring 2.288 entri selesai (2.278 OK, 10 ERROR, 0 MISSING). Laporan ini + file skor + log verifikasi adalah deliverable akhir.
**Yang tidak disentuh:** naskah skripsi dan kode runtime app (sesuai perintah).

## 1. Ringkasan eksekutif

1. **Semua model bisa.** EDSR, RCAN, SwinIR, HAT, Real-ESRGAN, LDL — masing-masing 286/286 crop (webcam 4K/2K/1080/720 + Poco X7 + Poco X3 + iPhone 17 Pro), n_failed 0. Gap lama tertutup: EDSR HP 110/110 (dulu tidak pernah jalan), HAT IP17 44/44 (dulu OOM 21/44), LDL HP 110/110 (dulu tidak ada), BICUBIC HP 110/110 (dulu tidak dibuat).
2. **Varian MIC terbaik per model (pooled, mm):** webcam — BICUBIC 0,2719, LDL 0,2784, EDSR 0,2785, RCAN 0,2808, SwinIR 0,2817, HAT 0,2820, Real-ESRGAN 0,3045, RAW 0,3151. HP — BICUBIC 0,1891, HAT 0,1913, SwinIR 0,1914, RCAN 0,1944, EDSR 0,1945, RAW 0,1947, LDL 0,2022, Real-ESRGAN 0,2074 (app_MIC; grid terbaiknya 0,2641).
3. **BICUBIC (tanpa deep learning) menang pooled di kedua kamera** pada varian terbaik masing-masing. Ini temuan jujur yang harus masuk naskah: SR menang jelas di webcam 4K (0,198 lawan RAW 0,280) dan 2K (0,353 lawan 0,424), tipis di 1080/720, dan tidak menang di HP (SR 0,191 lawan RAW 0,195).
4. **Tidak ada satu varian MIC yang benar untuk semua kamera.** Webcam minta mask kasar (5/3) + offset +10; HP minta PRECISE + offset −10. Arah optimum berbalik karena Bias dasar kedua kamera berlawanan tanda (webcam oversize, HP undersize) — varian bekerja sebagai kalibrasi bias, bukan peningkatan akurasi intrinsik. Rinci di §4.
5. **Dimensi parameter paling berpengaruh adalah mask, lalu offset; parabola praktis nol** (ΔMAE ≤0,0017 mm, kecuali RAW webcam +0,0106).
6. **Anomali app_MIC terdiagnosis (bukan tebakan):** penyebabnya morph close 5×5 di `segment_hole_mask`, yang menutup lembah gelap sempit (undershoot ringing SR, 1–4 px) tepat di tepi lubang yang membatasi MIC grid. Δ pooled +0,089 mm webcam dan +0,063–0,121 mm HP; 98,2% pasangan Δ ≥ 0. Di webcam Δ menumpuk di atas Bias positif menjadi MAE 0,42; di HP Δ yang sama mengompensasi Bias negatif menjadi MAE 0,20. Rinci di §4.8.
7. **2K adalah resolusi webcam terburuk** (MAE 0,353–0,424, Bias +0,31 s.d. +0,42) — semua model kena termasuk RAW. Penyebabnya belum terdiagnosis; diduga skala/optik setelan 2K, bukan efek model.
8. **Hijau (±0,05 mm) tetap langka:** webcam 0–3/11 lubang; HP 16–26/110 pengukuran pada varian terbaik.
9. **LS_KONTUR kalah telak** (MAE webcam SR ~0,51, RAW 0,41; HP SR ~0,30, RAW 0,25) — ia mengukur lingkaran luar, bukan ukuran fungsional.

## 2. Metode

- **Desain:** MIC + grid search parameter + model SR + pembanding GT (GT jangka sorong 11 lubang hanya penilai; skala SIMPLE: 4K 0,10103; 2K 0,15189; 1080 0,20175; 720 0,30400; X7 0,12087; X3 0,05618; IP17 0,06729 mm/px).
- **Grid MIC (30 varian):** distance transform DIST_L2 mask PRECISE/5/3 × parabola subpiksel on/off × threshold offset −10/−5/0/+5/+10, plus 6 pick stagnan, plus app MIC (core/mic.py: PRECISE + parabola, segmentasi Otsu + blur 5×5 + morph close 5×5 + komponen terdekat pusat ROI), plus LS_KONTUR sebagai pembanding. Diameter = 2 × radius MIC; d_mm = d_px / factor × skala (factor 1 RAW, 4 SR/Bicubic).
- **Model:** EDSR, RCAN, SwinIR, HAT, Real-ESRGAN (skripsi) + LDL (pembanding saja) + RAW + BICUBIC. Tanpa training, bobot pretrained saja. Repo/commit terkunci per model (EDSR sanghyun-son/EDSR-PyTorch; RCAN yulunzhang/RCAN @72ae665; SwinIR JingyunLiang/SwinIR; HAT XPixelGroup/HAT @e76bed7; Real-ESRGAN xinntao/Real-ESRGAN @2ed9863 + BasicSR; LDL csjliang/LDL @2d22ddd).
- **Jalur GPU:** Modal TERBLOKIR (workspace ac-oH2I6sVFtBO7V9CdHTCQar spend limit, 0/1716). Atas perintah Eril 26 Nov 08:09 WIB, misi pindah ke Kaggle (override khusus misi ini atas stop Kaggle 18 Nov). Akun erilsanjayatif2023 (EDSR/RCAN/SwinIR/HAT) + uverstiffilm (Real-ESRGAN/LDL). Dataset: hr-rerun-crops-286 (286 crop, kedua akun) + 6 dataset bobot hr-rerun-w-&lt;model&gt; (semua sha256 lokal terverifikasi cocok sebelum upload). Kernel: hr-rerun-&lt;model&gt;-x4 (GPU, internet on, private).
- **Perbaikan agar semua bisa:** HAT ditambah tiled inference (tile 256 px, overlap 32 px, aktif bila max(H,W) &gt; 512) untuk crop IP17 sampai 864 px; EDSR v1 OOM 16 crop HP besar (T4 14,56 GiB) diperbaiki dengan tiling yang sama + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, re-push v2 COMPLETE 286/0. RCAN dimuat langsung dari `RCAN_BIX4.pt` (Kaggle auto-unzip dataset); LDL dipatch nama file `RRDB+LDL` → `RRDBLDL` (Kaggle menghilangkan `+`).
- **Skorer:** `score_mic_rerun.py` tervalidasi (reproduksi angka grid lama selisih 0,0000). Adapter `score_mic_rerun_new.py` hanya mengubah konfigurasi I/O (input dari `sr_out_new/`, LDL masuk MODELS_HP, Bicubic dibuat lokal dengan cara sama seperti `prep_citra.py`); diff membuktikan tidak ada badan fungsi ukur yang berubah. Validasi silang: 72.712 baris OK berpasangan lama–baru, hanya 4 nilai berbeda (≤0,0005 mm, HAT X3_L07, §5).
- **Penggaris tiap angka:** MIC, kalibrasi SIMPLE, mm; n disebut di tiap tabel. Pooled = gabungan semua pengukuran mentah, bukan rata-rata MAE per resolusi.

## 3. Hasil

### 3.1 Inference — semua model bisa

| Model | Kernel (akun) | Waktu (detik) | n_ok / n_failed | Strict-load (tensor, 0 missing/unexpected/mismatch) |
|---|---|---|---|---|
| EDSR | erilsanjayatif2023/hr-rerun-edsr-x4 v2 | 2309,9 | 286 / 0 | 142 |
| RCAN | erilsanjayatif2023/hr-rerun-rcan-x4 | 689,7 | 286 / 0 | 1634 |
| SwinIR | erilsanjayatif2023/hr-rerun-swinir-x4 | 844,0 | 286 / 0 | 550 |
| HAT | erilsanjayatif2023/hr-rerun-hat-x4 | 2171,7 | 286 / 0 | 864 |
| Real-ESRGAN | uverstiffilm/hr-rerun-realesrgan-x4 | 1179,7 | 286 / 0 | 702 |
| LDL | uverstiffilm/hr-rerun-ldl-x4 | 1197,0 | 286 / 0 | 702 |

Per model: 44×4K, 44×2K, 44×1080, 44×720, 44 IP17, 44 X7, 22 X3 = 286. Output di `sr_out_new/<model>/output/` + `status.json`. Kendala yang dihadapi: limit 2 sesi GPU per akun (SwinIR/HAT antre), biner kaggle sempat hilang lalu diinstal ulang, EDSR v1 OOM (diperbaiki, §2).

### 3.2 Tabel utama — MAE pooled (mm), webcam + HP

Kolom: (a) varian terbaik per model; (b) varian grid lama grid_mask5_nopara_off0; (c) app_MIC; (d) LS_KONTUR.

**Webcam pooled (n maks 176)**

| Model | (a) Terbaik — varian | MAE | Bias | SD | (b) grid lama: MAE / Bias | (c) app_MIC: MAE / Bias | (d) LS: MAE / Bias |
|---|---|---|---|---|---|---|---|
| BICUBIC | grid_mask3_nopara_off10 | 0,2719 | +0,1442 | 0,3123 | 0,3342 / +0,3028 | 0,4443 / +0,4284 | 0,5217 / +0,5217 |
| LDL | grid_mask5_nopara_off10 | 0,2784 | +0,1831 | 0,2904 | 0,2905 / +0,2100 | 0,4176 / +0,3995 | 0,5054 / +0,5054 |
| EDSR | grid_mask5_nopara_off10 | 0,2785 | +0,1883 | 0,2878 | 0,2927 / +0,2208 | 0,4189 / +0,4005 | 0,5069 / +0,5069 |
| RCAN | grid_mask5_nopara_off10 | 0,2808 | +0,1940 | 0,2876 | 0,2906 / +0,2201 | 0,4201 / +0,4016 | 0,5069 / +0,5069 |
| SwinIR | grid_mask5_nopara_off10 | 0,2817 | +0,1941 | 0,2866 | 0,2919 / +0,2230 | 0,4186 / +0,4009 | 0,5055 / +0,5055 |
| HAT | grid_mask5_nopara_off10 | 0,2820 | +0,1970 | 0,2857 | 0,2986 / +0,2292 | 0,4221 / +0,4037 | 0,5090 / +0,5090 |
| Real-ESRGAN | grid_mask3_nopara_off0 | 0,3045 | +0,0781 | 0,3705 | 0,3103 / +0,2167 | 0,4430 / +0,4169 | 0,5113 / +0,5113 |
| RAW | grid_mask3_nopara_off10 | 0,3151 | +0,2237 | 0,3152 | 0,3572 / +0,3442 | 0,4476 / +0,4471 | 0,4132 / +0,4107 |

**HP pooled (n maks 110; Real-ESRGAN 107)**

| Model | (a) Terbaik — varian | MAE | Bias | SD | (b) grid lama: MAE / Bias | (c) app_MIC: MAE / Bias | (d) LS: MAE / Bias |
|---|---|---|---|---|---|---|---|
| BICUBIC | grid_PRECISE_nopara_off-5 | 0,1891 | −0,0528 | 0,2438 | 0,2129 / −0,1165 | 0,2023 / −0,0395 | 0,3068 / +0,3051 |
| HAT | grid_PRECISE_para_off-10 | 0,1913 | −0,0801 | 0,2390 | 0,2323 / −0,1622 | 0,1997 / −0,0602 | 0,3043 / +0,3023 |
| SwinIR | grid_PRECISE_para_off-10 | 0,1914 | −0,0748 | 0,2408 | 0,2268 / −0,1617 | 0,2047 / −0,0672 | 0,3030 / +0,3010 |
| RCAN | grid_PRECISE_para_off-10 | 0,1944 | −0,0843 | 0,2391 | 0,2336 / −0,1676 | 0,2014 / −0,0646 | 0,3036 / +0,3016 |
| EDSR | grid_PRECISE_para_off-10 | 0,1945 | −0,0800 | 0,2405 | 0,2309 / −0,1689 | 0,2042 / −0,0608 | 0,3037 / +0,3018 |
| RAW | grid_PRECISE_nopara_off10 | 0,1947 | −0,0182 | 0,2510 | 0,2144 / +0,0017 | 0,2110 / +0,1650 | 0,2486 / +0,2444 |
| LDL | grid_PRECISE_para_off-10 | 0,2022 | −0,1063 | 0,2411 | 0,2400 / −0,1825 | 0,2036 / −0,0623 | 0,3040 / +0,3020 |
| Real-ESRGAN | app_MIC (grid terbaik 0,2641) | 0,2074 | −0,0836 | 0,2561 | 0,3374 / −0,3049 | 0,2074 / −0,0836 | 0,3065 / +0,3043 |

Bacaan: webcam — SR mengalahkan RAW tapi tipis (selisih antar-model SR hanya 0,010 mm LDL lawan HAT); BICUBIC terbaik. HP — semua model rapat 0,189–0,202 kecuali Real-ESRGAN; RAW 0,1947 praktis setara SR terbaik (HAT 0,1913). Bias berlawanan tanda antar kamera (webcam positif, HP negatif) — kunci §4. LS_KONTUR selalu oversize besar (Bias = MAE-nya, hampir semua error positif).

### 3.3 Per resolusi / per HP — varian terbaik + MAE (mm)

**Webcam 4K (n=41–44):** LDL 0,1983 (mask5_off0); EDSR 0,1984; HAT 0,1996; RCAN 0,2014; SwinIR 0,2025; Real-ESRGAN 0,2034; BICUBIC 0,2562; RAW 0,2795.
**Webcam 2K (n=44, terburuk):** RCAN 0,3534; LDL 0,3539; EDSR 0,3540; SwinIR 0,3541; HAT 0,3556; Real-ESRGAN 0,3582; BICUBIC 0,3696; RAW 0,4240 — semua grid_mask3_nopara_off10, Bias +0,31 s.d. +0,42.
**Webcam 1080 (n=44):** RCAN 0,2134; HAT 0,2165; LDL 0,2162; SwinIR 0,2187; EDSR 0,2208; BICUBIC 0,2309; Real-ESRGAN 0,2394; RAW 0,2513.
**Webcam 720 (n=44):** BICUBIC 0,2309 (terbaik); EDSR 0,2462; SwinIR 0,2508; LDL 0,2530; RCAN 0,2575; HAT 0,2595; RAW 0,2682; Real-ESRGAN 0,2905.
**HP X7 (n=41–44):** HAT 0,1574; SwinIR 0,1580; BICUBIC 0,1603; EDSR 0,1655; RCAN 0,1655; RAW 0,1660; LDL 0,1734; Real-ESRGAN 0,1860.
**HP X3 (n=22):** LDL 0,1806; HAT 0,1830; SwinIR 0,1831; EDSR 0,1834; RCAN 0,1834; BICUBIC 0,1841; RAW 0,2077; Real-ESRGAN 0,2160. Model SR hampir identik (0,1830–0,1834) — yang membedakan adalah kamera, bukan model.
**HP IP17 (n=44):** RAW 0,2102 (terbaik); BICUBIC 0,2180; HAT 0,2199; EDSR 0,2201; SwinIR 0,2203; RCAN 0,2197; LDL 0,2362; Real-ESRGAN 0,3581 (grid; app_MIC-nya 0,2370).

### 3.4 Hijau (|error| ≤ 0,05 mm)

Webcam per lubang (rata-rata error per lubang): BICUBIC 3/11, Real-ESRGAN 3/11, EDSR 1/11, RAW 1/11, HAT 1/11, SwinIR 1/11, RCAN 0/11, LDL 0/11 (varian terbaik); per pengukuran 19–30/~175 (11–17%). HP per pengukuran (varian terbaik): BICUBIC 26/110, SwinIR 26/110, HAT 25/110, LDL 24/110, EDSR 23/110, RCAN 23/110, RAW 17/110, Real-ESRGAN 19/107 (app_MIC) — naik dari 13–21 pada varian grid lama. X7 menyumbang hijau terbanyak (12–15/44); IP17 paling sedikit (6–8/44).

### 3.5 ERROR dan NaN

10 entri ERROR (varian ALL), identik lama dan baru: 4K_001057_L09 (EDSR/LDL/RCAN/SwinIR), 4K_001057_L11 (HAT/SwinIR), 4K_001104_L10 (SwinIR), X7 L03 (Real-ESRGAN, 3 foto). Penyebab: `segment_crop(offset=0): tidak ada komponen lolos filter`. Pola: lubang kecil (L03, GT 3,18 mm) + foto bermasalah. Tambahan 120 baris NaN per-varian (komponen tidak ditemukan pada offset tertentu; off+10 terbanyak 48, off−10 paling sedikit 12; tidak ada NaN pada pick_*, app_MIC, LS_KONTUR). Koreksi: "Real-ESRGAN X7 3 crop" bukan cakupan OK baru — ketiganya sudah ERROR di skor lama; yang benar-benar baru di X7_L03 adalah BICUBIC/EDSR/LDL (NaN parsial off+5/+10).

### 3.6 Lama vs baru (varian grid lama grid_mask5_nopara_off0)

Webcam: identik persis, 8/8 model ΔMAE 0,0000. HP: RAW/RCAN/Real-ESRGAN/SwinIR identik 0,0000; BICUBIC/EDSR/LDL cakupan baru (110/110 OK, dulu MISSING/tidak ada); HAT ΔMAE +0,0403 murni efek komposisi — 32 crop tambahan (X3 +11, MAE 0,2668; IP17 +21, MAE 0,3639) memang lebih sulit, bukan perubahan skor.

## 4. ALASAN — kenapa tiap nilai parameter bagus (dari angka + teori)

Aturan baca: tiap klaim di bawah ini didukung angka dari `scores_rerun_new.csv` (n disebut) dan teori yang perilakunya terkonfirmasi di data. Teori yang hanya konsisten dengan data ditulis sebagai "konsisten dengan data", bukan sebagai fakta terukur.

### 4.1 Mask distance transform — dimensi paling berpengaruh

**Angka.** EDSR webcam pooled (parabola off, offset 0): PRECISE MAE 0,3584 / Bias +0,2905; mask 5 MAE 0,2927 / Bias +0,2208; mask 3 MAE 0,2934 / Bias +0,0881 (n=175). Rentang MAE antar-mask 0,0657 mm. HAT HP pooled: PRECISE 0,2118 / −0,1381; mask 5 0,2323 / −0,1622; mask 3 0,3848 / −0,3498 (n=110) — rentang 0,1730 mm. RAW webcam: PRECISE 0,4334 / +0,4294; mask 5 0,3572 / +0,3442; mask 3 0,3366 / +0,2694 (n=176).

**Mekanisme (teori + data).** Urutan diameter yang terbaca selalu PRECISE &gt; mask 5 &gt; mask 3 (Bias menurun monoton di semua kombinasi yang diuji). Ini sesuai sifat distance transform chamfer: mask kasar meremehkan jarak Euclidean sejati, makin kasar makin kecil bacaannya; PRECISE (eksak) membaca paling besar. Selisih sistematis PRECISE lawan mask 5 pada Bias sekitar +0,07 mm (EDSR webcam, offset 0) — sekitar 0,7% dari diameter tipikal ~10 mm. Karena MIC = 2 × jarak maksimum, tiap pergeseran sistematis distance transform langsung menjadi pergeseran diameter.

**Kenapa optimumnya berbalik antar kamera.** Webcam punya Bias dasar positif (oversize, +0,19 s.d. +0,30 pada varian terbaik) sehingga mask yang membaca lebih kecil (5/3) mengompensasi dan MAE turun; PRECISE yang membaca paling besar justru memperparah oversize (MAE 0,3584). HP punya Bias dasar negatif (undersize, −0,08 s.d. −0,16) sehingga PRECISE yang membaca paling besar mengompensasi dan MAE turun; mask 3 yang membaca paling kecil memperparah undersize sampai katastrofal (HAT HP MAE 0,3848, Bias −0,3498). **Jadi mask bekerja sebagai kalibrasi bias sistematis.** Di 2K, Bias dasarnya paling positif (+0,32 s.d. +0,42) sehingga mask 3 — yang membaca paling kecil — menjadi yang terbaik (EDSR 2K: mask 3 off10 MAE 0,3540 lawan mask 5 off10 0,4469). Di 4K, mask 3 malah overkoreksi (EDSR 4K mask 3 off10 Bias −0,1341, MAE 0,2811, lawan mask 5 off10 Bias +0,0344, MAE 0,1984). Tidak ada mask yang benar secara absolut; yang benar adalah mask yang membatalkan Bias kombinasi model+kamera itu.

### 4.2 Threshold offset — dimensi kedua

**Angka.** EDSR webcam pooled (mask 5, parabola off): offset −10 MAE 0,3140 / Bias +0,2564; −5 0,3045 / +0,2413; 0 0,2927 / +0,2208; +5 0,2896 / +0,2070; +10 0,2785 / +0,1883 (n=174–175). HAT HP pooled (PRECISE, nopara): −10 0,1914 / −0,0808; −5 0,1994 / −0,1085; 0 0,2118 / −0,1381; +5 0,2208 / −0,1588; +10 0,2343 / −0,1801 (n=109–110). RAW webcam (mask 5): −10 0,4013 / +0,3963 → +10 0,3304 / +0,3071. Rentang MAE antar-offset 0,0355–0,0709 mm.

**Mekanisme.** Offset menggeser threshold Otsu: offset positif menaikkan ambang → daerah biner lubang mengecil → diameter mengecil; offset negatif sebaliknya. Data menunjukkan Bias turun monoton dengan offset naik di kedua kamera (kemiringan sekitar −0,017 mm Bias per +5 offset pada EDSR webcam). Karena itu webcam (Bias positif) membaik ke offset +10 dan HP (Bias negatif) membaik ke offset −10 — konsisten di kedua mask (cek PRECISE-offset menunjukkan arah yang sama). Offset 0 (default) bukan yang terbaik di kamera mana pun, tetapi berada di tengah dan aman.

**Batas offset.** Offset ekstrem membuat komponen hilang: NaN paling sering di off+10 (48 baris) dan off+5 (36), paling jarang di off−10 (12). Yang hilang hampir selalu lubang kecil L03 (GT 3,18 mm) pada ambang yang "salah" untuk kameranya (X7_L03 hanya di off+5/+10). Jadi offset bukan bebas dipilih sejauh-jauhnya — ada batas hilangnya komponen.

### 4.3 Parabola subpiksel — praktis tidak berpengaruh

**Angka.** EDSR webcam (mask 5, off 0): parabola off MAE 0,2927 / Bias +0,2208; on 0,2944 / +0,2232 (ΔMAE +0,0017, n=175). HAT HP: off 0,2323 / −0,1622; on 0,2319 / −0,1614 (ΔMAE −0,0004, n=110). Perkecualian: RAW webcam +0,0106 MAE (0,3572 → 0,3678).

**Alasan.** Parabola menginterpolasi puncak distance transform yang sudah halus — puncaknya datar dalam skala 1 px sehingga koreksi subpikselnya di bawah 0,002 mm, jauh di bawah SD pengukuran (~0,25 mm). Parabola bukan variabel keputusan: on/off boleh dipilih mana saja tanpa mengubah kesimpulan. Pilihan grid lama (off) tetap sah; pilihan app (on) juga tidak merugikan — yang merugikan app bukan parabolanya (§4.8).

### 4.4 Tidak ada satu varian untuk semua kamera — dan apa artinya

Varian terbaik per kamera: webcam SR grid_mask5_nopara_off10 (BICUBIC/RAW grid_mask3_nopara_off10); HP SR grid_PRECISE_para_off-10 (BICUBIC grid_PRECISE_nopara_off-5; RAW grid_PRECISE_nopara_off10). Varian grid lama (mask 5, off 0) berada di tengah dan bukan yang terbaik di kamera mana pun — tetapi ia netral: tidak mengoptimalkan satu kamera dengan mengorbankan yang lain. Dua cara pakai yang jujur untuk naskah: (a) laporkan perbandingan model pada SATU varian tetap (grid lama) agar adil, lalu tunjukkan tabel varian terbaik sebagai analisis sensitivitas; atau (b) pakai varian terbaik per kamera dan nyatakan eksplisit bahwa varian itu adalah kalibrasi bias per kamera, bukan keunggulan metode. Yang tidak boleh: memilih varian terbaik per model secara diam-diam lalu mengklaimnya sebagai perbandingan yang adil — karena "terbaik" di sini sebagian besar adalah pembatalan Bias, bukan akurasi intrinsik.

### 4.5 Kenapa SR menang di webcam tapi tidak jelas di HP — dan kenapa BICUBIC menang pooled

**Angka.** Webcam 4K: SR 0,198–0,203 lawan RAW 0,2795 (SR menang ~0,08 mm). 2K: SR 0,353–0,356 lawan RAW 0,4240. 1080: SR 0,213–0,220 lawan RAW 0,2513. 720: BICUBIC 0,2309, SR 0,246–0,290, RAW 0,2682. HP pooled: SR 0,191–0,202 lawan RAW 0,195 — praktis setara; di X3 dan IP17, model SR hampir identik satu sama lain (X3 0,1830–0,1834; IP17 0,2197–0,2203), artinya yang membedakan adalah kamera, bukan model.

**Alasan.** Pola ini sama dengan temuan grid lama dan konsisten dengan penjelasan geometri: pembatasnya adalah geometri pengambilan (jarak kerja 30 cm, lensa lebar, paralaks ketebalan), bukan jumlah piksel. Di webcam 4K, SR menambah ketajaman tepi sehingga MIC lebih stabil dan Bias mengecil; di HP, geometri yang sama mendominasi dan tambahan ketajaman tidak mengubah Bias dasar (HP undersize −0,08 s.d. −0,17 untuk semua model). BICUBIC menang pooled karena varian terbaiknya (mask 3 off10 webcam, PRECISE off−5 HP) adalah yang terbaik di SEMUA resolusi untuk Bicubic, sementara model SR butuh mask berbeda per resolusi (2K minta mask 3, 4K minta mask 5) — jadi pada satu varian pooled, SR kehilangan keunggulan 2K-nya (EDSR 2K mask 5 off10 0,4469 lawan mask 3 off10 0,3540). Selisih pooled BICUBIC lawan EDSR hanya 0,0066 mm — tipis, dan sepenuhnya dijelaskan mekanisme ini, bukan keunggulan Bicubic sebagai metode.

### 4.6 Kenapa 2K terburuk (terbuka, belum terdiagnosis)

Semua model termasuk RAW dan BICUBIC paling buruk di 2K (MAE 0,353–0,424; Bias +0,31 s.d. +0,42), di bawah 4K, 1080, dan 720 — tidak monoton terhadap resolusi. Karena semua model kena sama, penyebabnya bukan model SR melainkan kamera/setelan 2K itu sendiri (skala 0,15189 mm/px atau optik pada setelan itu patut dicurigai). Penyebab pastinya belum terdiagnosis; jangan diklaim sebagai efek resolusi.

### 4.7 Kenapa LS_KONTUR kalah dan Real-ESRGAN terburuk

LS_KONTUR (fit lingkaran least-squares pada seluruh kontur) selalu oversize besar: Bias +0,41 s.d. +0,52 webcam dan +0,24 s.d. +0,31 HP; MAE-nya praktis sama dengan Bias-nya (hampir semua error positif). Alasannya: Kasa mengukur lingkaran luar dari seluruh titik kontur, sehingga titik tepi yang rusak/menyimpang menarik diameter membesar; MIC mengukur lingkaran dalam terbesar sehingga kebal terhadap titik tepi yang rusak. Real-ESRGAN terburuk karena GAN menghalusinasi detail tepi: SD grid-nya paling besar (webcam 0,3705; HP IP17 0,5404) dan Bias-nya tidak stabil (webcam +0,0781 pada varian terbaik tetapi +0,2167 pada varian lama; HP IP17 grid −0,3395). Polanya acak per crop — sesuai mekanisme halusinasi, bukan bias sistematis.

### 4.8 Diagnosis anomali app_MIC — morph close 5×5 (terbukti eksperimen)

**Angkanya.** app_MIC lawan varian grid terbaik: webcam EDSR +0,1404 MAE (0,4189 lawan 0,2785; Bias +0,4005 lawan +0,1883); webcam RAW +0,1325; 2K EDSR +0,2342 (Bias +0,5882); HP EDSR hanya +0,0097 (X7), +0,0077 (X3), +0,0195 (IP17). Selisih berpasangan app − grid (PRECISE off0) atas seluruh CSV (n=2.278): rata-rata +0,089 mm webcam dan +0,063 s.d. +0,121 mm HP; 98,2% pasangan Δ ≥ 0 — satu arah positif.

**Eksperimen (16 crop × RAW/EDSR = 28 run).** Kedua rute memilih komponen yang SAMA di 28/28 run (IoU mask 0,997–1,000; luas app hanya 0–155 px lebih besar). Logika invert app tidak pernah terpicu (pusat ROI terang di semua run). Jadi hipotesis "app salah pilih komponen" GUGUR. Dekomposisi pada mask yang sama membuktikan penyebabnya: parabola menambah ≤+0,017 mm (dapat diabaikan), sedangkan morph close 5×5 menambah +0,10 s.d. +0,35 mm per crop SR yang kena — dengan hanya 4–155 piksel tambahan. Piksel tambahan itu berada tepat pada radius yang membatasi MIC lama.

**Mekanisme (profil gray 4K_001110_L06 EDSR).** Sepanjang jari-jari dari pusat MIC: r=131–137 gray 242–251 (terang), r=138: 138, r=139: 69, r=140–141: 82 (lembah gelap 1–4 px), r≥142 terang kembali. Lembah itu persis di radius MIC lama 139,46 px — dialah pembatasnya. Di lokasi yang sama pada crop RAW, gray rata-rata 134–156 dan 83–97% pikselnya terang — jadi lembah gelap itu diciptakan SR (undershoot ringing tepi hasil upscaling), bukan fitur tepi asli. Close 5×5 menjembatani lembah selebar ≤2 px itu, menghilangkan pembatas, dan MIC melonjak ke pembatas berikutnya. Pada 11/14 crop RAW webcam, close menambah 0 px (siluet RAW mulus pada skala 5 px); pada 3 crop RAW HP besar, close juga menambah +0,27–0,36 mm (takik tepi asli yang terekam tajam kamera HP).

**Kenapa webcam tampak jauh lebih buruk, HP tidak — dua lapis.** (1) Δ close satu arah positif dan besarnya mirip di kedua kamera (+0,089 mm webcam vs +0,063–0,121 mm HP) — close bukan "bug webcam". (2) Bias dasar grid berlawanan tanda: webcam sudah oversize (+0,19 s.d. +0,30) sehingga +Δ menumpuk menjadi app Bias +0,40 / MAE 0,42; HP undersize (−0,08 s.d. −0,16) sehingga +Δ yang sama justru mengompensasi menjadi app Bias −0,06 / MAE 0,20 — bahkan mengalahkan grid_mask5_off0 HP (MAE 0,21–0,34). Anomali diperparah 2K (Bias dasar +0,32 s.d. +0,42 → app Bias +0,58 s.d. +0,66).

**Implikasi untuk app.** app_MIC apa adanya mengukur sistematis terlalu besar pada citra SR. Perbaikan yang benar adalah menyamakan rute segmentasi app dengan varian grid terbaik per kamera — bukan sekadar mematikan close (grid PRECISE sendiri bukan varian terbaik di webcam). Catatan: perbaikan ini BELUM diimplementasikan (kode app tidak disentuh dalam misi ini).

## 5. Verifikasi (log)

- **Dataset Kaggle (8/8 ready):** hr-rerun-crops-286 (286 PNG, 6.840.388 byte) di kedua akun + 6 dataset bobot; sha256 lokal 6 bobot cocok semua sebelum upload (EDSR 9e3f53d1…; RCAN zip 44d97388…; SwinIR 4e78e33f…; HAT 4ee053c4…; Real-ESRGAN 4fa0d389…; LDL 5eafbbb4…).
- **Kernel (6/6 COMPLETE, v1 kecuali EDSR v2):** strict-load 0 missing/unexpected/mismatch (EDSR 142, RCAN 1634, SwinIR 550, HAT 864, Real-ESRGAN 702, LDL 702 tensor). Log LDL: `attached weight verified … net_g_DF2K_RRDBLDL.pth (66919232 bytes, sha256 5eafbbb4842d…)`; tidak ada baris gdrive/download.
- **Piksel lawan output lama:** 1.464 pasangan tumpang tindih diperiksa (Worker-5, komprehensif) — 1.463 max abs diff 0; satu-satunya yang beda HAT X3_1795253041471_L07 (max abs diff 6, mean 0,0026, 26.557/5.494.336 px). Koordinator memeriksa sendiri: HAT IP17, EDSR webcam, RCAN X7, LDL 1080, Bicubic 2K — semua max abs diff 0.
- **Skorer:** reproduksi angka grid lama selisih 0,0000 (skor lama); adapter baru hanya ubah konfigurasi I/O (diff diperiksa); validasi silang baru–lama: 72.712 baris OK berpasangan, hanya 4 nilai berbeda (≤0,0005 mm, semua HAT X3_L07 — efek re-run GPU, bukan bug adapter; bila adapter mengubah logika, perbedaannya akan sistematis di banyak crop).
- **Bicubic baru** identik dengan `citra/BICUBIC/` lama (max abs diff 0, 5 crop).
- **HAT X3_L07:** 4 mismatch d_mm (0,0001–0,0005 mm) pada varian PRECISE_nopara_off-5, PRECISE_para_off-10, PRECISE_para_off-5, mask5_para_off10 — konsisten dengan pergeseran ambang 1–2 level gray pada segelintir piksel tepi.
- **EDSR tiling (v2):** stitch tile vs full-image teruji bit-persis (max diff 0,0) pada model dummy; 3 file webcam v2 lawan output lama max diff 0; 16 file ex-gagal bentuk 4×-nya benar. Catatan jujur: flag `"tiled"` tidak tersimpan di status.json, jadi atribusi per-file tiled hanya inferensi.
- **Laporan pendukung:** `datasets_worker1_report.md`, `worker3_log.md`, `logs/validasi_skorer.md`, `logs/score_new_run.log`, `logs/score_new_run_ldl.log`, `ANALISIS_AKHIR.md` (45 KB, skrip hitung/eksperimen di `/tmp/w6/`).

## 6. Batasan dan yang belum terjawab

1. Penyebab 2K terburuk belum terdiagnosis (diduga skala/optik setelan 2K).
2. Output EDSR tiled (16 crop HP besar) tidak punya pembanding full-image — full-image OOM di T4, jadi kesetaraan tiling hanya terbukti pada model dummy + bentuk dan konsistensi skor, bukan piksel lawan full-image EDSR.
3. Nondeterminisme re-run GPU: satu crop HAT berbeda tipis (≤0,0005 mm pada 4 nilai d_mm). Efeknya di bawah 1/100 dari MAE — tidak mengubah kesimpulan apa pun.
4. Varian terbaik adalah kalibrasi bias per kamera (§4.4); tanpa kalibrasi geometri yang lebih baik, "terbaik" tidak dapat digeneralisasi ke kamera lain.
5. GT jangka sorong adalah penilai; rantai transkrip 11 nilai GT dari foto jangka sorong tidak dapat dibuktikan dari dalam data (catatan lama yang tetap berlaku).
6. Perbaikan app_MIC (§4.8) adalah rekomendasi, belum diimplementasikan dan belum diuji.
7. Kaggle dipakai hanya untuk misi ini (override Eril 26 Nov 08:09 WIB); Modal tetap spend limit.

## 7. Saran untuk naskah (masukan, bukan keputusan)

- **Bab 3 (Pengukuran):** tulis sweep varian MIC sebagai bagian Pengukuran (30 varian + app MIC + LS_KONTUR), dengan varian grid lama sebagai varian pembanding tetap dan varian terbaik per kamera sebagai analisis sensitivitas. Sebutkan tiling HAT/EDSR sebagai penanganan crop besar.
- **Bab 4:** laporkan tabel §3.2 (varian terbaik + varian lama + app_MIC + LS) dan §3.3 (per resolusi); nyatakan headline BICUBIC pooled apa adanya — lalu kualifikasi dengan kemenangan SR di 4K/2K dan penjelasan mask (§4.5). Jangan klaim SR selalu menang.
- **Bab 2 (§2.1.3, rumah MIC):** masukkan mekanisme mask/offset/parabola (§4.1–4.3) dan diagnosis close (§4.8) sebagai alasan pemilihan varian; MIC tetap metode pengukuran, metrik tetap Bias/MAE/SD/MaxAE.
- **App:** samakan rute segmentasi app dengan varian grid terbaik per kamera (bukan sekadar mematikan close).
- Keputusan 3-model (RCAN/HAT/Real-ESRGAN), verdict draf HAT v4/RCAN/GAN, dan sumber MAE/MaxAE tetap menunggu Eril — laporan ini tidak memutuskan itu.

## 8. Inventaris file (semua di `~/workspace/hr_test_20261125_rerun/`)

- `LAPORAN_AKHIR.md` — laporan ini.
- `ANALISIS_AKHIR.md` — analisis angka lengkap (9 bagian, 45 KB).
- `scores_rerun_new.csv` — 86.574 baris (86.444 OK + 130 ERROR; 0 MISSING).
- `scores_summary_new.csv` — 2.128 kombinasi (Bias/MAE/SD/MaxAE/hijau per model × kamera × resolusi × varian × metode).
- `scores_rerun_old.csv` (73.070 baris) + `scores_summary_old.csv` (1.786 kombinasi) — skor output lama, tidak diubah.
- `score_mic_rerun.py` — skorer tervalidasi (tidak diubah); `score_mic_rerun_new.py` — adapter (hanya konfigurasi I/O).
- `sr_out_new/<model>/output/` — 286 PNG + `status.json` per model (edr→edsr, rcan, swinir, hat, realesrgan, ldl, bicubic). Total ~929 MB termasuk LDL 210 MB.
- `sr_out_new/ldl/hr-rerun-ldl-x4.log` — log kernel LDL (298 baris, baris `attached weight verified`).
- `kernels_kaggle/<model>/` — 6 skrip kernel + metadata; `build_kernels_kaggle.py` — builder-nya.
- `ds_stage/` — staging dataset; `upload_log.txt`; `datasets_worker1_report.md`; `worker3_log.md`; `compare_px.py`.
- `logs/` — `validasi_skorer.md`, `BLOKIR_MODAL_SPEND_LIMIT.md`, `smoke_edsr.log`, `score_new_run.log`, `score_new_run_ldl.log`, `parts_rerun/` (skor lama), `parts_rerun_new/` (2.288 part skor baru).
- `STATE.md` — status misi (diperbarui).
- `modal_app.py` + `modal_scripts/` — persiapan Modal yang tidak jadi dipakai (spend limit); volume Modal `sr-rerun-20261125` tetap berisi salinan crop/bobot/skrip.
