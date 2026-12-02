# Laporan Akhir — Pengetesan Teknik 10 Paper untuk Pengukuran Lubang

**Tujuan Eril:** lubang yang awalnya TIDAK lolos toleransi menjadi lolos.
**Protokol:** sama seperti VapSR — 330 crop, skala 4x, MIC_PY tuned + BEST, per kamera, GT penggaris, toleransi ±0,05 (<5 mm) / ±0,1 (5–10 mm) / ±0,2 (>10 mm), metrik Bias/MAE/SD/MaxAE + pass count.
**Mode utama:** EDSR_x4 (BICUBIC_x4_TUNED sebagai kontrol tanpa SR — hasilnya praktis identik, selisih ≤1 lubang di semua teknik).
**Kerja:** CPU saja, tanpa GPU, tanpa load file .pth. Tidak ada file diubah di `skripsi-clean/` atau `exp_30nov/`.
**Tanggal:** 2 Des 2026. Koordinator + 4 subagen (Wu polynomial, Wu temporal, Du Canny+δadjust, Lin+verdict).

## 0. Baseline (tanpa koreksi, EDSR_x4, 330 baris)

| Kamera | MIC_PY MAE | MIC_PY pass | ZERNIKE_LS MAE | ZERNIKE_LS pass |
|---|---|---|---|---|
| IP17 | 0,101 | 35/44 | 0,060 | 40/44 |
| X3 | 0,097 | 18/22 | 0,155 | 11/22 |
| X7 | 0,084 | 35/44 | 0,079 | 37/44 |
| webcam_1080 | 0,206 | 9/44 | 0,193 | 14/44 |
| webcam_2K | 0,459 | 0/44 | 0,501 | 0/44 |
| webcam_4K | 0,209 | 11/44 | 0,251 | 4/44 |
| webcam_4K_44cm | 0,635 | 0/44 | 0,708 | 0/44 |
| webcam_720 | 0,196 | 14/44 | 0,155 | 24/44 |
| **Pooled** | **0,258** | **122/330** | **0,270** | **130/330** |

Catatan koreksi: baseline X3 MIC_PY EDSR_x4 yang benar adalah **18/22** (kolom `pass` sumber, dihitung dari bias tak-terbulatkan). Satu baris batas (foto 1795253041343, L01, bias tepat +0,2000) membuat hitung ulang dari bias yang dibulatkan memberi 19/22. Semua perbandingan di laporan ini memakai angka sumber. Detail di `baseline.csv` (sudah diperbaiki).

## 1. Hasil utama — semua teknik, held-out (kecuali Canny yang in-sample)

Tabel master ada di `paper10_comparison.csv`. Ringkasnya (pass pooled /330, MAE pooled):

| Teknik (EDSR_x4) | MAE | Pass | Keterangan |
|---|---|---|---|
| Baseline MIC_PY | 0,258 | 122/330 | — |
| Baseline ZERNIKE_LS | 0,270 | 130/330 | — |
| **Kalibrasi scale2 (bias = a + b·GT) pada ZERNIKE_LS** | **0,075** | **280/330** | held-out per foto, per kamera |
| Kalibrasi scale2 pada MIC_PY | 0,080 | 268/330 | held-out per foto, per kamera |
| **δadjust Du per kamera pada ZERNIKE_LS** | **0,094** | **254/330** | held-out per foto, per kamera |
| Mean-only (kurang rata-rata per kamera) | ~0,09 | 253/330 | held-out per foto, per kamera |
| Oracle rata-rata per lubang | ~0,07 | 281/330 | batas atas kalibrasi (in-sample per lubang) |
| Polinomial kubik Wu (9 suku) pada ZERNIKE_LS | — | 227/330 | held-out per foto, per kamera |
| Polinomial kubik Wu (9 suku) pada MIC_PY | — | 214/330 | held-out per foto, per kamera |
| Temporal Wu (rata-rata/Kalman 4 foto) | — | — | lihat §4 (satuan lubang/11, bukan baris/44) |
| CANNY_LS sigma terbaik | 0,638 | 60/330 | IN-SAMPLE (bukan held-out) |
| Canny→Zernike→LSQ sigma terbaik | 0,319 | 90/330 | IN-SAMPLE (bukan held-out) |

**Kesimpulan pertama yang paling penting: yang bekerja adalah KALIBRASI per kamera, bukan teknik spasial dan bukan penggabungan foto.** Tiga bentuk kalibrasi (mean-only, scale2, δadjust) semuanya memberi lompatan besar yang sama, dan scale2 pada ZERNIKE_LS (280/330) hampir menyentuh batas atas oracle per-lubang (281/330). Artinya hampir semua galat yang bisa dikoreksi sudah ditangkap oleh koreksi 2-parameter per kamera; bentuk persis koreksinya (aditif, offset+skala, atau multiplikatif) kurang penting daripada fakta bahwa koreksinya di-fit per kamera dari foto lain.

## 2. Du 2026 — δadjust (pemenang praktis, bersama scale2)

δadjust Du adalah faktor multiplikatif pada radius Zernike: r' = r × (1+δ), δ di-tune per kamera dengan leave-one-photo-out. Diterapkan pada diameter ZERNIKE_LS.

| Kamera | δ held-out | MAE 0 → δ | Pass 0 → δ |
|---|---|---|---|
| IP17 | −0,0026 | 0,060 → 0,061 | 40 → 40/44 |
| X3 | −0,0151 | 0,155 → 0,041 | 11 → 21/22 |
| X7 | −0,0056 | 0,079 → 0,067 | 37 → 39/44 |
| webcam_1080 | −0,0171 | 0,193 → 0,073 | 14 → 35/44 |
| webcam_2K | −0,0464 | 0,501 → 0,128 | 0 → 28/44 |
| webcam_4K | −0,0243 | 0,251 → 0,074 | 4 → 38/44 |
| webcam_4K_44cm | −0,0520 | 0,708 → 0,211 | 0 → 17/44 |
| webcam_720 | −0,0144 | 0,155 → 0,071 | 24 → 36/44 |
| **Pooled** | — | **0,270 → 0,094** | **130 → 254/330** |

Flips (fail→pass, held-out, EDSR_x4; daftar lengkap per foto di `du_delta/du_delta_report.md` §Lubang yang berbalik): X3 10↔0 (L03, L06, L01, L05, L10 di foto 1; L03, L06, L07, L05, L09 di foto 2); webcam_1080 22↔1; webcam_2K 28↔0 (L04, L01, L05, L07, L08, L11 di foto 1, dst.); webcam_4K 35↔1 (L03, L04, L01, L02, L06, L05, L09, L07, dst.); webcam_4K_44cm 17↔0 (L05, L07, L08; L01, L05, L08); webcam_720 15↔3; X7 5↔3; IP17 2↔2 (net 0). Total 134 fail→pass, 10 pass→fail.

Yang TIDAK bekerja: δ **global** (satu δ untuk semua kamera) held-out hanya MAE 0,186 pass 174/330, dengan 49 pass→fail yang terkonsentrasi di IP17/X7 (kamera yang biasnya kecil) — δ global merusak kamera yang sudah bagus. δ per kamera stabil antar fold. Di IP17 δ praktis tidak berguna (δ ≈ −0,003, pass tetap 40/44) karena ZERNIKE_LS di sana sudah bagus. Di 44cm, δ optimum sejati ≈ −0,06 berada di luar grid −0,05..+0,05, dan sisa bias +0,16 tetap ada — defocus tidak bisa diperbaiki kalibrasi. Pernyataan jujur: δadjust ini ANALOGI Du, bukan Du identik (Du men-tune δadjust pada radius Z31 di dalam lokalisasi subpixel; di sini δ diterapkan pada diameter ZERNIKE_LS yang sudah jadi). BICUBIC_x4_TUNED hampir identik.

## 3. Wu 2026 — polinomial kubik spasial: HASIL NOL sebagai spasial

Polinomial kubik bivariat Wu (Eq 12–13, 9 suku tanpa intersep) diuji sebagai ADAPTASI pada residual diameter (Wu asli mengoreksi posisi titik tepi sebelum fitting lingkaran; di sini residual diameter sesudah ukur). Posisi lubang dari koordinat kanonik registrasi PLATE_F6D7492A (pemetaan H→L terverifikasi). Held-out leave-one-photo-out.

**Verdict: tidak ada bukti galat bergantung posisi (x,y).** Yang ada adalah offset konstan + galat skala (bias membesar dengan diameter GT; korelasi bias–GT signifikan di 13/16, r 0,43–0,65; GT tidak berkorelasi dengan posisi). Polinomial memang memperbaiki baseline di semua kamera, tapi kalah dari kontrol yang jauh lebih sederhana:

| Varian (held-out, pooled /330) | MIC_PY pass | ZERNIKE_LS pass |
|---|---|---|
| Baseline | 122 | 130 |
| Poly9 Wu | 214 | 227 |
| Mean-only (kurang rata-rata per kamera) | 253 | 253 |
| **Scale2 (bias = a + b·GT, per kamera)** | **268** | **280** |
| Oracle rata-rata per lubang | 275 | 281 |

Poly9 kalah dari mean-only di 13/16 kombinasi kamera×metode, kalah dari scale2 di 14/16, kalah dari oracle di 16/16. Diagnostik kunci: R² in-sample poly9 NEGATIF di 11/16 (sampai −4,95) karena tanpa intersep ia tidak bisa menyatakan offset konstan; ridge memperburuk semua; varian global (satu poly9 + offset/kamera) mengalahkan poly9 per-kamera 16/16 tapi seri dengan scale2 — pooling menstabilkan struktur berdimensi rendah, bukan bukti spasial. Verdict per kamera: IP17 tolak (poly9 ≈ baseline); X3 tidak dapat dinilai (2 foto); X7 satu-satunya sinyal lemah; 1080/2K/4K/44cm/720 tolak sebagai spasial — perbaikan poly9 hampir seluruhnya efek offset.

**Rekomendasi dari temuan ini: bila koreksi dipakai, pakai offset + skala per kamera (bias = a + b·GT, 2 parameter), bukan polinomial spasial Wu.** Bagian iluminasi Wu tidak diuji (tidak ada data intensitas cahaya per foto).

Bonus verifikasi dari pekerjaan ini: identitas B0i=L0i TERBUKTI salah (mm/px tersirat 0,049–0,380, CV 51,4%). Pencocokan urut-diameter memberi pemetaan B06=L03, B08=L09, B04=L04, B01=L06, B11=L10, B10=L07, B05=L08, B03=L11, B07=L05, B02=L01, B09=L02 (mm/px 0,175–0,181, CV 1,2%) — tapi itu pencocokan urutan diameter saja, BUKAN konfirmasi independen lewat posisi, jadi dicatat sebagai temuan yang belum terverifikasi, bukan pemetaan yang sudah pasti.

## 4. Wu 2026 — temporal (rata-rata 4 foto + Kalman): hanya lubang yang sudah tipis

Rata-rata sederhana dan Kalman filter 1D (Q = 0,0001 mm² dari Wu; R diestimasi dari data, 0,0005–0,0115 mm²) atas 4 foto per lubang (X3: 2 foto). Mean bias gabungan IDENTIK dengan mean bias per foto (selisih maks 1e-15 untuk rata-rata) — penggabungan tidak memperbaiki bias sistematis, yang mengecil hanya SD antar foto.

| Kamera | MIC_PY lubang lolos /11 (baseline per foto) | ZERNIKE_LS lubang lolos /11 (baseline per foto) |
|---|---|---|
| IP17 | 8 (35/44) | **11 (40/44)** |
| X3 | 9 (18/22) | 5 (11/22) |
| X7 | 9 (35/44) | 10 (37/44) |
| webcam_1080 | 2 (9/44) | 3 (14/44) |
| webcam_2K | 0 (0/44) | 0 (0/44) |
| webcam_4K | 2 (11/44) | 1 (4/44) |
| webcam_4K_44cm | 0 (0/44) | 0 (0/44) |
| webcam_720 | 3 (14/44) | 6 (24/44) |

Kalman ≈ rata-rata sederhana (dari 352 kombinasi lubang, keduanya hanya tidak sepakat pada 1 lubang). Total flip gagal→lolos: 47 (rata-rata) / 48 (Kalman) dari 352; tidak ada yang berbalik lolos→gagal. Lubang yang berbalik (EDSR_x4, MIC_PY): IP17 L02, L04; X3 L01; X7 L01, L04; 1080 L02, L08; 4K L02, L08; 720 L07, L08; 2K/44cm tidak ada. ZERNIKE_LS: IP17 L01, L06, L10 (→ 11/11, satu-satunya hasil penuh); X3 L09; X7 L01, L06, L10; 1080 L02, L09; 4K L08 (tipis, +0,197 vs tol 0,20); 720 L04, L05, L07, L09; 2K/44cm tidak ada. L03 (toleransi ketat ±0,05) paling sering tetap gagal di kamera HP. Caveat: ini 4 pemotretan ulang plat yang sama, bukan frame video berurutan — "temporal" di sini longgar; dan deretnya sangat pendek (4 foto, bukan 200 frame seperti Wu).

## 5. Du 2026 — sweep threshold Canny: TIDAK menyelamatkan CANNY_LS

Sweep sigma [0,1–0,8] pada CANNY_LS (threshold lo=(1−σ)·median, hi=(1+σ)·median), replikasi persis pipeline tuned (cek replikasi: σ 0,33 cocok ≤0,0001 mm dengan CANNY_LS di CSV tuned pada 615/660 baris; 45 selisih dijelaskan penuh oleh `pick_stagnan`, 0 tak terjelaskan). Sigma global terbaik 0,8: MAE 0,707→0,638, pass 53→60/330 (EDSR_x4). Sigma terbaik per kamera tidak konsisten (X3 mau kecil 0,15; IP17/X7/1080/44cm mau besar 0,8; 2K/4K/720 tidak peduli sama sekali — MAE identik di semua sigma, pass 0). Penyebab: `canny_points` mengambil semua tepi dalam anulus 0,6r–1,45r (median 2.984 titik/crop) — kontaminasi titik, bukan threshold. **Angka ini in-sample** (sigma dipilih dari data yang sama) — bukan resep siap pakai.

Stretch goal — pipeline Du yang sesungguhnya (titik Canny → subpixel Zernike → LSQ): global MAE 0,707→0,319, pass 53→90/330 pada σ 0,8 (in-sample). Vs ZERNIKE_LS kontur-Otsu hasilnya campuran: menang di 4K (0,215 vs 0,251, pass 18 vs 4), X3 (0,085 vs 0,155), 1080, 2K; kalah di IP17 (0,231 vs 0,060), X7, 720, 44cm. Jadi Canny→Zernike membantu di webcam 4K tapi merusak di HP — bukan pengganti umum ZERNIKE_LS.

## 6. Lin 2026: sudah tercakup, tidak diimplementasi ulang

Lin §3.2.1: binarisasi → deteksi tepi sub-pixel (operator TIDAK dinamai — tanpa nama, persamaan, maupun parameter) → §3.2.2 fitting lingkaran aljabar Kasa (`FitCircleContourXld`, eksplisit disebut 'algebraic'), identik dengan `kasa()` di `battery.py`. Jadi Lin = kelas "sub-pixel edge + algebraic circle fit" = ZERNIKE_LS (dan LS_KONTUR pada kontur piksel), keduanya sudah terskor. Mengimplementasi operator sub-pixel pilihan sendiri lalu melabelinya "Lin" adalah fabrikasi. Kalibrasi Lin §4.1 (k = L/l, gauge block 25 mm) sama dengan konsep MMPP; Eq. (1) adalah metrik Bias yang sudah ada; Eq. (2)–(4) adalah ketidakpastian GUM, bukan metode ukur. Detail di `lin/LIN_VERDICT.md`.

## 7. Tujuh paper yang TIDAK dites (verdict)

Detail di `verdict/VERDICT_10_PAPER.md` (studi no. 10 = Duba-Sullivan, bukan satelit):
- **Tan 2026 PHT:** tidak bisa — tanpa kode/bobot publik ("data on request"); reimplementasi + retraining pada dataset custom mereka (tidak publik) + GPU.
- **Zhou 2026 LaESR-Diff:** tidak bisa/tidak cocok — difusi untuk DIC 3D, tanpa kode/bobot, butuh harness DIC baru.
- **Cao 2026 MSCA-EDSR:** KLT tidak relevan (tracking displacement video, bukan diameter statis); bagian SR-nya bisa secara prinsip (varian EDSR) tapi tidak bisa sekarang (tanpa bobot publik; butuh reimplementasi PMSC+CAB + retraining pada dataset LR-HR real-world mereka yang tidak publik + GPU). Nilai marjinal kecil vs EDSR-baseline yang sudah dites.
- **Saif 2026:** tidak ada yang bisa direplikasi — CNN-nya classifier, diameternya CMM + Canny/Hough yang sudah ada.
- **Pfann 2026:** tidak cocok — sistem hardware in-motion + stitching; satu-satunya potongan software (VCMM) sudah tercakup Kasa.
- **Duba-Sullivan 2026:** tidak cocok — SR 2,5D pada X-ray CT metal AM; pada foto 2D runtuh jadi ESRGAN yang sudah dites.
- **Park 2023 SRGAN 16x:** tidak dites sekarang — model Park sendiri tanpa bobot publik (bobot SRGAN Ledig yang beredar hanya port komunitas tanpa SHA terverifikasi); butuh GPU; JANGAN push ke Kaggle sekarang (kuota habis, watchdog yang mengurus).

## 8. Sintesis — mana yang benar-benar memindahkan lubang gagal menjadi lolos

1. **Kalibrasi per kamera adalah satu-satunya yang memindahkan lubang gagal menjadi lolos dalam jumlah besar.** Scale2 pada ZERNIKE_LS: 130→280/330 held-out; δadjust Du: 130→254/330 held-out; mean-only: →253/330. Di webcam 4K: 4→36–40/44; 2K: 0→28–34/44; 1080: 14→33–36/44; 720: 24→34–37/44. Di HP efeknya kecil (IP17 sudah 40/44; X3 11→21/22; X7 37→39–42/44). Di 44cm kalibrasi membantu (0→17–33/44) tapi sisa bias +0,11–0,16 tetap ada — defocus tidak bisa diperbaiki kalibrasi.
2. **Bentuk koreksinya kurang penting daripada per-kamera-nya.** δ global merusak kamera yang sudah bagus (49 pass→fail). Semua varian kalibrasi per kamera konvergen ke hasil yang sama; scale2 (2 parameter) sedikit mengungguli δ (1 parameter) dan hampir menyentuh oracle per-lubang.
3. **Yang TIDAK berpengaruh:** polinomial spasial Wu (hasil NOL sebagai spasial — semua gain-nya adalah efek offset/skala); penggabungan 4 foto (hanya lubang yang bias rata-ratanya sudah tipis di dalam toleransi yang berbalik; webcam tetap 0–3/11); sweep threshold Canny (CANNY_LS tetap buruk, 60/330 bahkan di sigma terbaik in-sample); δ global; dan semua teknik di IP17 (sudah 40/44 dengan ZERNIKE_LS; yang membawanya ke 11/11 adalah temporal pada ZERNIKE_LS, bukan kalibrasi).
4. **Syarat jujur untuk memakai kalibrasi:** δ/scale2/mean-only harus di-fit dari foto lain kamera yang sama — dalam praktik butuh plat acuan per kamera. Ini kalibrasi, bukan perbaikan gratis. Tanpa plat acuan, angka held-out ini tidak bisa direproduksi di lapangan.
5. **Lubang tersulit:** L03 (toleransi ±0,05) paling sering tetap gagal, termasuk di HP. Tidak ada teknik yang menyelesaikan L03 secara umum.

## 9. File (di `~/workspace/paper10_techniques/`)

- `LAPORAN_AKHIR.md` — laporan ini. `paper10_comparison.csv` — tabel master per kamera (held-out).
- `baseline.csv` — baseline MIC_PY/ZERNIKE_LS per kamera/mode (kolom `pass` sumber).
- `wu_poly/` — `wu_poly_results.csv`, `wu_poly_report.md` (+ detail held-out 660 baris, korelasi, flips, varian global, skrip).
- `wu_temporal/` — `wu_temporal_results.csv`, `wu_temporal_report.md` (+ per-hole CSV, skrip reproduksi).
- `du_canny/` — `canny_sweep_results.csv` (5.940 baris), `canny_zernike_results.csv` (5.940 baris), `du_canny_report.md`, skrip.
- `du_delta/` — `delta_results.csv`, `du_delta_report.md`, skrip.
- `lin/` — `LIN_VERDICT.md` (+ ekstrak teks K_lin).
- `verdict/` — `VERDICT_10_PAPER.md` (+ ekstrak teks Saif, Duba-Sullivan).
