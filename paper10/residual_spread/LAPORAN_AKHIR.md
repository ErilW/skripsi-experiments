# Sisa sebaran: apakah ada perbaikan perangkat lunak yang menembus scale2?

**Pertanyaan:** kalibrasi scale2 per kamera sudah menang besar (ZERNIKE_LS held-out 280/330, MAE 0,075), tapi 50 lubang masih gagal karena SEBARAN (SD), bukan bias. Apakah ada perbaikan perangkat lunak yang menyerang sebaran dan menembus 280/330?

**Jawaban singkat:** tiga dari empat tidak. Hibrida Canny→Zernike, fitting tepi erf, dan koreksi flat-field semuanya TIDAK menembus 280/330. Yang menembus hanya satu: **rata-rata semua foto per lubang + scale2 → 86/88 lubang lolos (ZERNIKE_LS)**, melawan baseline per lubang 75,25/88. Ekspektasi jujur untuk pemotretan ulang adalah sekitar 81–82/88, tetap menembus.

Semua angka di bawah ini HELD-OUT (leave-one-photo-out: parameter difit dari foto lain, diuji di foto yang ditahan), kendaraan EDSR_x4, GT penggaris, toleransi ±0,05/±0,1/±0,2. Satuan: **/330 = per baris foto** (44 per kamera, X3 22); **/88 = per lubang** (11 per kamera) — keduanya dipakai di tempatnya masing-masing dan tidak dicampur.

## Tabel ringkas (held-out, EDSR_x4)

| Perbaikan | Metode + scale2 | Pass /330 | MAE | SD | Menembus 280? |
|---|---|---|---|---|---|
| Baseline | ZERNIKE_LS + scale2 | 280 | 0,075 | 0,099 | — |
| 1. Hibrida Canny→Zernike→LSQ | hibrida + scale2 | 247 | 0,097 | 0,132 | TIDAK (−33) |
| 2. Fitting tepi erf | ERF + scale2 (varian primer) | 275 | 0,072 | 0,096 | TIDAK (−5) |
| 2b. Fitting tepi erf | ERF_MEAN + scale2 (varian terbaik) | 278 | 0,072 | 0,096 | TIDAK (−2) |
| 3. Flat-field iluminasi | ZERNIKE_LS + scale2 (terkoreksi) | 279 | 0,075 | 0,099 | TIDAK (−1) |
| 4. Rata-rata foto | lihat tabel per lubang di bawah | — | — | — | YA |

Tanpa scale2, tidak ada satu pun yang mendekati: hibrida mentah 94/330, ERF mentah 81/330, flat-field mentah 130/330 (= baseline mentah).

## 1. Hibrida Canny→Zernike→LSQ held-out: TIDAK (247/330)

Kemenangan in-sample di paper10 ternyata tidak bertahan saat diuji held-out. Per kamera (hibrida+scale2 vs baseline+scale2): IP17 36 vs 41, X3 20 vs 21, X7 38 vs 42, 1080 33 vs 36, 2K 34 vs 34 (seri), 4K 29 vs 36, 44cm 27 vs 33, 720 30 vs 37. Tujuh kamera kalah pass DAN kalah SD; hanya 2K yang seri. Fail→pass 11, pass→fail 44 (net −33). Lubang kecil L03/L04 paling sering jatuh — konsisten dengan SD besar, bukan bias.

Kenapa gagal: bukan soal pemilihan sigma (sigma* stabil antar fold; pass mentah LOPO identik dengan in-sample 94/330). Bahkan **batas atas in-sample pun kalah**: sigma terbaik + scale2 full-data (bocor) hanya 251/330. Diameter hibrida sendiri membawa sebaran lebih besar yang koreksi bias linier tidak bisa hilangkan; ZERNIKE_LS kontur-Otsu memang lebih presisi di hampir semua kamera. Caveat: X3 hanya 2 foto, jadi tiap fold training = 1 foto.

File: `hybrid_canny_zernike/` (REPORT.md, analyze_lopo.py, hybrid_lopo_detail.csv 330 baris, hybrid_lopo_summary.csv, hybrid_lopo_folds.csv 30 fold, hybrid_lopo_flips.csv).

## 2. Fitting profil tepi erf/Gaussian: TIDAK (275/330; varian terbaik 278)

Tipis, tapi tidak tembus. Per kamera (ERF+scale2 vs baseline+scale2): membantu di 1080 (37 vs 36) dan 2K (35 vs 34); seri di IP17 (41), X3 (21), X7 (42), 4K (36); merugikan di 44cm (31 vs 33) dan 720 (32 vs 37, −5). SD memang sedikit lebih kecil di 5/8 kamera (1080: 0,087 vs 0,099; 2K: 0,111 vs 0,119) dan MAE pooled sedikit lebih baik (0,072 vs 0,075) — tapi selisihnya terlalu kecil untuk menambah jumlah lulus, dan tertutup kerugian di 720/44cm. Fail→pass 4, pass→fail 9, semuanya di dekat batas (selisih bias 0,01–0,03 mm).

Temuan penting: **tepi erf = tepi Zernike + offset konstan ~+0,05 mm di semua 11 lubang**, jadi scale2 menyerapnya habis; tanpa scale2 ERF mentah jauh lebih buruk (81/330 vs 130/330). Definisi "tepi"-nya memang berbeda (titik 50% intensitas vs kontur Otsu subpixel). Stabilitas fit: run pertama 326/330 ok, 4 gagal — semuanya 720 L03 (jendela ±70 px melewati pusat karena r kecil); diperbaiki dengan jendela adaptif → **330/330 berhasil, 0 gagal**. Kerugian terkonsentrasi di L03 kecil di 720/44cm (toleransi ±0,05 paling ketat; scale2 linier tidak menangkap perilaku non-linier ERF di ujung kecil). Rekomendasi workstream: jangan ganti ZERNIKE_LS dengan ERF sebagai metode utama.

File: `erf_edge_fit/` (LAPORAN.md, erf_fit.py, erf_refit_small.py, score_erf.py, erf_fit_results_v2.csv 330/330 ok, erf_vs_zernike_percrop_v2.csv, score_output_v2.txt).

## 3. Normalisasi iluminasi flat-field: TIDAK (279/330)

Backlight memang tidak seragam — tapi hanya IP17/X7 yang terukur (kubah: terang tengah, redup tepi; rentang medan 27–39% di atas plat; R² 0,78–0,89). Pada 6/8 kamera backlight jenuh (255), sehingga medan tak terukur dan koreksi ≈ identitas (X3 dan 2K menghasilkan diameter persis sama, |Δd| = 0,0000). Efek koreksi: ZERNIKE_LS + scale2 **280 → 279/330** (IP17 41→40; 7 kamera lain identik); MIC_PY + scale2 268→270 (+2, flip borderline). **SD per lubang tidak turun**: perubahan ≤0,0005 mm di semua kamera; SD pooled 0,0991→0,0994. Diameter bergerak rata-rata hanya 0,0016 mm.

Mekanisme: medan bervariasi ~30% lintas plat tapi hanya ~2–3% di seberang satu lubang, dan tepi lubang adalah step tajam — kemiringan 2–3% hanya menggeser diameter ~0,002 mm, jauh di bawah toleransi (0,05–0,20 mm) dan SD residu (0,06–0,15 mm). Jadi flat-field bukan penyebab sebaran residu; **tidak perlu frame kosong/kalibrasi flat-field di app**. Batasan jujur: tidak ada frame kosong; medan diestimasi dari foto yang sama (lubang = jendela ke backlight). Kontrol reproduksi eksak: NOCORR vs baseline measurements_sr_tuned.csv — max|Δd| = 0,0000, 0 pass mismatch. Satu bug analisis v1 ditemukan dan diperbaiki selama kerja (hasil 282/330 yang salah → 280/330 persis setelah perbaikan).

File: `flatfield/` (LAPORAN.md, estimate_illumination.py, measure_flatfield.py, analyze_flatfield.py, illumination_per_photo.csv 30 foto, illumination_per_hole.csv 330, illumination_fields.json, flatfield_measurements.csv 2640 baris, flatfield_summary.csv, flatfield_perhole_sd.csv, flatfield_paired_delta.csv, flatfield_control_check.txt).

## 4. Rata-rata N foto + scale2: YA — menembus (86/88 lubang)

Satu-satunya yang menembus, dan caranya berbeda: bukan metode baru, tapi memakai semua foto yang sudah ada. Satuan di sini **per lubang** (/88), bukan per baris foto (/330): satu lubang dihitung lolos bila diameter RATA-RATA semua fotonya lolos.

| Kombinasi | Pass /88 lubang | vs baseline per lubang |
|---|---|---|
| Baseline per lubang N=1, ZERNIKE_LS + scale2 (held-out) | 75,25 | — |
| scale2 held-out + rata-rata N=4, ZERNIKE_LS | **86 (97,7%)** | +10,75 |
| scale2 held-out + rata-rata N=4, MIC_PY | **85 (96,6%)** | +12,75 |
| Rata-rata N=4 TANPA scale2 | 33 (MIC), 36 (ZER) | tidak menembus |
| Model foto-BARU N=4 (ekspektasi, bukan realisasi) | 81,5 (ZER), 80,8 (MIC) | tetap menembus |

Per kamera, pass /11 ZERNIKE_LS + scale2, N=1→N=maks: IP17 10,25→11; X3 10,5→11 (N maks 2); X7 10,5→11; 1080 9,0→11; 2K 8,5→11; 4K 9,0→9,0 (satu-satunya yang tidak monoton); 44cm 8,25→11; 720 9,25→11. SD turun di semua kamera (1080 0,099→0,060; 2K 0,119→0,065; 44cm 0,141→0,060; 4K 0,094→0,067; 720 0,101→0,083; IP17 0,080→0,057; X7 0,069→0,065; X3 0,051→0,040 di N=2). MAE ZERNIKE_LS turun 0,076→0,048 (1080), 0,105→0,048 (44cm). **Tanpa scale2, MAE praktis tidak bergerak dengan N** — MAE didominasi bias sistematis per lubang.

**127/176 lubang berbalik fail→pass** dengan scale2 + rata-rata penuh; **0 berbalik lolos→gagal**. Tanpa scale2 hanya 25 berbalik. Hampir semua lubang webcam berbalik.

Yang penting soal angka 86: itu REALISASI dari 4 foto yang ada (mean dari 4 foto itu). Model foto-baru — peluang lolos bila 4 foto BARU diambil — memberi 81,5/88. **Ekspektasi jujur untuk pemotretan ulang ≈81–82, bukan 86** — keduanya menembus. Model foto-baru sudah melewati ambang sejak N=2 (78,5/88 ZERNIKE_LS).

Ekstrapolasi (jujur, bukan hasil ukur): SD total < 0,025 mm (½ toleransi terkecil) **tidak tercapai pada N berapapun di 6/8 kamera** — plafonnya adalah sebaran sistematis antar lubang (0,040–0,083 mm). SD < 0,05 mm butuh N\*=8–9 di 1080/2K/44cm/IP17, never di 4K/720/X7. Per lubang (kriteria 1σ): N\*=1 untuk 110/176 lubang, N\*≤4 untuk 147/176 (84%), N\*≤16 untuk 165/176 (94%), never 5.

Tetap gagal di N maks + scale2 (5 lubang): 4K MIC L10 (+0,113 vs 0,10); IP17 MIC L09 (−0,110); X7 MIC L09 (−0,122); 4K ZER L03 (−0,063 vs 0,05); 4K ZER L10 (+0,101 vs 0,10 — gagal 0,0005 mm).

Desain held-out: correct-then-average per foto (fit LOPO dari foto lain); average-then-correct ditolak karena di N=4 tak ada foto training tersisa. In-sample vs held-out di N=4 identik (86/86, 85/85) — tanpa celah optimisme. Validasi: N=1 scale2_held = 268/330 (MIC) dan 280/330 (ZER) eksak; N=maks mentah = wu_temporal (16/16); bootstrap model (20.000 ulangan) cocok dengan analitik ±0,03 lubang.

File: `temporal_avg/` (REPORT.md, temporal_avg_analysis.py, temporal_avg_summary.csv 180 baris, temporal_avg_per_hole.csv 1980, temporal_avg_flips.csv 528, temporal_avg_extrapolation.csv 48, temporal_avg_model.csv 768, scale2_fits_used.json, verify_model_bootstrap.py, run.log).

## Kesimpulan

- Hibrida, erf, dan flat-field tidak menyerang sebaran dengan cara yang menambah jumlah lulus. Hibrida malah menambah sebaran; erf hanya menggeser definisi tepi dengan offset konstan; flat-field mengoreksi sesuatu yang pengaruhnya 0,002 mm.
- Yang menyerang sebaran dengan benar adalah **rata-rata beberapa foto**: SD mengecil ~1/√N, dan karena scale2 sudah menghilangkan bias, pengecilan SD langsung menjadi lubang lolos. Ini bukan metode pengukuran baru — ini prosedur pengambilan data: foto tiap plat 4× (atau lebih), rata-rata per lubang, lalu koreksi scale2.
- Sisa 5 lubang yang tetap gagal di N maks + scale2 adalah lubang yang bias rata-ratanya sendiri sudah di luar toleransi (bukan soal sebaran) — rata-rata tidak bisa memperbaikinya; yang bisa memperbaikinya hanya koreksi bias yang lebih baik untuk lubang itu (mis. scale2 per lubang, alias oracle — bukan prosedur lapangan).

## Validasi silang

Baseline 280/330 (ZERNIKE_LS + scale2, LOPO) direproduksi persis secara independen oleh keempat workstream dari sumber yang berbeda (WS1 dari canny_zernike_results.csv + baseline, WS2 dari measurements_sr_tuned.csv, WS3 dari kontrol NOCORR, WS4 dari N=1 scale2_held). Kontrol reproduksi eksak di WS1/WS3: max|Δd| = 0,0000 mm.

## Lokasi file

- Lokal: `~/workspace/residual_spread/` — LAPORAN_AKHIR.md, residual_spread_comparison.csv, dan 4 subfolder workstream (hybrid_canny_zernike, erf_edge_fit, flatfield, temporal_avg).
- GitHub: ErilW/skripsi-experiments (private), folder `paper10/residual_spread/`.
- Drive: folder test-teknik-10-paper (ID 1viAIEgEDnC11jLe_aS0dAXab4QpX6eIg) — laporan akhir + CSV perbandingan + ringkasan tiap workstream.
