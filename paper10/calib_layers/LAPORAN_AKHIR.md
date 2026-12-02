# LAPIS KALIBRASI 1 + 3 + PORT LAPIS 4 — LAPORAN AKHIR

Koordinator lanjutan test kalibrasi Eril, 2 Des 2026. Kerja di `~/workspace/calib_layers/`.
Protokol skor SAMA seperti VapSR/paper10: 330 crop, MIC_PY tuned + ZERNIKE_LS,
per kamera, GT penggaris, toleransi ±0,05 (<5 mm) / ±0,1 (5–10 mm) / ±0,2 (>10 mm),
Bias/MAE/SD/MaxAE + pass count.

## Catatan kendaraan (penting, baca dulu)

- Load file `.pth` DIBLOKIR di VM, jadi mode SR (EDSR/HAT/Real-ESRGAN) tidak bisa
  jalan di sini. Kendaraan lapis 1 & 3 = **BICUBIC_x4_TUNED** (bicubic 4x +
  `measure_all_18` tuned, kernel di-scale 4x — kode ukur yang sama dengan FASE 4).
- Pembanding yang dipakai = baseline **BICUBIC_x4_TUNED** dari
  `paper10_techniques/baseline.csv` (bukan EDSR): MIC_PY 120/330 (MAE 0,260),
  ZERNIKE_LS 125/330 (MAE 0,273). BICUBIC ≈ EDSR (selisih ≤5/330, sudah
  dibuktikan paper10), jadi perbandingan ini jujur.
- **KONTROL reproduksi: driver ukur ulang 330 crop asli menghasilkan angka
  IDENTIK dengan baseline** — 660/660 baris, max|Δd| = 0,0000 mm,
  pass_mismatch = 0 (`control_bicubic_x4.csv`). Jadi selisih yang dilaporkan
  di bawah ini benar-benar efek transformasi, bukan artefak driver.
- Box crop di foto penuh: HP (IP17/X3/X7) dari manifest terverifikasi
  (9/9 spot-check template matching cocok persis, min 0,000000); webcam dari
  template matching (220 crop; semua box 4K/1110 cocok persis dengan manifest
  independen; selisih piksel crop potong-ulang vs tersimpan max 1 gray level).
  `boxes.csv`.

## LAPIS 1 — DISTORSI LENSA: TIDAK MEMBANTU

### K / dist ditemukan (bukan blocker untuk 4K)

- `user/drive_4k/intrinsic_4k.json` — `intrinsic_4k_9view_v2`: K fx=fy=3850,
  cx=1920, cy=1080; dist `[0,0822, -0,1920, -0,000152, 0,00172, 0,4259]`,
  rms 1,03 px (9 view). Focal FIXED 3850 (optimasi bebas degenerat).
- `user/drive_4k/latest/intrinsic_live.json` — `intrinsic_live_fixedK`:
  K sama; dist `[0,0851, -0,0723, 0,000129, -0,000338, 0]`, rms 0,88 px
  (11 view). Kedua varian dites (A = 9view_v2, B = live_fixedK).
- Sanity check pasangan crop `crop_large_raw.png` vs `crop_large_undist.png`:
  undistort mengubah diameter px ~0,8% (124,44 → 123,44 px) — efeknya nyata
  di px, tapi hampir seluruhnya terserap koreksi skala lokal (lihat bawah).

### Hasil (webcam_4K + webcam_4K_44cm saja, 88 crop per metode)

| mode | metode | Bias | MAE | SD | MaxAE | pass |
|---|---|---|---|---|---|---|
| baseline BICUBIC (subset 4K+44cm) | MIC_PY | +0,424 | 0,424 | — | — | 11/88 |
| baseline BICUBIC (subset 4K+44cm) | ZERNIKE_LS | +0,482 | 0,482 | — | — | 4/88 |
| UNDIST_A | MIC_PY | +0,424 | 0,424 | 0,254 | 1,106 | 11/88 |
| UNDIST_A | ZERNIKE_LS | +0,481 | 0,481 | 0,266 | 1,130 | 4/88 |
| UNDIST_B | MIC_PY | +0,425 | 0,425 | 0,255 | 1,115 | 11/88 |
| UNDIST_B | ZERNIKE_LS | +0,482 | 0,482 | 0,266 | 1,139 | 5/88 |

Per kamera: 4K MIC 11/44 (tetap), ZERNIKE 4/44 (A) / 5/44 (B); 44cm 0/44
kedua metode, kedua varian. Flip: A 0 fail→pass / 0 pass→fail; B 1 fail→pass /
0 pass→fail — satu-satunya flip (4K foto 1110 L11 ZERNIKE, bias +0,1996 lawan
toleransi 0,20) adalah lemparan koin di batas toleransi, bukan perbaikan nyata.

Per lubang: perubahan |bias| rata-rata hanya 0,003–0,015 mm; lubang paling
pinggir (L10/L11, r_norm 0,40–0,44) berubah ~0,01 mm dengan tanda acak —
**tidak ada perbaikan sistematis di pinggir frame**.

### Mengapa tidak membantu

- Plat hanya menempati ~44% radius frame (tengah). Skala lokal undistort di
  posisi lubang = 0,993–1,000 (perubahan ≤0,7%) — distorsi di daerah plat
  praktis nol, dan yang ada terserap mm/px per lubang. Yang tersisa hanya
  perubahan bentuk orde kedua (~0,002 mm MAE).
- **Kamera lain = TIDAK BISA DITES (blocker).** Tidak ada K/dist untuk
  IP17/X3/X7/webcam_1080/2K/720. File kalibrasi yang ada untuk kamera itu
  (`calibrations_charuco_v1*.json`, `calibrations_hp.json`) hanya berisi
  homografi planar H_mm_to_px dari SATU foto papan — tidak bisa menurunkan
  distorsi (butuh multi-view). Tidak ada set foto CharUco multi-view untuk
  kamera selain 4K. Koefisien TIDAK dikarang.

### Temuan samping (penting)

`camera_intrinsic_calibration.json` di repo app (branch redesign-3-tahap)
MASIH berisi K lama yang degenerat (fx=15303, dist k1=1,35, k2=-77,9) —
BUKAN intrinsik fixed-K di atas. Bila Eril memakai opsi undistort di app
(profil domain "undistorted"), K/D yang dipakai adalah yang degenerat itu.
Perbaikan K/D di repo app TIDAK masuk lingkup tugas ini (tugas hanya
mengetes + mem-port lapis 4); dicatat di sini agar tidak luput.

## LAPIS 3 — PERSPEKTIF (RECTIFY): TIDAK MEMBANTU (hasil wash)

### Homografi: diturunkan per foto (tidak ada H per foto plat yang tersimpan)

- H per foto = `findHomography` dari 11 pusat lubang terdeteksi (box centers)
  → pusat kanonik registrasi `PLATE_F6D7492A` (963×951, via `gt_l_id`).
- H kalibrasi papan catur yang ada (`calibration_4k.json` dsb.) memetakan
  px→mm PAPAN, bukan px foto plat → kanonik plat, jadi tidak bisa dipakai.
- Kualitas H: residu reproyeksi mean 0,30–0,97 px, max ≤1,94 px per foto
  (`lapis3_homography.csv`) — H-nya bagus.
- Warp dijaga setara resolusi asli (kanvas 963·S × 951·S, S = median skala
  lokal H); mm/px per lubang dari skala lokal H_warp. Crop ulang di domain
  rectified, bicubic 4x, ukur ulang. Semua 330 crop terukur (tidak ada yang
  terpotong/gagal).

### Hasil (330 crop, BICUBIC_x4_RECTIFY vs baseline BICUBIC)

| kamera | metode | baseline pass | rectify pass | baseline MAE | rectify MAE |
|---|---|---|---|---|---|
| IP17 | MIC_PY | 35/44 | 31/44 | 0,101 | 0,127 |
| IP17 | ZERNIKE_LS | 40/44 | 33/44 | 0,060 | 0,116 |
| X3 | MIC_PY | 18/22 | 17/22 | 0,097 | 0,104 |
| X3 | ZERNIKE_LS | 11/22 | 9/22 | 0,156 | 0,158 |
| X7 | MIC_PY | 35/44 | 26/44 | 0,085 | 0,123 |
| X7 | ZERNIKE_LS | 37/44 | 33/44 | 0,079 | 0,108 |
| webcam_1080 | MIC_PY | 9/44 | 18/44 | 0,205 | 0,169 |
| webcam_1080 | ZERNIKE_LS | 14/44 | 19/44 | 0,196 | 0,210 |
| webcam_2K | MIC_PY | 0/44 | 1/44 | 0,461 | 0,413 |
| webcam_2K | ZERNIKE_LS | 0/44 | 1/44 | 0,502 | 0,510 |
| webcam_4K | MIC_PY | 11/44 | 20/44 | 0,211 | 0,168 |
| webcam_4K | ZERNIKE_LS | 4/44 | 8/44 | 0,253 | 0,255 |
| webcam_4K_44cm | MIC_PY | 0/44 | 0/44 | 0,636 | 0,619 |
| webcam_4K_44cm | ZERNIKE_LS | 0/44 | 0/44 | 0,711 | 0,740 |
| webcam_720 | MIC_PY | 12/44 | 16/44 | 0,206 | 0,169 |
| webcam_720 | ZERNIKE_LS | 19/44 | 16/44 | 0,165 | 0,183 |
| **POOLED** | **MIC_PY** | **120/330** | **129/330** | **0,260** | **0,245** |
| **POOLED** | **ZERNIKE_LS** | **125/330** | **119/330** | **0,273** | **0,293** |

Flip total: **68 fail→pass vs 65 pass→fail** — acak, net +3/660 baris.
SD naik hampir di semua kamera (mis. IP17 MIC 0,145→0,193).

### Mengapa wash

- Perspektif di SEMUA foto memang kecil: variasi skala lokal di sepanjang
  plat hanya 1–4% (rasio sudut 1,004–1,046; satu foto 720p sampai 1,13).
  Plat sudah hampir front-parallel di semua kamera — tidak banyak yang bisa
  diperbaiki rectify.
- Yang rectify perbaiki (bias MIC webcam −0,05 mm; 1080/4K/720 MIC pass naik)
  kalah dengan yang dirusak (resampling bilinear + noise estimasi H menambah
  varians; HP yang sudah bagus malah turun: IP17 ZERNIKE 40→33, MAE 0,060→0,116).
- Catatan: ini SEKALIGUS memvalidasi keputusan desain app — Tahap 2 S2
  memakai rectified HANYA untuk orientasi/ID, pengukuran tetap di citra asli.
  Test ini membuktikan pengukuran di citra rectified tidak lebih baik.

## LAPIS 4 — PORT KOREKSI BIAS SCALE2 KE APP: SELESAI (kode), BELUM TERVERIFIKASI END-TO-END

### Nilai (a, b) — dihitung ulang dari kode fit yang sama

Fit OLS `bias = a + b·GT` per kamera, kode fit SAMA dengan
`paper10_techniques/wu_poly/analyze.py` (`lapis4_fit.py`). Nilai di
`lapis4_scale2_fits.csv` / `.json` — full-data fit (semua foto) + validasi
leave-one-photo-out. Contoh (mode RAW_x1 = jalur default app):

| kamera | MIC_PY (a, b) | held-out | ZERNIKE_LS (a, b) | held-out |
|---|---|---|---|---|
| IP17 | −0,0659, −0,0037 | 0,116 / 34 | −0,0036, +0,0032 | 0,059 / 40 |
| X3 | +0,1038, −0,0066 | 0,085 / 19 | +0,0852, +0,0090 | 0,042 / 21 |
| X7 | −0,1851, +0,0152 | 0,070 / 41 | −0,1007, +0,0137 | 0,057 / 42 |
| webcam_1080 | +0,0687, +0,0098 | 0,077 / 37 | +0,0384, +0,0134 | 0,073 / 37 |
| webcam_2K | +0,2681, +0,0179 | 0,101 / 31 | +0,3137, +0,0194 | 0,103 / 33 |
| webcam_4K | +0,0627, +0,0133 | 0,073 / 37 | +0,1057, +0,0138 | 0,079 / 35 |
| webcam_4K_44cm | +0,4420, +0,0186 | 0,111 / 33 | +0,5417, +0,0218 | 0,104 / 31 |
| webcam_720 | +0,1649, −0,0027 | 0,083 / 34 | +0,0131, +0,0076 | 0,076 / 37 |

Validasi fit mereproduksi angka paper10: EDSR_x4 ZERNIKE_LS held-out
280/330 (MAE 0,075), MIC_PY 268/330; RAW_x1 ZERNIKE_LS 276/330, MIC_PY
266/330. δ Du per kamera (`du_delta/delta_results.csv`) tetap sebagai
pembanding (254/330) — scale2 lebih baik, jadi yang di-port adalah scale2.
Tabel lengkap 3 mode (RAW_x1, BICUBIC_x4_TUNED, EDSR_x4) × 2 metode ×
8 kamera ada di `app_redesign/core/bias_correction_scale2.json`.

### Yang di-port (commit terpisah, repo ErilW/measurement, branch redesign-3-tahap)

Commit **`104ec42b0c16becb2a61b88565da9043bfd65739`** (parent 6a290efb,
terverifikasi via Contents API — 6 file ada, isi cocok):

- `core/bias_correction.py` (baru): `apply_scale2_correction(d, nominal, a, b)`,
  `load_scale2_table()`, `lookup_scale2()`, `suggest_for_profile()` +
  pemetaan resolusi→kamera (44cm dibedakan via height_label "44").
- `core/bias_correction_scale2.json` (baru): tabel (a, b) + provenance.
- `core/calibration_manager.py`: field `bias_corr_enabled=False` (default
  MATI), `bias_corr_a/b/method/mode/source` di `CalibrationProfile`.
  Profil lama tanpa field ini tetap bisa dimuat (default dipakai).
- `ui3/tahap2_pengukuran.py`: koreksi diterapkan SETELAH diameter terpilih,
  sebelum simpan/tampil; `diameter_mm_raw` tetap disimpan untuk audit;
  checkbox S4 "Koreksi bias scale2 (profil)" (hanya bisa dicentang bila
  profil berisi (a, b); toggle tersimpan ke file profil).
- `test_bias_correction.py` (baru, root): 14 cek — rumus, nominal tidak
  valid → None, lookup + suggest (termasuk 44cm), fail-closed — **semua OK**.
- `seed_bias_correction.py` (baru, root): isi (a, b) satu file profil dari
  tabel (`python3 seed_bias_correction.py <profil.json> RAW_x1 MIC`);
  `bias_corr_enabled` tetap False.

### Aturan pakai + caveat (mengikat)

- Koreksi fail-closed: hanya diterapkan bila profil mengaktifkannya DAN
  metode (MIC/FIT) + mode (RAW_x1/dll.) cocok dengan yang di-fit; bila
  tidak cocok atau nominal kosong/tidak valid → tidak dikoreksi + dicatat
  di `bias_corr`.
- Prediktor di fit adalah GT penggaris (aktual). Di app dipakai **nominal
  registrasi sebagai proksi GT** — hanya valid bila nominal registrasi =
  ukuran aktual terukur (penggaris), seperti `PLATE_F6D7492A_GT_fixed.json`.
  Bila nominal = nominal gambar teknik, JANGAN aktifkan.
- **BELUM terverifikasi end-to-end** — PC Eril yang memutuskan (load .pth
  diblokir di VM; test di sini hanya unit test fungsi koreksi + rumus).
  Cara aktivasi di PC Eril: buat/pilih profil di Tahap 1 → jalankan
  `seed_bias_correction.py` untuk mode+metode yang dipakai → centang
  checkbox di Tahap 2 S4 → ukur ulang → bandingkan `diameter_mm` vs
  `diameter_mm_raw`.

## RINGKASAN PER LAPIS

| lapis | verdict | angka kunci |
|---|---|---|
| 1 distorsi | TIDAK MEMBANTU | 4K+44cm: A 11/88 + 4/88 (identik baseline); B 11/88 + 5/88 (1 flip batas toleransi). Kamera lain tidak bisa dites (tidak ada K/dist). |
| 3 perspektif | TIDAK MEMBANTU (wash) | Pooled MIC 120→129/330, ZERNIKE 125→119/330; flip 68 vs 65. Webcam MIC membaik, HP memburuk, SD naik. |
| 4 port scale2 | SELESAI (kode) | (a,b) 8 kamera × 3 mode × 2 metode, held-out EDSR ZERNIKE 280/330; commit 104ec42b; default MATI; belum terverifikasi end-to-end. |

## File hasil

- `boxes.csv` — box 330 crop di foto penuh (+ sumber: manifest/match)
- `control_bicubic_x4.csv` — kontrol reproduksi baseline (660 baris, Δ=0)
- `lapis1_measurements.csv` — 352 baris (UNDIST_A/B)
- `lapis3_measurements.csv` — 660 baris (RECTIFY)
- `lapis3_homography.csv` — H + residu + skala warp per foto (30 foto)
- `lapis4_scale2_fits.csv` / `.json` — (a, b) + held-out
- `summarize.py`, `find_boxes.py`, `measure_control.py`, `lapis1.py`,
  `lapis3.py`, `lapis4_fit.py`, `common.py`, `push_calib_layers.py`,
  `push_app_port.py` — skrip (reproducible, CPU saja, tanpa .pth)
- `app_redesign/` — file port lapis 4 (sudah ter-push ke measurement)
- `LAPORAN_AKHIR.md` — file ini

## Push / Drive (verifikasi)

- skripsi-experiments `paper10/calib_layers/`: via `push_calib_layers.py` —
  commit `6108ef75d7ef878b1c6604945731cb77f180f889` (16 file, terverifikasi via
  Contents API: LAPORAN_AKHIR.md, lapis1/3_measurements.csv, dll. ada).
- Drive folder test-teknik-10-paper (`1viAIEgEDnC11jLe_aS0dAXab4QpX6eIg`),
  terverifikasi via files.list (7 file ada):
  - `LAPORAN_calib_layers.md` — ID `19cyt8_OA1jR46kPC4kCZBx-7gzxVgXJH`
    (versi final; ID lama `19PID...` sudah dihapus dan diganti)
  - `lapis1_measurements.csv` — ID `1vZpHguhWIcfXyKFRJKVMJkZFTUs-gqQd`
  - `lapis3_measurements.csv` — ID `1PTVkQLHgMIouMXlQBluzfxBl1iUBfA40`
  - `lapis3_homography.csv` — ID `1uNsukwOgk6cXYjyTVQhSOP_owvta4FqU`
  - `lapis4_scale2_fits.csv` — ID `1p_CKM4BJY1YbFkxkDDsKhoXpl-mcphk5`
  - `control_bicubic_x4.csv` — ID `1d1cwSwhcMdfIzWAvLW774_nVzfjnMIdz`
  - `boxes.csv` — ID `1iR1JrEyXsm0S_JRwW9Qfpz6APAQeMMU5`
- App port: ErilW/measurement branch redesign-3-tahap, commit
  `104ec42b0c16becb2a61b88565da9043bfd65739` (terverifikasi).
