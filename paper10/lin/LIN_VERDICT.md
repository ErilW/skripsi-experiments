# Verdict: Lin 2026 — TIDAK diimplementasi ulang (sudah tercakup)

**Paper:** Shengbin Lin et al., "Multi-feature dimension measurement method for sheet
metal parts based on PRT files and machine vision", *Measurement* 258 (2026) 119276,
DOI 10.1016/j.measurement.2025.119276.
**Sumber yang dibaca:** `~/workspace/thesis_knowledge/papers/K_lin.pdf` (10 hlm.),
ekstrak teks di `K_lin.txt` (file ini satu folder).
**Tanggal verdict:** 2 Des 2026. **Kerja:** CPU saja, tanpa GPU, tanpa load file `.pth`.

## Keputusan

**Metode Lin untuk lubang bundar JANGAN diimplementasi sebagai metode baru.**
Alur ukur Lin — binarisasi → deteksi tepi sub-pixel → fitting lingkaran aljabar —
adalah kelas metode yang sama dengan **ZERNIKE_LS** (dan, pada pembacaan
kontur piksel, **LS_KONTUR**), yang keduanya SUDAH terskor pada 330 crop EDSR_x4.
Lin tidak menamai operator sub-pixelnya, tidak memberi persamaan maupun
parameternya, sehingga tidak ada "metode Lin" yang bisa diimplementasi secara
setia selain meniru kelas yang sudah ada. Mengimplementasi satu operator
sub-pixel pilihan sendiri (mis. Canny + interpolasi parabola) lalu melabelinya
"Lin" adalah fabrikasi — itu bukan yang ditulis Lin.

## 1. Apa yang sebenarnya ditulis Lin (dengan referensi section/persamaan)

### 1.1. Alur ukur lubang bundar — §3.2.1 dan §3.2.2 (hlm. 5)

- **§3.2.1 "Image preprocessing":** "Images captured under backlight conditions …
  undergo binarization followed by sub-pixel-level edge detection. Continuous edges
  are segmented into linear or circular arc primitives, with adjacent contours
  subsequently merged topologically" (Fig. 6).
- **§3.2.2, Feature 1 "Circular hole" (pseudocode, hlm. 5):**
  1. `SelectedXLD ← SelectShapeXld (UnionContours, 'circularity')` — pilih kontur
     dengan circularity sub-pixel pada rentang **[0.9, 1.0]**;
  2. `SortedContours ← SortContoursXld (…)`; 3. `CountObj`; 4–7. per kontur:
     `GeometricParameter ← FitCircleContourXld (ObjectSelected)` — fitting lingkaran,
     catat pusat dan radius.
  - Untuk slot (§3.2.2, Feature 2): kontur dari `GenContourRegionXld
    (SelectedRegions, 'border')` → `SegmentContoursXld (…, 'LinesCircles')` →
    `FitCircleContourXld (…, 'algebraic')` pada busur. Jadi fitting yang dipakai
    Lin bernama eksplisit **'algebraic'**.
- **Nama operatornya adalah operator HALCON XLD** (`SelectShapeXld`,
  `FitCircleContourXld`, `SegmentContoursXld`, `GenContourRegionXld`).
  Paper TIDAK PERNAH menyebut operator/fungsi deteksi tepi sub-pixelnya —
  tidak ada nama (mis. Zernike, momen, Canny, facet model), tidak ada
  persamaan, tidak ada parameter (ukuran jendela, ambang, dsb.).

### 1.2. Kalibrasi — §4.1 (hlm. 7)

- Pixel equivalent `k = L / l` (L = panjang fisik acuan, l = panjang piksel),
  diukur dari gauge block baja 25 mm grade 00, 10 foto multi-pose:
  **K = 0,021815 mm/px** (Tabel 3). Ini konsep yang sama dengan `MMPP`
  per kamera pada protokol Eril — kalibrasi skalar, bukan metode ukur baru.

### 1.3. Persamaan yang ada — semuanya BUKAN metode ukur

- **Eq. (1), §4.3:** `Δ = x − x0` — itu definisi **Bias**, sudah menjadi metrik
  protokol (Bias/MAE/SD/MaxAE).
- **Eq. (2), §4.4:** ketidakpastian Tipe A `uA = s/√n`, `s` = SD sampel
  (n = 10 ulangan). **Eq. (3):** `uC = √(uA² + uB²)`; **Eq. (4):** `U = k·uC`
  (k = 2, 95%). Ini analisis ketidakpastian GUM, bukan cara mengukur diameter.
  uB mereka = 0,4 px × 0,021815 = 0,008726 mm (asumsi akurasi posisi
  sub-pixel kamera industri 0,3–0,5 px).
- **§3.1 (PRT → DWG → CSV → Excel)** dan **§3.3 (algoritma sorting S1–S8,
  Fig. 4, Tabel 1–2):** ekstraksi parameter standar dari file CAD dan
  pencocokan urutan fitur terhadap gambar teknik. Bukan pengukuran diameter,
  dan tidak bisa dipakai di skripsi Eril: tidak ada file PRT, lubang sudah
  berlabel L01–L11, GT dari penggaris (bukan dari gambar teknik).

### 1.4. Hasil yang diklaim Lin (konteks, bukan pembanding langsung)

- Benda A (4 lubang Ø8 mm) dan Benda B (Ø4, Ø6, slot, rounded-rect):
  galat ukur rata-rata **< 0,05 mm**, ketidakpastian gabungan ~0,0087 mm,
  siklus 0,7 detik/benda (Abstract, §4.2–§4.4, Tabel 4–7).
- Perangkat: kamera industri Hikvision MV-CE200-10GM 5472×3648, lensa
  telecentric ganda, backlight (§2.2). Angka ini diraih pada perangkat dan
  benda mereka sendiri — tidak bisa dibandingkan langsung dengan skor
  protokol Eril (kamera lain, plat lain, GT penggaris).

## 2. Pemetaan langkah-demi-langkah ke metode yang sudah ada

| Langkah Lin (§) | Padanan yang sudah ada & terskor | Sama / beda |
|---|---|---|
| Binarisasi (§3.2.1) | `segment_hole_mask` di `mic.py` (Gaussian blur + Otsu + close, kernel di-scale) dan `segment_crop` di `battery.py` (blur + Otsu + komponen terhubung) | **Sama** — Otsu pada backlight |
| Seleksi kontur circularity [0,9; 1,0] (§3.2.2) | `segment_crop`: filter circularity `4πA/P² ≥ 0,65`; `mic.py`: komponen terdekat pusat ROI | **Sama jenisnya** — Lin hanya lebih ketat (0,9 vs 0,65). Ini kriteria seleksi, bukan operator ukur; tidak mengubah diameter |
| Deteksi tepi sub-pixel (§3.2.1) | **ZERNIKE_LS**: `zernike_points`/`zernike_edge` (`battery.py`) — momen Zernike pada patch di sekitar tiap titik kontur → posisi tepi sub-pixel | **Tidak dapat dibedakan dari naskah.** Lin tidak menamai operatornya. Kelasnya sama: titik tepi sub-pixel dari citra gray |
| Fitting lingkaran 'algebraic' (§3.2.2) | `kasa()` di `battery.py` — least-squares aljabar (Kasa) `2x·cx + 2y·cy + c = x²+y²`. Dipakai oleh ZERNIKE_LS, LS_KONTUR, CANNY_LS, RANSAC | **Sama persis** — `FitCircleContourXld(…, 'algebraic')` HALCON adalah fitting aljabar Kasa |
| Diameter = 2 × radius fit (§3.2.2) | ZERNIKE_LS / LS_KONTUR: `2 * kasa(pts)[2]` | **Sama** |
| Kalibrasi k = L/l (§4.1) | `MMPP` per kamera di `measure_tuned.py` (dari papan catur) | **Sama konsepnya** |
| Eq. (1) Δ = x − x0 (§4.3) | Metrik Bias protokol | **Sama** |
| Eq. (2)–(4) ketidakpastian (§4.4) | Bukan metode ukur | — |

Yang **berbeda dari MIC_PY** — dan ini penting untuk dicatat: Lin TIDAK memakai
maximum inscribed circle / distance transform. Lin mengukur diameter dari
lingkaran yang di-fit ke titik tepi (bukan dari siluet). Tapi perbedaan itu
sudah tercakup oleh ZERNIKE_LS, yang memang dibangun untuk jalur itu
(sub-pixel edge + LSQ circle fit). Jadi "Lin ≠ MIC_PY" benar, tetapi
"Lin = kelas ZERNIKE_LS" juga benar, dan ZERNIKE_LS-lah pembanding yang tepat.

## 3. Skor yang sudah ada (EDSR_x4, 330 crop, GT penggaris) — pembanding Lin

Dari `~/workspace/paper10_techniques/baseline.csv` (ZERNIKE_LS) dan
`~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv`
(LS_KONTUR, dihitung ulang 2 Des 2026 dari file yang sama):

| Kamera | ZERNIKE_LS (MAE / pass) | LS_KONTUR (MAE / pass) | MIC_PY (MAE / pass) |
|---|---|---|---|
| IP17 | 0,060 / 40/44 | 0,068 / 38/44 | 0,101 / 35/44 |
| X7 | 0,079 / 37/44 | 0,097 / 32/44 | 0,084 / 35/44 |
| X3 | 0,155 / 11/22 | 0,176 / 6/22 | 0,097 / 19/22 |
| webcam_1080 | 0,193 / 14/44 | 0,248 / 6/44 | 0,206 / 9/44 |
| webcam_720 | 0,155 / 24/44 | 0,232 / 8/44 | 0,196 / 14/44 |
| webcam_4K | 0,251 / 4/44 | 0,278 / 2/44 | 0,209 / 11/44 |
| webcam_2K | 0,501 / 0/44 | 0,519 / 0/44 | 0,459 / 0/44 |
| webcam_4K_44cm | 0,708 / 0/44 | 0,746 / 0/44 | 0,635 / 0/44 |

(Pembacaan: pada IP17/X7, jalur "sub-pixel edge + fitting lingkaran" yang
diwakili Lin justru MENGALAHKAN MIC_PY; pada webcam 4K/1080/720 MIC_PY
lebih baik. Ini skor kelas metode Lin yang sesungguhnya pada data Eril —
tidak perlu diukur ulang dengan label lain.)

## 4. Mengapa tidak ada implementasi — alasan yang bisa diaudit

1. **Tidak ada spesifikasi operator.** Satu-satunya hal yang membuat Lin
   berbeda dari ZERNIKE_LS adalah operator sub-pixelnya, dan naskah tidak
   memberikannya. Implementasi apa pun yang saya tulis akan memakai operator
   pilihan saya (Zernike / Canny-parabola / gradien), bukan Lin.
2. **Fitting-nya identik.** `FitCircleContourXld 'algebraic'` = Kasa =
   `kasa()` yang sudah dipakai ZERNIKE_LS/LS_KONTUR.
3. **Seleksi circularity bukan metode ukur.** Mengubah ambang 0,65 → 0,9
   hanya membuang kontur non-bundar lebih agresif; pada crop Eril yang
   berisi satu lubang, tidak mengubah diameter yang diukur.
4. **Sisa isi Lin bukan metode ukur diameter:** PRT→Excel (§3.1), sorting
   koordinat (§3.3), ketidakpastian GUM (§4.4) — tidak ada yang bisa
   diskor dengan protokol 330 crop.

## 5. Apa yang akan mengubah verdict ini

- Bila ditemukan sumber Lin yang menamai operator sub-pixelnya dengan
  persamaan/parameter (mis. publikasi/HALCON doc yang dirujuk eksplisit),
  dan operator itu BUKAN momen Zernike, maka operator tersebut layak
  diimplementasi sebagai metode baru dan diskor dengan protokol yang sama.
- Bila Eril memutuskan menguji ambang circularity 0,9 sebagai varian
  seleksi ZERNIKE_LS — itu varian parameter, bukan metode Lin, dan
  skornya hampir pasti identik pada crop satu lubang.

## 6. Catatan untuk naskah (bukan klaim ukur)

- Lin boleh dikutip di Bab 2 sebagai preseden "pengukuran multi-fitur
  lembaran logam berbasis citra + sub-pixel + fitting lingkaran" — dengan
  sitasi yang benar: Lin et al. (2026), *Measurement* 258, 119276.
- JANGAN tulis "metode Lin diuji pada data skripsi ini" — tidak diuji,
  karena tercakup ZERNIKE_LS/LS_KONTUR. Penulisan yang jujur: "alur
  binarisasi–tepi sub-pixel–fitting lingkaran aljabar pada Lin (2026)
  §3.2 diwakili dalam pengujian ini oleh metode ZERNIKE_LS/LS_KONTUR".
- Lin TIDAK punya koreksi offset (hanya ketidakpastian Tipe B, §4.4) —
  konsisten dengan cek offset 10 paper 2 Des 2026.
