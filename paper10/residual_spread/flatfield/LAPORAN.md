# Workstream 3 — Normalisasi iluminasi flat-field: LAPORAN

**Pertanyaan:** apakah mengoreksi ketidakseragaman backlight mengurangi
sebaran (SD) per lubang dan mengalahkan ZERNIKE_LS + scale2 (280/330)?

**Jawaban singkat: TIDAK.** Backlight memang tidak seragam (terukur,
~17–22% rentang kecerahan antar lubang pada IP17/X7), tetapi variasinya
lambat: hanya ~2–3% di seberang satu lubang, sehingga koreksi
flat-field hanya menggeser diameter rata-rata **0,0016 mm**
(maks. 0,061 mm pada satu baris) — jauh di bawah toleransi
(0,05–0,20 mm) dan di bawah SD residu (~0,06–0,15 mm).
ZERNIKE_LS + scale2 (LOPO) tetap **280/330 tanpa koreksi vs 279/330
dengan koreksi**; SD per lubang berubah ≤0,0005 mm di semua kamera.
Koreksi ini bukan penyebab sebaran residu.

## 1. Seberapa tidak seragam backlight? (30 foto utuh, E1 = kecerahan pusat lubang)

Medan diestimasi per foto (plat berpindah antar foto, jadi fit per foto
wajib). E1: mean intensitas cakram r=0,3·R di pusat tiap lubang
(11 sampel/foto) → fit polinomial orde-2. E2 (cek silang): median
piksel terang di luar plat, fit yang sama.

| kamera | kecerahan pusat lubang (mean) | SD antar lubang | rentang | R² fit E1 | rentang medan di atas plat | variasi di seberang 1 lubang | status |
|---|---|---|---|---|---|---|---|
| IP17 | 176 | 4,6% | 14–18% | 0,78–0,89 | 27–34% | 2,4–3,2% | **terukur, tak jenuh** |
| X7 | 155 | 5,3% | 17–22% | 0,78–0,86 | 32–39% | 2,3–3,3% | **terukur, tak jenuh** |
| webcam_1080 | 248–252 | 1–3,6% | 4–12% | 0,69–0,94 | 5–24% | 0,3–1,8% | jenuh sebagian (18–22% piksel terang ≥250) |
| webcam_4K | 252 | 0,4% | 0,8–2,2% | 0,70–0,90 | 1–4% | 0,1–0,2% | jenuh (klip ~252) |
| webcam_720 | 253 | 0,4% | 0,9–2,1% | 0,40–0,55 | 2–4% | 0,2–0,4% | jenuh |
| webcam_4K_44cm | 252 | 0,7% | 1,6–2,4% | 0,75–0,99 | 4–5% | 0,3% | jenuh |
| X3 | 255 | 0,2% | 0,4% | — | 0,7% | 0,1% | jenuh |
| webcam_2K | 255 | 0,0% | 0,0% | — | 0,0% | 0,0% | **jenuh total — medan tak terukur** |

Bentuk medan: kubah (terang di tengah, redup di tepi) — kecerahan
berkorelasi negatif dengan jarak dari pusat plat (r = −0,61 IP17;
−0,45 X7). Bentuk medan stabil antar foto dalam koordinat frame
(korelasi antar-foto 0,77 IP17; 0,78 X7; 0,95–0,98 webcam yang
jenuhnya masih menyisakan sinyal bentuk). E2 mengonfirmasi kubah
pada IP17 (korelasi E1–E2 di lubang 0,64–0,86) tetapi berisik pada
X7 (0,17–0,42) — E2 hanya cek silang orde besaran, bukan penaksir
utama. **Medan yang diukur = gabungan backlight + vignetting lensa +
shading sensor** (ketiganya multiplikatif; tidak dapat dipisah dari
satu foto, dan pembagiannya sama sehingga tidak perlu dipisah).

**Batasan jujur (penting):** tidak ada frame kosong (foto tanpa plat),
jadi medan diestimasi dari foto yang sama — E1 memakai lubang sebagai
jendela ke backlight, E2 mengekstrapolasi dari luar plat. Pada 6 dari
8 kamera backlight **jenuh (klip 250–255)** sehingga medan di sana
tidak terukur dari foto; fit polinomialnya ~datar dan koreksinya
≈ identitas (terbukti: X3 & 2K menghasilkan diameter yang *persis*
sama, |Δd| = 0,0000). Untuk 1080 (jenuh sebagian) angka rentang
medan 24% adalah ekstrapolasi dari sampel terklip — batas bawah /
terdistorsi, bukan ukuran pasti. Hanya IP17 & X7 yang menjadi uji
flat-field yang sesungguhnya.

## 2. Metode koreksi & pengukuran

- Per crop: patch medan E1 pada box crop (boxes.csv; crop = box foto
  persis, max|diff| = 0), dinormalisasi **per-crop ke mean 1** —
  koreksi hanya menghilangkan kemiringan di dalam crop, bukan
  menggeser level global (level tidak memengaruhi MIC yang
  Otsu-nya scale-invariant; ini menjaga perbandingan tetap bersih).
  `corrected = clip(round(gray / patch), 0, 255)`.
- Kendaraan: **EDSR_x4** (330 crop SR, langsung) dan **RAW**
  (crop RAW → koreksi 1x → bicubic 4x). Ukur MIC_PY + ZERNIKE_LS
  (tuned, kernel scale 4) lewat jalur cepat yang mereplikasi persis
  `measure_all_18`.
- scale2: LOPO leave-one-photo-out, `bias = a + b·GT` per kamera,
  sama seperti `lapis4_fit.py`.

**Kontrol (validasi jalur):** NOCORR mereproduksi baseline persis —
EDSR_x4: max|Δd| = 0,0000, 0 pass mismatch (n=660);
BICUBIC_x4_TUNED: sama (n=660); 0 NaN. LOPO NOCORR mereproduksi
angka paper10 persis: ZERNIKE_LS 280/330, MIC_PY 268/330.

## 3. Hasil: koreksi vs tanpa koreksi (held-out LOPO, ZERNIKE_LS)

| kendaraan | kondisi | tanpa scale2 pass | LOPO scale2 pass | LOPO MAE | LOPO SD | LOPO MaxAE |
|---|---|---|---|---|---|---|
| EDSR_x4 | tanpa koreksi | 130/330 | **280/330** | 0,0750 | 0,0991 | 0,376 |
| EDSR_x4 | **+ flat-field** | 130/330 | **279/330** | 0,0751 | 0,0994 | 0,377 |
| BICUBIC_x4 | tanpa koreksi | 125/330 | 280/330 | 0,0749 | 0,0992 | 0,378 |
| BICUBIC_x4 | **+ flat-field** | 125/330 | 279/330 | 0,0749 | 0,0993 | 0,379 |

Per kamera, EDSR ZERNIKE_LS LOPO (tanpa → dengan koreksi):
IP17 41→40 (satu-satunya yang berubah), X3 21→21, X7 42→42,
1080 36→36, 2K 34→34, 4K 36→36, 44cm 33→33, 720 37→37.
MIC_PY LOPO: EDSR 268→270, BICUBIC 270→271 (perubahan ±1–2 lubang
per 330 = flip lubang borderline, bukan perbaikan sistematis).

**SD per lubang** (antar foto, ZERNIKE_LS, mean atas 11 lubang) —
tanpa scale2, tanpa → dengan koreksi: IP17 0,0541→0,0545;
X3 0,0306→0,0306; X7 0,0310→0,0315; 1080 0,0785→0,0791;
2K 0,1019→0,1019; 4K 0,0656→0,0657; 44cm 0,1206→0,1210;
720 0,0566→0,0567. **Perubahan ≤0,0005 mm di semua kamera** —
SD tidak turun. Hasil sama dengan scale2 LOPO.

**Seberapa besar diameter bergerak:** paired |Δd| FLAT−NOCORR
(EDSR, 660 baris): mean **0,0016 mm**, maks 0,061 mm (satu baris
MIC_PY, 1080/L01/foto 235520 — lubang yang sampelnya terklip);
hanya 5,3% baris bergerak >0,01 mm dan 0,15% >0,05 mm.
Patch yang diterapkan: IP17/X7 rentang rata-rata 11,6% di seluruh
box crop (maks 32–34%), tetapi hanya ~2–3% di seberang lubang itu
sendiri — itulah yang menentukan diameter.

## 4. Interpretasi

Medan iluminasi memang ada dan besar lintas plat (~30%), tetapi
lambat: gradien di seberang satu lubang hanya ~2–3%, dan tepi lubang
adalah step tajam — kemiringan 2–3% hanya menggeser titik potong
ambang ~0,002 mm. Karena itu koreksi flat-field **tidak dapat**
menjelaskan SD residu 0,06–0,15 mm per lubang; sebaran itu harus
berasal dari sumber lain (noise tepi / fokus / segmentasi).
Implikasi praktis: tidak perlu frame kosong / kalibrasi flat-field
di app — kalaupun dipasang, efeknya ~nol pada kamera-kamera ini,
dan pada kamera yang jenuh koreksinya memang tidak terdefinisi.

## 5. File (di `~/workspace/residual_spread/flatfield/`)

- `LAPORAN.md` (ini), `estimate_illumination.py`, `measure_flatfield.py`,
  `analyze_flatfield.py`
- `illumination_per_photo.csv` (30 foto), `illumination_per_hole.csv`
  (330 lubang), `illumination_fields.json` (koefisien poli per foto)
- `flatfield_measurements.csv` (2640 baris: 330 crop × 2 kendaraan ×
  2 kondisi × 2 metode), `flatfield_patch_stats.csv` (660 patch)
- `flatfield_summary.csv` (Bias/MAE/SD/MaxAE/pass per kamera),
  `flatfield_perhole_sd.csv`, `flatfield_paired_delta.csv`,
  `flatfield_control_check.txt`
- Log: `edsr_run.log`, `raw_run.log`
- Tidak ada push GitHub / upload Drive (menunggu koordinator).
- Venv: `~/workspace/calib_layers/.venv` (cv2 5.1.0 + numpy + pandas).
  CPU saja; tanpa load `.pth`; tanpa Kaggle. Code eksperimen lain
  tidak diubah.

### Catatan koreksi diri selama kerja
Skrip analisis v1 sempat salah menyelaraskan bias LOPO (array
terurut diserahkan ke baris tak terurut → hasil LOPO 282/330).
Bug ditemukan karena angka tidak mereproduksi baseline paper10,
diperbaiki (Series terindeks), dan setelah perbaikan LOPO NOCORR
= 280/330 persis seperti paper10 — validasi silang ini tercantum
di `flatfield_control_check.txt` dan di atas.
