# Eksperimen skripsi — versi clean (dari nol)

Komparasi Super-Resolution untuk pengukuran komponen lembaran logam.
Kode testing saja: SR + ukur MIC + skor lawan GT baru + EDA.
Jalan lokal penuh (CPU atau GPU sendiri), tanpa Kaggle/Modal, tanpa GUI.

## Aturan proyek

- **Skala hanya 2x, 3x, 4x** (bobot native per skala). 8x/16x dilarang:
  cascade = double run, tidak benar, butuh double model.
- **GT hanya pin gauge** (GT lama jangka sorong dilupakan).
  `data/gt_new.txt`: L01 14,23; L02 15,4; L03 3,4; L04 6,4;
  L05 13,26; L06 7,29; L07 10,30; L08 10,87; L09 5,4; L10 8,3; L11 12,3.
- **Laporan per kamera**, tidak pernah pooled.
- **Tier dipisah per folder eksperimen** (bukan dicampur):
  EDSR baseline (ringan, 1,5M) / full (berat, 43M);
  HAT S (ringan, 9,6M) / M (medium, 20,8M) / L (berat, ~41M).
- **Log, hasil, dan data besar tetap disimpan lokal** di `results/` dan
  `logs/` — jangan dihapus. Yang tidak masuk git diatur di `.gitignore`,
  bukan dengan menghapus file.
- MIC adalah **metode pengukuran** (diameter dari siluet lubang),
  bukan metrik. Metrik: Bias/MAE/SD/MaxAE lawan GT baru.
  Preprocessing: blur + Otsu + morph + pilih komponen, sebelum MIC.

## 1. Siapkan Python + paket

Python 3.10+. CPU-only cukup; kalau ada GPU NVIDIA, install torch
CUDA dari https://pytorch.org (lebih cepat, tidak wajib).

```bash
pip install -r requirements.txt
```

## 2. Ambil data + bobot

```bash
python fetch_data.py --check     # lihat apa yang sudah ada / kurang
python fetch_data.py             # unduh semua (crop + bobot)
python fetch_data.py --crops     # hanya 286 crop
python fetch_data.py --weights   # hanya bobot
```

Yang diunduh:

| Isi | Sumber |
| --- | --- |
| 286 crop (`data/plat/<kamera>/`) | Bundle Drive Eril `skripsi_local_data.zip` |
| EDSR baseline x2/x3/x4 | HuggingFace `asrimanth/edsr-base-x2/x3/x4` |
| EDSR full x2/x3/x4 | Server resmi SNU (EDSR-PyTorch) |
| HAT-S x4 | Google Drive resmi XPixelGroup |
| HAT-M x4 (ImageNet-pretrain) | Google Drive resmi XPixelGroup |
| RealESRNet_x4plus.pth | GitHub release resmi xinntao/Real-ESRGAN |

Catatan penting:

- **Bundle Drive belum publik** (hanya owner, dicek 27 Nov 2026).
  `fetch_data.py` mencoba `gdown`; kalau gagal, ikuti cara manual
  yang dicetak script (download zip dari Drive, ekstrak ke `data/`).
  Supaya `gdown` jalan tanpa login, ubah sharing file
  `skripsi_local_data.zip` di Drive jadi "siapa saja yang punya link".
- **HAT-L x4 dan HAT x2/x3 TIDAK TERVERIFIKASI** (ID file + SHA belum
  bisa dicek). Folder resmi ada di `config.py` (`hat_L_x4`,
  `hat_x2_x3`) — unduh manual dari folder itu bila perlu, dan jangan
  pakai diam-diam sebelum SHA dicek.
- **EDSR full x2/x3/x4 BELUM TERVERIFIKASI**: URL-nya dari kode resmi
  EDSR-PyTorch, tapi server SNU (`cv.snu.ac.kr`) menutup koneksi tanpa
  respons saat diuji dari VM 27 Nov 2026 — file belum bisa diunduh.
  Coba lagi dari laptop (jaringan lain) atau pakai bundle Drive.
- **Real-ESRGAN hanya 4x**: stage-1 net (`RealESRNet`) resmi hanya ada
  x4. Model GAN `RealESRGAN_x2plus.pth` (x2) memang ada di release
  resmi, tapi itu model GAN hasil fine-tuning, bukan stage-1 net —
  tidak dipakai agar perbandingan konsisten.
- **File lokal HAT_SRx4.pth bukan varian ImageNet-pretrain.**
  SHA-nya `02dabea478aa...` (bukan `4ee053c42461...`), jadi itu varian
  DF2K. Di repo ini namanya tetap `HAT_SRx4.pth`; varian
  ImageNet-pretrain diunduh terpisah sebagai
  `HAT_SRx4_ImageNet-pretrain.pth`. Konfigurasi M yang dipakai
  re-run/ablasi memakai yang ImageNet-pretrain.

## 3. Satu mode (SR + MIC di gambar/crop)

```bash
# Satu folder crop (mis. webcam 4K, EDSR baseline 4x)
python run_inference.py --camera webcam_4K --model EDSR --tier baseline \
    --scale 4 --input data/plat/webcam_4K

# Satu gambar saja, kalibrasi dipilih sendiri
python run_inference.py --camera X7 --model HAT --tier M --scale 4 \
    --calib X7 --input data/plat/X7/X7_123_L01.png

# Baseline (tanpa model)
python run_inference.py --camera IP17 --model RAW --input data/plat/IP17
python run_inference.py --camera IP17 --model BICUBIC --scale 4 \
    --input data/plat/IP17
```

Hasil: `results/<kamera>/<model>_<tier>_x<skala>/scores.csv`
(gambar SR di `.../sr/`). Argumen `--calib` memilih kalibrasi yang
dipakai untuk hitung `d_mm` (default = kalibrasi kamera itu sendiri;
daftar kalibrasi di `data/calibs/<kamera>.yaml`).

## 4. Semua mode

```bash
python run_all.py                              # semua kamera x mode
python run_all.py --cameras webcam_4K X7       # sebagian kamera
python run_all.py --models EDSR HAT            # sebagian model
python run_all.py --scales 4                   # hanya 4x
python run_all.py --limit 4                    # tes cepat: 4 crop/mode
python run_all.py --dry-run                    # lihat daftar mode saja
python run_all.py --resume                     # lewati mode yang sudah ada
```

Tiap mode terpisah: `results/<kamera>/<model>_<tier>_x<skala>/`.
Log jalan: `logs/run_all_<waktu>.log` (tetap disimpan, tidak masuk git).

## 5. Ringkasan (per kamera, tidak pernah pooled)

```bash
python summarize.py
python summarize.py --out results/summary.csv
```

Mencetak Bias/MAE/SD/MaxAE per kamera, lalu rata-rata error per lubang.

## 6. EDA

```bash
python eda.py
```

Hasil di `results/eda/`:

- `eda_<kamera>.png` — distribusi error, boxplot per mode, Bias vs skala
- `per_mode.csv` — Bias/MAE/SD/MaxAE per (kamera, model, tier, skala)
- `per_hole.csv` — rata-rata error + MAE per lubang

## Struktur

```
config.py            angka + semua link download (GT, kalibrasi, tier)
fetch_data.py        unduh data + bobot ke data/ (idempotent)
run_inference.py     satu mode: SR + MIC di gambar/crop (CLI)
run_all.py           semua kamera x model x tier x skala
summarize.py         tabel Bias/MAE/SD/MaxAE PER KAMERA + per lubang
eda.py               EDA: gambar + tabel ke results/eda/
requirements.txt     torch, opencv, numpy, scipy, einops, matplotlib, ...
src/
  models.py          loader EDSR (baseline/full, x2/x3/x4), HAT (S/M/L),
                     Real-ESRGAN (x4 saja)
  sr.py              upscale native 2/3/4 (tanpa cascade)
  mic.py             pengukuran MIC (distance transform PRECISE)
  battery.py         metode pengukuran Tahap 4 (9 metode)
  scoring.py         skor 1 sel -> CSV, lawan GT baru
  report.py          agregasi Bias/MAE/SD/MaxAE (dipakai summarize/eda)
  vendor/            arsitektur HAT + stub basicsr
data/
  gt_new.txt         GT pin gauge (satu-satunya GT)
  plate_meta.txt     ID plat + orientasi (TANYAKAN KE ERIL bila kosong)
  calibs/<kamera>.yaml   satu file per kamera: mm_per_px, metode, tanggal
  plat/<kamera>/     286 crop, dipisah per kamera (tidak masuk git)
  models/            bobot (diunduh fetch_data.py, tidak masuk git)
results/             semua CSV hasil + EDA (tidak masuk git, tetap disimpan)
logs/                log jalan (tidak masuk git, tetap disimpan)
```

## Gotcha yang sudah terverifikasi

- Nama atribut EDSR **harus** tetap `edsr_head`/`edsr_body`
  (kunci checkpoint); mengganti nama merusak load.
- Jangan jalankan SR di atas crop yang sudah di-upscale (OOM di mesin
  kecil) — selalu dari crop native.
- Bobot dimuat dengan `weights_only=True` (aman dari pickle).
- Real-ESRGAN yang dipakai = `RealESRNet_x4plus.pth` (stage-1, loss L1
  saja), **bukan** hasil fine-tune GAN. Tulis begitu di Bab 3.
