# Eksperimen skripsi — versi lokal (rapi)

Komparasi Super-Resolution untuk pengukuran komponen lembaran logam.
Kode testing saja: SR + ukur MIC + hitung ulang lawan GT baru.
Bisa jalan lokal penuh (CPU atau GPU sendiri), tanpa Kaggle/Modal.

## Yang dibutuhkan

1. **Python 3.10+** (Windows/macOS/Linux)
2. **Paket Python:**
   ```
   pip install -r requirements.txt
   ```
   CPU-only cukup. Kalau ada GPU NVIDIA, install torch CUDA dari
   https://pytorch.org (lebih cepat, tidak wajib).
3. **Data** — lihat `data/README.md`:
   - `data/crops/` — 286 crop lubang (dari Drive)
   - `data/models/` — bobot EDSR, HAT, Real-ESRGAN (dari Drive)

## Cara jalan

```bash
# Satu model, satu skala (contoh: EDSR 4x)
python run_all.py sr --model EDSR --scale 4
python run_all.py score --model EDSR --scale 4
python run_all.py report

# Atau sekaligus:
python run_all.py all --model EDSR --scale 4

# Semua model (EDSR, HAT, Real-ESRGAN, BICUBIC + RAW):
python run_all.py all --model all --scale 4
```

Hasil:
- `out/sr/<MODEL>_x<skala>/` — gambar hasil upscale
- `out/scores.csv` — semua skor, langsung lawan GT baru (pin gauge)
- Tabel per kamera dicetak di terminal oleh `report`

## Struktur

```
config.py            angka bersama: GT (pin gauge), skala kalibrasi, model, path
run_all.py           satu pintu masuk (sr / score / report / all)
src/
  models.py          loader EDSR, HAT, Real-ESRGAN (RRDBNet)
  sr.py              upscale 1 gambar / 1 folder (skala 2/3/4/8/16)
  mic.py             pengukuran MIC (distance transform PRECISE)
  battery.py         metode pengukuran Tahap 4 (9 metode)
  scoring.py         skor 1 sel (model x skala) -> CSV, lawan GT baru
  report.py          tabel Bias/MAE/SD/MaxAE PER KAMERA
  vendor/
    hat_arch.py      arsitektur HAT (XPixelGroup/HAT, e76bed7)
    basicsr/         stub minimal untuk hat_arch (registry + arch_util)
data/
  crops/             286 crop (diisi sendiri, lihat data/README.md)
  models/            bobot (diisi sendiri)
```

## Skala

- 4x: langsung dari model x4.
- 2x/3x: x4 lalu bicubic ke target (pendekatan lokal; run Kaggle
  memakai bobot native x2/x3).
- 8x: x4 lalu x4 lagi, bicubic ke 8x (cascade; ablasi: 2x lalu 4x).
- 16x: x4 lalu x4 lagi (cascade; ablasi: 4x lalu 4x).

## Aturan laporan (keputusan Eril)

- Angka dilapor **per kamera**, tidak pernah pooled.
- Varian utama: **app_MIC**.
- GT = pin gauge saja (GT lama jangka sorong dilupakan):
  L01 14,23; L02 15,4; L03 3,4; L04 6,4;
  L05 13,26; L06 7,29; L07 10,30; L08 10,87; L09 5,4; L10 8,3; L11 12,3.
- Model final: EDSR, HAT, Real-ESRGAN + RAW + Bicubic.
  Scope = komparasi pretrained, tanpa fine-tuning.
