# Skripsi — Komparasi Model Super-Resolution dalam Pengukuran Geometris

Repo tunggal untuk semua eksperimen skripsi Eril (TI Universitas Universal).
Model final: **EDSR, HAT, Real-ESRGAN + RAW + Bicubic**. Scope = komparasi
pretrained, tanpa fine-tuning.

## GT baru (pin gauge, 27 Nov 2026)

GT lama (jangka sorong) terbukti salah; GT baru dari pin gauge:

| Lubang | GT lama | GT baru |
|---|---|---|
| L01 | 14,12 | 14,23 |
| L02 | 15,31 | 15,40 |
| L03 | 3,18 | 3,40 |
| L04 | 6,15 | 6,40 |
| L05 | 13,04 | 13,26 |
| L06 | 7,03 | 7,29 |
| L07 | 10,24 | 10,30 |
| L08 | 10,31 | 10,87 |
| L09 | 4,81 | 5,40 |
| L10 | 8,30 | 8,30 |
| L11 | 12,32 | 12,30 |

Dengan GT baru, bias sistematis hilang. Hasil per kamera (bukan pooled):
RAW menang MAE di IP17 (0,12), X3 (0,10), X7 (0,09); webcam seri (~0,23-0,25).
Detail lengkap di Google Sheets hasil (link di bawah) dan `ablasi/recompute_new_gt_final.txt`.

## Struktur

```
sr-app/        # aplikasi SR + MIC (sr_models.py, app.py, modal.sh, modal_forwarder.py)
rerun/         # eksperimen penuh 26 Nov: 1.716 kombinasi (Kaggle kernels + Modal + scoring)
ablasi/        # ablasi skala 2x/3x/8x/16x + recompute GT baru + spreadsheet builder
transcripts/   # transkrip bimbingan via Gemini API (gemini_transcribe.py)
hasil_gt_baru/ # ringkasan hasil GT baru (CSV mentah ada di Drive, lihat bawah)
```

## Cara jalan (sendiri, dari Drive)

Data mentah (crop PNG ~26 GB) dan bobot model (5 GB) TIDAK ada di repo ini.
Ambil dari Drive:

- Data hasil MIC: `skripsi_data_hasil_MIC_19-27Nov2026.zip`
- Code + model: `skripsi_experiment_20261126_code_models.zip`
- Code terbaru (repo ini, zip): `skripsi_code_27nov2026.zip` dan
  `skripsi_rerun_26nov2026.zip`
- Hasil GT baru (CSV lengkap, kolom `err_baru_mm`): `scores_rerun_newGT.csv`
  (86.574 baris) dan `scores_ablasi_newGT.csv` (149.636 baris) — lihat Drive.

### 1. Scoring MIC (lokal, tanpa GPU)

```bash
python3 rerun/score_mic_rerun_new.py   # skor re-run 4x
python3 ablasi/score_mic_ablasi.py     # skor ablasi
```

### 2. Recompute GT baru (lokal)

```bash
python3 ablasi/recompute_new_gt.py        # hitung ulang semua metrik dgn GT pin gauge
python3 ablasi/build_gt_spreadsheet.py     # kirim hasil ke Google Sheets
```

### 3. SR inference (butuh GPU)

- Kaggle: `rerun/build_kernels_kaggle.py` lalu push kernel
  (`rerun/kernels_kaggle/<model>/script.py`). Butuh akun Kaggle + kuota GPU.
- Modal: `rerun/modal_app.py` + `rerun/modal_scripts/`. Butuh akun Modal + token.
- Ablasi skala: `ablasi/build_kernels_ablasi.py`.

### 4. Transkrip bimbingan (Gemini API)

```bash
export GEMINI_API_KEY=...   # atau simpan di ~/.secure/gemini_api_key
python3 transcripts/gemini_transcribe.py <audio.m4a> <out.txt> <label>
```

Model: `gemini-3.8-flash`. Kalau 503 (server penuh), retry nanti; file audio
yang sudah ter-upload tetap ACTIVE sampai 29 Nov 2026.

## Yang dibutuhkan

- Akun Kaggle (GPU) + kuota mingguan — 27 Nov 2026 kuota habis, HAT-S/L +
  EDSR-baseline antre sampai reset.
- Akun Modal + token (`~/.modal.toml`).
- Gemini API key untuk transkrip.
- Google Sheets API untuk `build_gt_spreadsheet.py`.
- Data crop + bobot model dari Drive (link di atas).

## Aturan penulisan (mengikat)

- Bahasa naskah normal, jangan di-elitkan. Tanpa em dash.
- MIC = metode pengukuran, BUKAN metrik, BUKAN preprocessing.
- Metrik: Bias / MAE / SD / MaxAE lawan GT.
- Angka dilaporkan per kamera, bukan pooled.
- Jangan sebut jumlah lubang di topik/abstrak proposal.
- Kalibrasi jangan disebut "sederhana".
