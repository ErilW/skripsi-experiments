# Survey Model Super-Resolution ×4 — Keluarga CNN (Tanpa Transformer/SSM)

Tanggal: 2026-10-07
Tujuan: rekomendasi model CNN-only ×4 terbaik per 2026 untuk riset skripsi (pengukuran diameter lubang sheet metal).
Baseline yang sudah dimiliki user: EDSR ×4, RealESRNet ×4, SPSR ×4, Bicubic ×4.

## 1. Tabel Survey Kandidat

PSNR = Urban100 ×4, degradasi BI, sesuai laporan paper masing-masing (angka pembanding kasar; verifikasi dari paper asli untuk sitasi skripsi).

| Model | Paper / Tahun | Params | Urban100 ×4 PSNR | Repo resmi | Pretrained ×4 |
|---|---|---|---|---|---|
| RFDN | arXiv 2009.11551 / 2020 (AIM 2020 winner) | ~550K | ~26.11 | https://github.com/njulj/RFDN | ✅ di repo (`trained_model/RFDN_AIM.pth`, 1.75MB) |
| IMDN | ACM MM / 2019 | ~715K | ~26.04 | https://github.com/Zheng222/IMDN | ⚠️ Google Drive / Baidu (tidak dicoba) |
| RLFN | CVPRW / 2022 (NTIRE 2022 runtime winner) | ~543K | ~26.17 | https://github.com/fyan111/RLFN (fork aktif: gavinljj/rlfn) | ✅ direct GitHub raw (`model_zoo/rlfn_x4.pth`, 2.2MB) |
| ShuffleMixer | NeurIPS / 2022 | ~411K | ~26.08 | ddlee-cn/ShuffleMixer (repo tidak ditemukan saat survey) | ❌ tidak ditemukan sumber reliable |
| PAN | ECCV / 2020 | ~272K | ~26.1 | — | ❌ tidak ditelusuri (prioritas ke yang lebih baru) |
| SAFMN | ICCV / 2023 (NTIRE 2023 complexity runner-up) | ~240K | ~26.08 | https://github.com/sunny2109/SAFMN | ✅ HuggingFace `Meloo/SAFMN` (`SAFMN_DF2K_x4.pth`, 1MB) |
| SPAN | CVPRW / 2024 (NTIRE 2024 winner, dua track) | ~500K | SOTA di kelasnya (klaim paper) | https://github.com/hongyuanyu/SPAN | ⚠️ hanya via Google Drive bundle **>900MB** (terlalu besar, tidak di-download) |

## 2. Tiga Model Terpilih & Hasil Uji Inference

Test image: `cnn_sr_test/input_plat1_hole8.png` (100×100 crop lubang plat, sama untuk semua model).
Hardware: CPU Intel Xeon Platinum 8321HC, torch 2.14.1+cpu. Waktu = rata-rata 3 run.

| Model | Params (terukur) | Waktu CPU 100→400 | Status | File weights |
|---|---|---|---|---|
| SAFMN | 239,520 | **0.18 dtk** | ✅ OK — strict load, output visual benar | `models/SAFMN_DF2K_x4.pth` (1.0MB) |
| RLFN | 543,740 | 0.46 dtk | ✅ OK — strict load, output visual benar | `models/rlfn_x4.pth` (2.2MB) |
| RFDN | 433,448 | 0.45 dtk | ✅ OK — strict load, output visual benar | `models/RFDN_AIM_x4.pth` (1.75MB) |

Hasil upscale: `cnn_sr_test/safmn_x4.png`, `cnn_sr_test/rlfn_x4.png`, `cnn_sr_test/rfdn_x4.png`
Perbandingan edge crop: `cnn_sr_test/compare_edge_crop.png` (urutan: Bicubic, SAFMN, RLFN, RFDN)

Catatan implementasi:
- SAFMN: arsitektur ditulis standalone (`cnn_sr_test/safmn_arch.py`); forward resmi mengandung long skip `feats(x) + x` — tanpa ini output rusak (hanya edge). Diverifikasi dari kode resmi via jsdelivr.
- RLFN: kode dari repo `gavinljj/rlfn` (`model/rlfn.py` + `model/block.py`), import disesuaikan.
- RFDN: kode dari repo `njulj/RFDN` (`RFDN.py` + `block.py`), import disesuaikan.
- Tidak ada training/fine-tune. Inference only.

## 3. Yang Gagal / Tidak Dicoba (jujur)

- **SPAN**: kandidat terkuat di atas kertas (NTIRE 2024 winner), tetapi satu-satunya sumber weights resmi adalah Google Drive bundle yang membengkak >900MB saat di-download (melebihi budget 600MB) — download di-cancel dan file partial dihapus. Tidak ada mirror HuggingFace/GitHub Releases yang ditemukan. Status: **tidak diuji**.
- **IMDN**: weights hanya via Google Drive/Baidu; tidak dicoba karena sudah ada 3 model yang teruji dan IMDN lebih tua/lebih besar dari kandidat lain.
- **ShuffleMixer**: repo GitHub tidak ditemukan (404); tidak ada sumber weights reliable.
- **PAN**: tidak diprioritaskan (ECCV 2020, kalah baru dari kandidat lain).

## 4. Rekomendasi untuk Eksperimen Utama

Urutan rekomendasi berdasarkan (ringan + akurat + teruji jalan):

1. **SAFMN** — paling ringan (240K, 0.18 dtk), ICCV 2023, NTIRE 2023. Paling cepat, cocok untuk batch besar.
2. **RLFN** — NTIRE 2022 runtime winner, 544K, 0.46 dtk. Keseimbangan baik.
3. **RFDN** — AIM 2020 winner, 433K, 0.45 dtk. Baseline klasik yang kuat.

Ketiganya sudah siap di `~/workspace/sr-app/models/` dan bisa langsung dipakai dengan script di `cnn_sr_test/`.

Total download: ~5MB (jauh di bawah budget 600MB).

## Sumber
- RFDN: https://arxiv.org/abs/2009.11551 — https://github.com/njulj/RFDN
- RLFN: https://arxiv.org/abs/2205.07514 — https://github.com/gavinljj/rlfn
- SAFMN: https://github.com/sunny2109/SAFMN — https://huggingface.co/Meloo/SAFMN
- SPAN: https://arxiv.org/abs/2311.12770 — https://github.com/hongyuanyu/SPAN
- NTIRE challenge reports: 2022/2023/2024 ESR tracks.
