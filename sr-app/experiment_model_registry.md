# Experiment Model Registry — SR ×4

**Tanggal:** 2026-10-07
**Tujuan:** satu daftar konsolidasi semua kandidat model untuk eksperimen perbandingan SR utama (pengukuran diameter lubang sheet metal) — lokasi weights, status verifikasi, hardware, waktu inference, dan resep run.
**Status eksperimen:** BLOCKED sampai kalibrasi fisik (single-pose H) tervalidasi. File ini = inventaris + resep, BUKAN eksekusi.

## 1. Tabel treatment (9 kandidat)

Model diurut: baseline klasik → CNN full → lightweight CNN → transformer → SSM.

| # | Model | Keluarga | Params | File weights | Ukuran | sha256 (16 hex) | Status verifikasi | Hardware | Inference (ref) | Arsitektur |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Bicubic ×4 | klasik | — | — | — | — | selalu tersedia | CPU | instan | PIL/OpenCV |
| 2 | EDSR ×4 (16 resblock, 64 feat) | CNN | ~1.5M | `models/edsr/` (HF `EDSRForImageSuperResolution`) | 6.1MB | `7f409f0a3067e8c1` | ✅ strict load + visual | CPU | ~0.9 dtk (Modal CPU, 96×64→384×256) | `sr_models.py` |
| 3 | Real-ESRGAN ×4 (RealESRNet x4plus) | CNN/GAN | 16.7M | `models/RealESRNet_x4plus.pth` | 67MB | `a820b9bde89a874d` | ✅ verified | CPU | ~18 dtk (CPU) | `sr_models.py` |
| 4 | SwinIR lightweight ×4 (SwinIR-S) | Transformer | 4.2M | `models/SwinIR-S_x4.pth` | 17MB | `09fad24e32ae6272` | ✅ verified | CPU | ~7 dtk (CPU) | `vendor/network_swinir.py` |
| 5 | SPSR ×4 | CNN (gradient-guided) | 24.8M | `models/spsr.pth` | 99.5MB | `7a9561579d06f185` | ✅ verified | CPU | ~62 dtk (CPU) | `vendor/spsr_networks.py` |
| 6 | SAFMN ×4 | CNN ringan | 240K | `models/SAFMN_DF2K_x4.pth` | 1.0MB | `fe4f38fd6c1e3692` | ✅ strict load + visual (0.18 dtk) | CPU | 0.18 dtk (Xeon CPU, 100→400) | `cnn_sr_test/safmn_arch.py` |
| 7 | RLFN ×4 | CNN ringan | 544K | `models/rlfn_x4.pth` | 2.2MB | `8c7edb57dfc89048` | ✅ strict load + visual (0.46 dtk) | CPU | 0.46 dtk (Xeon CPU, 100→400) | `cnn_sr_test/rlfn_arch.py` |
| 8 | RFDN ×4 | CNN ringan | 433K | `models/RFDN_AIM_x4.pth` | 1.75MB | `11af8ec8ebd68689` | ✅ strict load + visual (0.45 dtk) | CPU | 0.45 dtk (Xeon CPU, 100→400) | `cnn_sr_test/rfdn_arch.py` |
| 9 | MambaIRv2 light ×4 | SSM | ~1.0M | **tidak lokal** — HF `cguoh/MambaIR` → `MambaIRv2_ckpt/mambairv2_lightSR_x4.pth` | 4.1MB | — | ✅ Kaggle GPU | **GPU-only** (`mamba_ssm` CUDA) | 0.15 dtk (2×Tesla T4, 100→400) | repo `csguoh/MambaIR` |

**Waktu inference #2–5** dari log verifikasi Modal/VPS 2026-10-06. **Waktu #6–8** rata-rata 3 run di Intel Xeon Platinum 8321HC, torch 2.14.1+cpu, test image `cnn_sr_test/input_plat1_hole8.png` (100×100 → 400×400).

## 2. Catatan per model

- **#2 EDSR:** config `models/edsr/config.json` → `EDSRForImageSuperResolution`, n_resblocks=16, n_feats=64, upscale=4. Ini varian EDSR-baseline (bukan EDSR+). Juga dipakai di SRVision Modal.
- **#3 Real-ESRGAN:** file `RealESRNet_x4plus.pth` = generator RRDBNet varian x4plus (bukan discriminator). Di SRVision terdaftar sebagai "Real-ESRGAN".
- **#4 SwinIR-S:** varian lightweight ("S"), bukan SwinIR klasik penuh.
- **#6 SAFMN:** forward resmi mengandung long skip `feats(x) + x` — tanpa ini output rusak (hanya edge). Implementasi standalone di `cnn_sr_test/safmn_arch.py`, diverifikasi dari kode resmi. Paper: ICCV 2023, NTIRE 2023 complexity runner-up. Pretrained dari HF `Meloo/SAFMN` (`SAFMN_DF2K_x4.pth`).
- **#7 RLFN:** kode dari repo `gavinljj/rlfn` (fork aktif). Paper: CVPRW 2022, NTIRE 2022 runtime winner. Pretrained dari GitHub raw `model_zoo/rlfn_x4.pth`.
- **#8 RFDN:** kode dari repo `njulj/RFDN`. Paper: arXiv 2009.11551, AIM 2020 winner. Pretrained dari repo resmi (`trained_model/RFDN_AIM.pth`).
- **#9 MambaIRv2:** paper CVPR 2025 (arXiv 2411.15269). Resep run yang terbukti: notebook `mambair_kaggle_test/kernel7/notebook.ipynb`, metadata `kernel7/kernel-metadata.json`, akun `erilsanjayatif2023` (akun `erilsanjaya` tidak pernah dapat GPU via API — flag GPU selalu di-drop). Build `mamba-ssm` dari source ~55 menit sekali saja (flag `--no-build-isolation` + ninja). Output terverifikasi: `mambair_kaggle_test/mambairv2_x4_output.png` (400×400, valid).
- **MambaIR v1 (disengaja tidak masuk):** lokal ada `models/MambaIR_lightSR4.pth` (3.96MB, byte-identical dengan rilis resmi HF — valid, bukan corrupt) tapi kalah dari v2 di semua metrik (+0.07 dB Urban100 ×4, 43% lebih sedikit params). Hanya relevan kalau butuh ablation v1-vs-v2.

## 3. Kandidat yang dievaluasi tapi TIDAK masuk

| Model | Alasan |
|---|---|
| SPAN (CVPRW 2024, NTIRE 2024 winner) | kandidat terkuat di kertas, tapi weights resmi cuma via Google Drive bundle >900MB — download di-cancel (budget 600MB), tidak ada mirror reliable |
| IMDN | weights cuma via Google Drive/Baidu; lebih tua & lebih besar dari kandidat yang sudah teruji |
| ShuffleMixer | repo GitHub tidak ditemukan (404); tidak ada sumber weights reliable |
| PAN | ECCV 2020, kalah baru dari kandidat lain; tidak diprioritaskan |

## 4. Catatan untuk eksperimen utama

1. **Semua model bisa jalan di CPU kecuali MambaIRv2** (butuh GPU + install `mamba-ssm` ~1 jam sekali). Urutan run yang hemat: #1–8 lokal dulu, #9 via Kaggle GPU belakangan.
2. **Format input konsisten:** RGB, output tepat ×4 via pixel-shuffle (kecuali Bicubic). Pengukuran diameter pakai pipeline v2 frozen (scale-aware max-gradient estimator) — `~/workspace/user/drive_besar_v3/work/pipeline_v2_frozen/PIPELINE_V2_SPEC.md`.
3. **GT-disconnected:** GT tidak boleh masuk kalibrasi/scale/measurement — hanya untuk perbandingan akhir (`compare_with_gt`), sesuai spec yang dimandatkan user.
4. **Situsi skripsi:** paper tiap model tercantum di `cnn_sr_survey.md` §Sumber dan `mambair_v1_vs_v2.md` §1; angka PSNR Urban100 di tabel survey adalah klaim paper (perlu verifikasi dari paper asli sebelum dikutip).

## 5. Referensi file

- Survey CNN: `cnn_sr_survey.md` (+ detail per model di `cnn_sr_test/`)
- MambaIR v1-vs-v2: `mambair_v1_vs_v2.md`
- Laporan uji GPU: `mambair_kaggle_test/REPORT.md` (+ notebook final `mambair_kaggle_test/kernel7/`)
- Bukti visual: `cnn_sr_test/compare_edge_crop.png`, `mambair_kaggle_test/mambairv2_side_by_side.png`
