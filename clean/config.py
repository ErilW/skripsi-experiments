"""Konfigurasi tunggal eksperimen skripsi (versi clean).

Satu tempat untuk semua angka dan semua link download: GT, skala
kalibrasi (mm/px), model/tier/skala, dan path data. Jangan taruh
angka-angka ini di dalam script lain; import dari sini.

ATURAN LINK (keputusan Eril 27 Nov 2026):
- Link yang TERVERIFIKASI = sudah dibuka/dicek sumbernya (halaman resmi,
  file list, atau SHA-256 cocok). Boleh dipakai fetch_data.py.
- Link TIDAK TERVERIFIKASI = nama file/folder diketahui tapi ID file
  atau SHA belum bisa dicek. JANGAN dipakai diam-diam; fetch_data.py
  menolak mengunduhnya dan mencetak cara manual.
- JANGAN taruh token/kunci apa pun di file ini.
"""
from pathlib import Path

# --- Root repo (folder ini) ---
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
PLAT_DIR = DATA_DIR / "plat"
CALIBS_DIR = DATA_DIR / "calibs"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"
GT_FILE = DATA_DIR / "gt_new.txt"

# --- Ground truth (mm). Satu-satunya GT yang dipakai = penggaris,
# KOREKSI Eril 28 Nov 2026: GT dari penggaris, BUKAN pin gauge.
# 27 Nov 2026 (ketikan Eril). GT lama (jangka sorong) DILUPAKAN
# (perintah Eril 27 Nov 2026, 19:18 WIB) — jangan dipakai lagi.
# Angka di sini HARUS sama dengan data/gt_new.txt (dicek fetch_data.py).
GT = {1: 14.23, 2: 15.4, 3: 3.4, 4: 6.4, 5: 13.26, 6: 7.29,
      7: 10.30, 8: 10.87, 9: 5.4, 10: 8.3, 11: 12.3}

# --- Skala kalibrasi (mm per px, domain gambar asli) ---
# Webcam 4 resolusi + 3 HP. Dihitung dari pola papan catur.
# Angka di sini HARUS sama dengan data/calibs/<kamera>.yaml.
MM_PER_PX = {"4K": 0.10103, "2K": 0.15189, "1080": 0.20175, "720": 0.30400,
             "X7": 0.12087, "X3": 0.05618, "IP17": 0.06729}

# Kamera -> folder plat + tag resolusi di nama file crop.
# Nama file crop: <tag>_<foto>_L<nn>.png (tag webcam = resolusi).
CAMERAS = {
    "webcam_4K":   {"tag": "4K",   "calib": "4K",   "n_crops": 44},
    "webcam_2K":   {"tag": "2K",   "calib": "2K",   "n_crops": 44},
    "webcam_1080": {"tag": "1080", "calib": "1080", "n_crops": 44},
    "webcam_720":  {"tag": "720",  "calib": "720",  "n_crops": 44},
    "X7":          {"tag": "X7",   "calib": "X7",   "n_crops": 44},
    "X3":          {"tag": "X3",   "calib": "X3",   "n_crops": 22},
    "IP17":        {"tag": "IP17", "calib": "IP17", "n_crops": 44},
}
N_CROPS_TOTAL = 286

# --- Model final (keputusan Eril 26 Nov 2026) ---
# Satu wakil terbaik per keluarga + RAW + Bicubic. Scope = komparasi
# pretrained, tanpa fine-tuning.
# KOREKSI 30 Nov 2026 (keputusan Eril 17:15 WIB): VapSR (CNN
# PSNR-oriented, penjaga tepi) MENGGANTI EDSR sebagai wakil CNN.
# HAT dan Real-ESRGAN TIDAK diganti; hasil EDSR lama TIDAK disentuh.
MODELS = ["RAW", "BICUBIC", "EDSR", "HAT", "Real-ESRGAN", "VapSR"]

# Skala yang diuji. HANYA 2x, 3x, 4x. 8x/16x DILARANG (perintah Eril
# 27 Nov 2026, 21:04 WIB): cascade = double run, tidak benar, butuh
# double model. Semua skala pakai bobot NATIVE (bukan x4 lalu downscale).
SCALES = [2, 3, 4]

# Varian MIC yang dipakai untuk angka utama.
MIC_VARIANT = "app_MIC"

# --- Matriks tier x skala (yang boleh jalan) ---
# tier "" = tidak ada tier (RAW/Bicubic/Real-ESRGAN).
# EDSR baseline = ringan (1,5M), full = berat (43M).
# HAT S = ringan (9,6M), M = medium (20,8M), L = berat (~41M).
# Real-ESRGAN HANYA 4x: stage-1 net (RealESRNet) resmi hanya ada x4
# (model GAN RealESRGAN_x2plus.pth ada, tapi bukan stage-1 net).
TIERS = {
    "EDSR": {"baseline": [2, 3, 4], "full": [2, 3, 4]},
    "HAT": {"S": [4], "M": [4], "L": [4]},
    "Real-ESRGAN": {"": [4]},
    "BICUBIC": {"": [2, 3, 4]},
    "RAW": {"": [1]},
    # VapSR HANYA 4x (bobot resmi X4 saja yang terverifikasi SHA).
    "VapSR": {"": [4]},
}

# --- Link download ---
# Status: "verified" = sumber resmi dicek + (bila ada) SHA-256 cocok.
# "unverified" = belum bisa dicek — fetch_data.py TIDAK mengunduhnya.
LINKS = {
    # --- Bundle data Eril (Drive, sumber utama crop + bobot x4) ---
    # File: skripsi_local_data.zip (152 MB: 286 crop + EDSR-baseline x4
    # + HAT_SRx4.pth + RealESRNet_x4plus.pth).
    # PERINGATAN: file ini TIDAK PUBLIK (hanya owner, dicek 27 Nov 2026).
    # fetch_data.py mencoba gdown; kalau gagal, ikuti cara manual di
    # README (atau Eril ubah sharing jadi "siapa saja yang punya link").
    "drive_bundle": {
        "file_id": "195WGp5Cqt2mExFVjq2jbTccAn-1TMYjL",
        "name": "skripsi_local_data.zip",
        "status": "verified",
        "public": False,
        "note": "Butuh share 'anyone with the link' agar gdown jalan "
                "tanpa login; kalau belum, download manual dari Drive.",
    },
    # --- EDSR baseline (ringan, 1,5M) — HuggingFace asrimanth ---
    # Repo x2/x3/x4 terverifikasi ada (halaman author asrimanth).
    # File pytorch_model.bin mengikuti pola x4 (6,1 MB).
    "edsr_baseline_x2": {
        "url": "https://huggingface.co/asrimanth/edsr-base-x2/resolve/main/pytorch_model.bin",
        "dest": "edsr/baseline_x2/pytorch_model.bin",
        "status": "verified",
    },
    "edsr_baseline_x3": {
        "url": "https://huggingface.co/asrimanth/edsr-base-x3/resolve/main/pytorch_model.bin",
        "dest": "edsr/baseline_x3/pytorch_model.bin",
        "status": "verified",
    },
    "edsr_baseline_x4": {
        "url": "https://huggingface.co/asrimanth/edsr-base-x4/resolve/main/pytorch_model.bin",
        "dest": "edsr/baseline_x4/pytorch_model.bin",
        "status": "verified",
        "size": 6095067,
        "sha256": "7f409f0a3067e8c14a7cc621a0a2899f916a4fdc6af2f32e20bf7afd1b22168a",
    },
    # --- EDSR full (berat, 43M) — server resmi SNU (EDSR-PyTorch) ---
    # URL dari kode resmi src/model/edsr.py (SanghyunSon/EDSR-PyTorch).
    # Format .pt asli EDSR-PyTorch (key berbeda dari HF; loader di
    # src/models.py melakukan remap). PERINGATAN 27 Nov 2026: server
    # cv.snu.ac.kr MENUTUP koneksi tanpa respons saat diuji dari VM ini
    # (2x percobaan per file, semua gagal) — file belum bisa diunduh
    # atau diverifikasi SHA-nya. Status di bawah ini unverified sampai
    # ada yang berhasil mengunduh. Coba lagi dari laptop Eril (jaringan
    # lain) atau pakai bundle Drive bila tersedia.
    "edsr_full_x2": {
        "url": "https://cv.snu.ac.kr/research/EDSR/models/edsr_x2-0edfb8a3.pt",
        "dest": "edsr/full_x2.pt",
        "status": "unverified",
        "note": "URL dari kode resmi EDSR-PyTorch; server SNU menutup koneksi (diuji 27 Nov 2026).",
    },
    "edsr_full_x3": {
        "url": "https://cv.snu.ac.kr/research/EDSR/models/edsr_x3-ea3ef2c6.pt",
        "dest": "edsr/full_x3.pt",
        "status": "unverified",
        "note": "URL dari kode resmi EDSR-PyTorch; server SNU menutup koneksi (diuji 27 Nov 2026).",
    },
    "edsr_full_x4": {
        "url": "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt",
        "dest": "edsr/full_x4.pt",
        "status": "unverified",
        "note": "URL dari kode resmi EDSR-PyTorch; server SNU menutup koneksi (diuji 27 Nov 2026).",
    },
    # --- HAT S (ringan, 9,6M) — Google Drive resmi XPixelGroup ---
    # Link + SHA dari fastforks card.toml (mirror kartu model resmi).
    "hat_S_x4": {
        "url": "https://drive.usercontent.google.com/download?export=download&confirm=t&id=1YvU9PF1XqlP8TVzH7P0bg-YlfP1TKDPC",
        "dest": "HAT-S_SRx4.pth",
        "status": "verified",
        "sha256": "a92f81bd2c0c1aaa371a6e4d6cac69e749fde2e36196885ee47a4a3667542c9a",
        "size": 81089561,
    },
    # --- HAT M (medium, 20,8M) — Google Drive resmi XPixelGroup ---
    # Varian ImageNet-pretrain (yang dipakai re-run/ablasi).
    # Link + SHA dari fastforks card.toml.
    "hat_M_x4_imagenet": {
        "url": "https://drive.usercontent.google.com/download?export=download&confirm=t&id=1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI",
        "dest": "HAT_SRx4_ImageNet-pretrain.pth",
        "status": "verified",
        "sha256": "4ee053c42461187846dc0e93aa5abd34591c0725a8e044a59000e92ee215e833",
        "size": 85137601,
    },
    # HAT M varian DF2K (tanpa ImageNet pretrain) — file lokal yang
    # selama ini dipakai (~/workspace/sr-app/modal_ckpts/HAT_SRx4.pth).
    # PERINGATAN: file lokal ini SHA-nya 02dabea478aa... (BUKAN
    # 4ee053c42461...), jadi BUKAN varian ImageNet-pretrain meski
    # ukurannya sama persis (85137601 byte). Di repo ini namanya tetap
    # HAT_SRx4.pth, jangan diganti jadi ImageNet-pretrain.
    "hat_M_x4_df2k": {
        "url": None,
        "dest": "HAT_SRx4.pth",
        "status": "verified",
        "sha256": "02dabea478aa5902a7170ad89350124e691bd89c91356f24b3267022622dc030",
        "size": 85137601,
        "note": "File lokal (Drive bundle). Bukan ImageNet-pretrain.",
    },
    # --- HAT L (berat) — TIDAK TERVERIFIKASI ---
    # Nama file HAT-L_SRx4_ImageNet-pretrain.pth disebut di beberapa
    # sumber, tapi ID file Drive + SHA belum bisa dicek. Folder resmi:
    # https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0
    # Unduh manual dari folder itu bila perlu.
    "hat_L_x4": {
        "url": None,
        "dest": "HAT-L_SRx4_ImageNet-pretrain.pth",
        "status": "unverified",
        "folder": "https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0",
        "note": "ID file + SHA belum terverifikasi. Jangan dipakai diam-diam.",
    },
    # --- HAT x2/x3 (semua tier) — TIDAK TERVERIFIKASI ---
    # Model x2/x3 HAT ada (HAT-S dilatih dari x2), tapi nama file dan
    # link resmi belum bisa dicek. Cek folder Drive resmi di atas.
    "hat_x2_x3": {
        "url": None,
        "dest": None,
        "status": "unverified",
        "folder": "https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0",
        "note": "Nama file + link belum terverifikasi.",
    },
    # --- Real-ESRGAN (hanya 4x) — GitHub release resmi xinntao ---
    # RealESRNet_x4plus.pth = stage-1 (loss L1 saja), BUKAN hasil
    # fine-tune GAN. Tulis begitu di Bab 3.
    # KOREKSI 27 Nov 2026: file ini ada di release v0.1.1, BUKAN v0.1.0
    # (URL v0.1.0 mengembalikan HTTP 404 — diuji dari VM).
    "realesrgan_x4": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        "dest": "RealESRNet_x4plus.pth",
        "status": "verified",
        "sha256": "a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
        "size": 67040989,
        "note": "SHA terverifikasi (unduhan v0.1.1 cocok dengan file lokal resmi).",
    },
    # Real-ESRGAN x2/x3: stage-1 net (RealESRNet) resmi HANYA ada x4.
    # Model GAN RealESRGAN_x2plus.pth (x2) memang ada di release resmi,
    # tapi itu model GAN hasil fine-tuning, BUKAN stage-1 net — tidak
    # dipakai agar perbandingan konsisten. Jadi Real-ESRGAN di sini
    # HANYA jalan di 4x.
    "realesrgan_x2_x3": {
        "url": None,
        "dest": None,
        "status": "unverified",
        "note": "Stage-1 net (RealESRNet) resmi hanya ada x4. Real-ESRGAN HANYA jalan di 4x.",
    },
    # --- VapSR x4 (pengganti EDSR, keputusan Eril 30 Nov 2026) ---
    # VapSR (Zhou et al. 2022, arXiv:2204.08334): CNN PSNR-oriented
    # penjaga tepi, 342K params. Bobot X4 di root repo resmi GitHub.
    # URL unduhan = file Drive "VapSR_X4.pth" (diunggah 30 Nov 2026,
    # anyone-with-link reader) — dipakai fetch_data.py --weights.
    # SHA terverifikasi 30 Nov 2026: file Drive ini SHA-nya cocok
    # dengan file resmi GitHub (fa6b84a1...8ea0, 2896561 byte).
    # Mirror resmi (bila Drive tidak bisa dijangkau):
    # https://raw.githubusercontent.com/zhoumumu/VapSR/main/VapSR_X4.pth
    "vapsr_x4": {
        "url": "https://drive.google.com/uc?id=1w1LpAmcxpmMjiuoZkSOCY5lgmPwFHp1i&export=download",
        "dest": "VapSR_X4.pth",
        "status": "verified",
        "sha256": "fa6b84a174d8994eaaaa38156c9d751109b27c833bceeeb6018523e4d8a48ea0",
        "size": 2896561,
        "note": "VapSR mengganti EDSR (keputusan Eril 30 Nov 2026). "
                "Hanya x4; bobot x2/x3 tidak dipakai di sini. "
                "Mirror: raw.githubusercontent.com/zhoumumu/VapSR/main/VapSR_X4.pth",
    },
}

# Bobot lokal per (model, tier, skala) — path relatif ke data/models/.
# Kunci: (model, tier, scale) -> nama file.
WEIGHT_FILES = {
    ("EDSR", "baseline", 2): "edsr/baseline_x2/pytorch_model.bin",
    ("EDSR", "baseline", 3): "edsr/baseline_x3/pytorch_model.bin",
    ("EDSR", "baseline", 4): "edsr/baseline_x4/pytorch_model.bin",
    ("EDSR", "full", 2): "edsr/full_x2.pt",
    ("EDSR", "full", 3): "edsr/full_x3.pt",
    ("EDSR", "full", 4): "edsr/full_x4.pt",
    ("HAT", "S", 4): "HAT-S_SRx4.pth",
    ("HAT", "M", 4): "HAT_SRx4_ImageNet-pretrain.pth",
    ("HAT", "L", 4): "HAT-L_SRx4_ImageNet-pretrain.pth",
    ("Real-ESRGAN", "", 4): "RealESRNet_x4plus.pth",
    ("VapSR", "", 4): "VapSR_X4.pth",
}

# Arsitektur HAT per tier (dari paper Chen et al. 2023 + fastforks).
# M = yang dipakai re-run/ablasi (embed 180, depths 6x6, window 16).
HAT_CONFIGS = {
    "S": {"embed_dim": 144, "depths": [6, 6, 6, 6, 6, 6],
          "num_heads": [6, 6, 6, 6, 6, 6], "compress_ratio": 24,
          "squeeze_factor": 24, "window_size": 16, "params_M": 9.6},
    "M": {"embed_dim": 180, "depths": [6, 6, 6, 6, 6, 6],
          "num_heads": [6, 6, 6, 6, 6, 6], "compress_ratio": 3,
          "squeeze_factor": 30, "window_size": 16, "params_M": 20.8},
    "L": {"embed_dim": 180, "depths": [12, 12, 12, 12, 12, 12],
          "num_heads": [6, 6, 6, 6, 6, 6], "compress_ratio": 3,
          "squeeze_factor": 30, "window_size": 16, "params_M": 41.3},
}

# Arsitektur EDSR per tier (dari paper Lim et al. 2017).
EDSR_CONFIGS = {
    "baseline": {"n_resblocks": 16, "n_feats": 64, "res_scale": 1.0,
                 "params_M": 1.5},
    "full": {"n_resblocks": 32, "n_feats": 256, "res_scale": 0.1,
             "params_M": 43.1},
}

# Arsitektur VapSR x4 (dari options/test/VapSR_X4.yml repo resmi
# zhoumumu/VapSR; dipakai load_vapsr() di src/models.py).
# Pengganti EDSR (keputusan Eril 30 Nov 2026). Hanya x4.
VAPSR_CONFIG = {"num_feat": 48, "num_block": 21, "d_atten": 64,
                "params_M": 0.342}
