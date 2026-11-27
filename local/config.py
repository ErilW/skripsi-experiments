"""Konfigurasi tunggal eksperimen skripsi.

Satu tempat untuk semua angka yang dipakai di mana-mana: GT, skala
kalibrasi (mm/px), model final, dan path data. Jangan taruh angka-angka
ini di dalam script lain; import dari sini.
"""
from pathlib import Path

# --- Root repo (folder ini) ---
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
CROPS_DIR = DATA_DIR / "crops"
OUT_DIR = ROOT / "out"

# --- Ground truth (mm). Satu-satunya GT yang dipakai = pin gauge,
# 27 Nov 2026 (ketikan Eril). GT lama (jangka sorong) DILUPAKAN
# (perintah Eril 27 Nov 2026, 19:18 WIB) — jangan dipakai lagi.
GT = {1: 14.23, 2: 15.4, 3: 3.4, 4: 6.4, 5: 13.26, 6: 7.29,
      7: 10.30, 8: 10.87, 9: 5.4, 10: 8.3, 11: 12.3}

# --- Skala kalibrasi (mm per px, domain gambar asli) ---
# Webcam 4 resolusi + 3 HP. Dihitung dari pola papan catur.
MM_PER_PX = {"4K": 0.10103, "2K": 0.15189, "1080": 0.20175, "720": 0.30400,
             "X7": 0.12087, "X3": 0.05618, "IP17": 0.06729}

# --- Model final (keputusan Eril 26 Nov 2026) ---
# Satu wakil terbaik per keluarga + RAW + Bicubic. Scope = komparasi
# pretrained, tanpa fine-tuning.
MODELS = ["RAW", "BICUBIC", "EDSR", "HAT", "Real-ESRGAN"]

# Bobot yang dipakai (file di data/models/). Real-ESRGAN yang jalan =
# RealESRNet_x4plus.pth (stage-1, L1 saja, BUKAN hasil fine-tune GAN).
WEIGHTS = {
    "EDSR": "edsr/pytorch_model.bin",
    "HAT": "HAT_SRx4_ImageNet-pretrain.pth",
    "Real-ESRGAN": "RealESRNet_x4plus.pth",
}

# Skala yang diuji. 4x = langsung. 8x = 2x lalu 4x, 16x = 4x lalu 4x
# (cascade, sesuai ablasi). 2x/3x lokal = x4 lalu bicubic ke target
# (pendekatan; run Kaggle pakai bobot native x2/x3).
SCALES = [2, 3, 4, 8, 16]

# Varian MIC yang dipakai untuk angka utama.
MIC_VARIANT = "app_MIC"
