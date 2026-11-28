#!/usr/bin/env python3
"""Anotasi 1 crop 4K (L03, foto 001046): lingkaran GT vs RAW vs HAT M x4.

Nilai yang dianotasi = rata-rata 4 foto 4K dari tabel summarize_per_setting.py
(Eril, 28 Nov 2026, app_MIC, GT penggaris):
  GT          3,40 mm
  RAW         mean_err +0,0924 -> 3,4924 mm (MAE 0,0924, GAGAL > 0,05)
  HAT M x4    mean_err +0,0483 -> 3,4483 mm (MAE 0,0483, LOLOS <= 0,05)
Gambar = crop asli foto 001046, diperbesar 5x untuk tampilan.
Lingkaran digambar sepusat di pusat MIC foto ini (diukur langsung).
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MM_PER_PX = 0.10103  # webcam_4K
GT_MM = 3.40
RAW_MM = GT_MM + 0.0924
HAT_MM = GT_MM + 0.0483
SCALE = 5  # perbesaran tampilan

CROP = "/home/hatch/workspace/skripsi-clean/data/plat/webcam_4K/4K_001046_L03.png"
OUT = "/home/hatch/workspace/your_files/anotasi_4K_L03_RAW_vs_HAT.png"

import sys
sys.path.insert(0, "/home/hatch/workspace/skripsi-clean")
from src.mic import measure_hole_mic

im = cv2.imread(CROP)
r = measure_hole_mic(im)
cx, cy = r["center_x"], r["center_y"]
print("crop:", im.shape, "MIC center:", (round(cx, 2), round(cy, 2)),
      "foto ini RAW d_mm:", round(r["diameter_px"] * MM_PER_PX, 4))

# Diameter lingkaran dalam px asli.
def d_px(d_mm):
    return d_mm / MM_PER_PX

circles = [
    ("GT", GT_MM, (0, 170, 0), 3),
    ("RAW", RAW_MM, (220, 40, 40), 3),
    ("HAT M x4", HAT_MM, (30, 110, 220), 3),
]

# Perbesar crop untuk tampilan.
h, w = im.shape[:2]
disp = cv2.resize(im, (w * SCALE, h * SCALE), interpolation=cv2.INTER_CUBIC)
disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
img = Image.fromarray(disp)
draw = ImageDraw.Draw(img, "RGBA")

# Lingkaran sepusat (radius tampilan = r_px * SCALE).
for name, d_mm, color, lw in circles:
    rad = d_px(d_mm) / 2.0 * SCALE
    x0, y0 = cx * SCALE - rad, cy * SCALE - rad
    x1, y1 = cx * SCALE + rad, cy * SCALE + rad
    draw.ellipse([x0, y0, x1, y1], outline=color + (255,), width=lw)
# Pusat (tanda +).
px, py = cx * SCALE, cy * SCALE
draw.line([px - 8, py, px + 8, py], fill=(255, 255, 255, 255), width=2)
draw.line([px, py - 8, px, py + 8], fill=(255, 255, 255, 255), width=2)

# Scale bar 1 mm = 1/MM_PER_PX px asli = *SCALE px tampilan.
bar_len = int(round(1.0 / MM_PER_PX * SCALE))
bx, by = 20, disp.shape[0] - 30
draw.rectangle([bx, by, bx + bar_len, by + 6], fill=(255, 255, 255, 255))
draw.rectangle([bx, by, bx + bar_len, by + 6], outline=(0, 0, 0, 255), width=1)

# Kanvas akhir: judul di atas, kotak nilai di bawah.
def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            continue
    return ImageFont.load_default()

TITLE_H, BOX_H = 64, 300
W = img.width
canvas = Image.new("RGB", (W, TITLE_H + img.height + BOX_H), (245, 245, 245))
canvas.paste(img, (0, TITLE_H))
d = ImageDraw.Draw(canvas)
d.text((16, 8), "WEBCAM 4K  —  L03  —  RAW vs HAT M x4",
       fill=(20, 20, 20), font=font(22))
d.text((16, 36), "GT 3,40 mm",
       fill=(20, 20, 20), font=font(20))
d.text((bx + bar_len + 10, TITLE_H + disp.shape[0] - 34), "1 mm",
       fill=(255, 255, 255), font=font(18),
       stroke_width=2, stroke_fill=(0, 0, 0))

y = TITLE_H + img.height + 16
lines = [
    ("GT", "3,40 mm", "—", (0, 170, 0)),
    ("RAW", "3,49 mm   galat +0,09", "GAGAL  (> 0,05 mm)", (220, 40, 40)),
    ("HAT M x4", "3,45 mm   galat +0,05", "LOLOS  (≤ 0,05 mm)", (30, 110, 220)),
]
for name, val, status, color in lines:
    d.ellipse([16, y + 4, 34, y + 22], fill=color)
    d.text((44, y), f"{name:9s} {val}", fill=(20, 20, 20), font=font(21))
    y += 30
    if status != "—":
        d.text((44, y), status, fill=color, font=font(20))
        y += 28
    else:
        y += 2
y += 6
for t in ("Nilai = rata-rata 4 foto 4K (n=4), app_MIC, GT penggaris.",
          "Gambar = crop L03 foto 001046, diperbesar 5x.",
          "Foto ini sendiri: RAW MIC 3,53 mm (galat +0,13)."):
    d.text((16, y), t, fill=(90, 90, 90), font=font(15))
    y += 24

canvas.save(OUT)
print("saved:", OUT, canvas.size)
