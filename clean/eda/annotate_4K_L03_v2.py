#!/usr/bin/env python3
"""Anotasi v2 (KOREKSI Eril 28 Nov 09:28, mengikat): SATU foto saja, TANPA rata-rata.

Foto: WEBCAM_4K, L03, foto 001046. Nilai yang dianotasi = nilai foto ini sendiri:
  GT          3,40 mm
  RAW         3,5299 mm (galat +0,13) — diukur langsung dari crop ini (MIC app)
  Bicubic x4  3,4673 mm (galat +0,07) — diukur langsung dari crop ini (MIC app)
HAT M x4 TIDAK digambar: nilai per foto HAT tidak ada di VM (yang ada cuma
rata-rata 4 foto dari tabel Eril); lingkaran HAT butuh baris scores per foto
dari PC Eril. Bicubic digambar sebagai pembanding upscale per foto, dilabel
jujur sebagai Bicubic, BUKAN SR.

Repeatability (dihitung TERPISAH, bukan rata-rata): 4 nilai per foto L03 4K
+ SD (ddof=1) + rentang, untuk RAW dan Bicubic x4.
"""
import cv2
import statistics
import sys
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/hatch/workspace/skripsi-clean")
from src.mic import measure_hole_mic

MM_PER_PX = 0.10103  # webcam_4K
GT_MM = 3.40
FOTO = "001046"
SCALE = 5

CROP_DIR = "/home/hatch/workspace/skripsi-clean/data/plat/webcam_4K"
OUT = "/home/hatch/workspace/your_files/anotasi_4K_L03_foto001046_v2.png"

# Nilai per foto (diukur langsung, MIC app). Bicubic: MIC di crop 4x lalu /4.
vals = {}
for f in ["001046", "001057", "001104", "001110"]:
    im = cv2.imread(f"{CROP_DIR}/4K_{f}_L03.png")
    raw = measure_hole_mic(im)["diameter_px"] * MM_PER_PX
    up = cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    bic = measure_hole_mic(up)["diameter_px"] * MM_PER_PX / 4
    vals[f] = (raw, bic)
    print(f, "RAW %.4f (err %+.4f) | BICx4 %.4f (err %+.4f)"
          % (raw, raw - GT_MM, bic, bic - GT_MM))

raws = [v[0] for v in vals.values()]
bics = [v[1] for v in vals.values()]
rep = {
    "RAW": (statistics.stdev(raws), max(raws) - min(raws),
            sum(1 for v in raws if abs(v - GT_MM) <= 0.05)),
    "BICx4": (statistics.stdev(bics), max(bics) - min(bics),
              sum(1 for v in bics if abs(v - GT_MM) <= 0.05)),
}
print("repeatability RAW  SD %.4f range %.4f lolos %d/4" % rep["RAW"])
print("repeatability BICx4 SD %.4f range %.4f lolos %d/4" % rep["BICx4"])

# Gambar: crop foto 001046 + lingkaran GT / RAW foto ini / BICx4 foto ini.
im = cv2.imread(f"{CROP_DIR}/4K_{FOTO}_L03.png")
r = measure_hole_mic(im)
cx, cy = r["center_x"], r["center_y"]
raw_mm, bic_mm = vals[FOTO]

def d_px(d_mm):
    return d_mm / MM_PER_PX

circles = [
    ("GT", GT_MM, (0, 170, 0)),
    ("RAW foto ini", raw_mm, (220, 40, 40)),
    ("Bicubic x4 foto ini", bic_mm, (30, 110, 220)),
]
h, w = im.shape[:2]
disp = cv2.resize(im, (w * SCALE, h * SCALE), interpolation=cv2.INTER_CUBIC)
disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
img = Image.fromarray(disp)
draw = ImageDraw.Draw(img, "RGBA")
for name, d_mm, color in circles:
    rad = d_px(d_mm) / 2.0 * SCALE
    draw.ellipse([cx * SCALE - rad, cy * SCALE - rad,
                  cx * SCALE + rad, cy * SCALE + rad],
                 outline=color + (255,), width=3)
px, py = cx * SCALE, cy * SCALE
draw.line([px - 8, py, px + 8, py], fill=(255, 255, 255, 255), width=2)
draw.line([px, py - 8, px, py + 8], fill=(255, 255, 255, 255), width=2)
bar_len = int(round(1.0 / MM_PER_PX * SCALE))
bx, by = 20, disp.shape[0] - 30
draw.rectangle([bx, by, bx + bar_len, by + 6], fill=(255, 255, 255, 255))
draw.rectangle([bx, by, bx + bar_len, by + 6], outline=(0, 0, 0, 255), width=1)

def font(sz, bold=True):
    p = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
         else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    try:
        return ImageFont.truetype(p, sz)
    except Exception:
        return ImageFont.load_default()

TITLE_H, BOX_H = 64, 500
canvas = Image.new("RGB", (img.width, TITLE_H + img.height + BOX_H), (245, 245, 245))
canvas.paste(img, (0, TITLE_H))
d = ImageDraw.Draw(canvas)
d.text((16, 8), "WEBCAM 4K  —  L03  —  foto 001046 SAJA", fill=(20, 20, 20), font=font(22))
d.text((16, 36), "1 foto, 1 plat  —  tanpa rata-rata", fill=(20, 20, 20), font=font(20))
d.text((bx + bar_len + 10, TITLE_H + disp.shape[0] - 34), "1 mm",
       fill=(255, 255, 255), font=font(18), stroke_width=2, stroke_fill=(0, 0, 0))

y = TITLE_H + img.height + 16
rows = [
    ("GT", "3,40 mm", "", (0, 170, 0)),
    ("RAW foto ini", "3,53 mm   galat +0,13", "GAGAL  (> 0,05 mm)", (220, 40, 40)),
    ("Bicubic x4 foto ini", "3,47 mm   galat +0,07", "GAGAL  (> 0,05 mm)", (30, 110, 220)),
]
for name, val, status, color in rows:
    d.ellipse([16, y + 4, 34, y + 22], fill=color)
    d.text((44, y), f"{name}   {val}", fill=(20, 20, 20), font=font(20))
    y += 30
    if status:
        d.text((44, y), status, fill=color, font=font(19))
        y += 27
y += 10
d.text((16, y), "REPEATABILITY — 4 foto, 1 plat (terpisah):",
       fill=(20, 20, 20), font=font(19))
y += 28
d.text((16, y), "RAW per foto (mm):", fill=(20, 20, 20), font=font(18))
y += 26
d.text((16, y), "001046  3,53      001057  3,45  (lolos)",
       fill=(90, 90, 90), font=font(18))
y += 24
d.text((16, y), "001104  3,46      001110  3,53",
       fill=(90, 90, 90), font=font(18))
y += 24
d.text((16, y), "SD 0,044 mm   rentang 0,084 mm   lolos 1/4 foto",
       fill=(220, 40, 40), font=font(18))
y += 30
d.text((16, y), "Bicubic x4 per foto (mm):", fill=(20, 20, 20), font=font(18))
y += 26
d.text((16, y), "001046  3,47      001057  3,46",
       fill=(90, 90, 90), font=font(18))
y += 24
d.text((16, y), "001104  3,47      001110  3,49",
       fill=(90, 90, 90), font=font(18))
y += 24
d.text((16, y), "SD 0,014 mm   rentang 0,034 mm   lolos 0/4 foto",
       fill=(30, 110, 220), font=font(18))
y += 34
for t in ("SD dihitung dari 4 foto (ddof=1); bukan rata-rata.",
          "HAT M x4 per foto tidak ada di VM — butuh baris scores",
          "dari PC lu untuk digambar per foto.",
          "Orientasi foto 001046 tidak tercatat di file."):
    d.text((16, y), t, fill=(90, 90, 90), font=font(15))
    y += 22

canvas.save(OUT)
print("saved:", OUT, canvas.size)
