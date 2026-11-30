"""Pengukuran MIC (Maximum Inscribed Circle).

MIC = lingkaran terbesar yang muat seluruhnya di dalam siluet lubang:
ukuran fungsional lubang (pin terbesar yang lolos). Dihitung dari
siluet tersegmentasi penuh, bukan dari titik tepi: distance transform
siluet memuncak di pusat MIC, nilai puncaknya = radius MIC.

Aturan penting (terverifikasi): distance transform HARUS pakai
DIST_MASK_PRECISE (Euclidean eksak). Chamfer 5x5 default meremehkan
jarak ~1,3% = MIC mengecil sistematis ~0,1 mm pada skala lubang.
"""
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

try:  # dipakai sebagai src.mic (package) ...
    from .scale_params import mic_kernel_params
except ImportError:  # ... atau sebagai modul top-level mic (src/ di sys.path)
    from scale_params import mic_kernel_params


def maximum_inscribed_circle(mask):
    """MIC dari mask biner. Kembalikan (cx, cy, radius_px) atau None."""
    if mask is None or mask.size == 0 or not np.any(mask):
        return None
    binary = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if max_val <= 0:
        return None
    cx, cy = float(max_loc[0]), float(max_loc[1])
    radius = float(max_val)

    # Perhalusan parabola puncak di kedua sumbu.
    h, w = dist.shape
    ix, iy = int(max_loc[0]), int(max_loc[1])

    def _peak_offset(fm, f0, fp):
        denom = fm - 2.0 * f0 + fp
        if denom >= 0:
            return 0.0, f0
        offset = 0.5 * (fm - fp) / denom
        offset = float(np.clip(offset, -1.0, 1.0))
        peak = f0 - 0.25 * (fm - fp) * offset
        return offset, float(peak)

    dx = dy = 0.0
    peak_x = peak_y = radius
    if 0 < ix < w - 1:
        dx, peak_x = _peak_offset(float(dist[iy, ix - 1]), radius,
                                  float(dist[iy, ix + 1]))
    if 0 < iy < h - 1:
        dy, peak_y = _peak_offset(float(dist[iy - 1, ix]), radius,
                                  float(dist[iy + 1, ix]))
    radius = 0.5 * (peak_x + peak_y)
    return cx + dx, cy + dy, radius


def segment_hole_mask(gray_roi, scale=1.0):
    """Segmentasi siluet lubang di dalam satu ROI.

    Backlight: plat gelap, lubang terang. Otsu memisah keduanya;
    komponen terdekat pusat ROI = lubang target.
    Kembalikan mask uint8 terisi, atau None.

    Args:
        gray_roi: crop grayscale.
        scale: faktor upscale gambar ini vs RAW (1.0 RAW, 2/3/4 SR/Bicubic).
            Kernel blur/close dan ambang luas di-scale dengan faktor ini
            (audit pasca-SR 30 Nov 2026: kernel tetap 5 px pada gambar 4x
            mengecilkan mask dan MIC ~0,25 mm). scale=1.0 = perilaku lama.
    """
    kp = mic_kernel_params(scale)
    blur = cv2.GaussianBlur(gray_roi, (kp["blur_k"], kp["blur_k"]), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (kp["close_k"], kp["close_k"])),
    )
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return None
    centre = np.array([w / 2.0, h / 2.0])
    best_label, best_dist = None, None
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < kp["min_area"]:
            continue
        d = float(np.hypot(*(centroids[label] - centre)))
        if best_dist is None or d < best_dist:
            best_label, best_dist = label, d
    if best_label is None:
        return None
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def measure_hole_mic(image, roi=None, scale=1.0):
    """Ukur diameter MIC satu lubang.

    Args:
        image: frame penuh (BGR atau grayscale).
        roi: (x, y, w, h) di sekitar lubang, atau None = seluruh frame.
        scale: faktor upscale gambar ini vs RAW (1.0 RAW, 2/3/4 SR/Bicubic).
            Diteruskan ke segment_hole_mask agar kernel di-scale.
            Diameter yang dikembalikan tetap dalam px domain gambar ini;
            pemanggil mengonversi: d_mm = d_px / scale * mm_per_px.

    Returns:
        dict center_x, center_y, radius_px, diameter_px;
        atau {"error": ...} bila gagal.
    """
    if roi is not None:
        rx, ry, rw, rh = (int(v) for v in roi)
        if rw <= 0 or rh <= 0:
            return {"error": "Invalid ROI dimensions."}
        crop = image[ry:ry + rh, rx:rx + rw]
    else:
        rx, ry = 0, 0
        crop = image
    if crop.size == 0:
        return {"error": "Empty ROI."}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = segment_hole_mask(gray, scale=scale)
    if mask is None:
        return {"error": "Hole silhouette not found in ROI."}
    result = maximum_inscribed_circle(mask)
    if result is None:
        return {"error": "MIC computation failed (empty silhouette)."}
    cx, cy, radius = result
    return {
        "center_x": float(rx + cx),
        "center_y": float(ry + cy),
        "radius_px": float(radius),
        "diameter_px": float(2.0 * radius),
    }
