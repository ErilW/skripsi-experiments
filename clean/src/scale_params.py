"""Parameter pengukuran yang bergantung pada skala gambar (scale-aware).

Latar belakang (audit pasca-SR, 30 Nov 2026): semua kernel morfologi/blur
dan ambang luas di pipeline ukur memakai nilai TETAP (blur 5, close 5,
min-area 30, medianBlur 5) yang benar hanya untuk gambar RAW (skala 1x).
Begitu gambar di-upscale 4x (SR/Bicubic), kernel yang tetap 5 px itu
secara efektif 4x lebih kecil dalam skala asli, sehingga mask mengecil
dan diameter MIC terukur ~0,25 mm lebih kecil (IP17) — geseran sistematis
yang sempat dikira cacat SR. Perbaikan: scale SEMUA parameter spasial
dengan faktor upscale.

Aturan scale (terverifikasi FASE 5, 30 Nov 2026):
- Kernel (blur, close, medianBlur): k_scaled = round(base_k * scale),
  dibulatkan ke bilangan GANJIL terdekat ke atas (kernel OpenCV harus ganjil).
  base 5: scale 1 -> 5, 2 -> 11, 3 -> 15, 4 -> 21.
- Ambang luas (min-area): area_scaled = base_area * scale^2
  (luas tumbuh kuadrat terhadap skala). base 30: 1 -> 30, 2 -> 120,
  3 -> 270, 4 -> 480.
- Yang TIDAK di-scale (scale-invariant, terbukti FASE 5):
  threshold Otsu (intensitas), distance transform PRECISE (Euclidean eksak),
  kalibrasi mm/px (ditangani terpisah oleh pemanggil: d_mm = d_px/scale*mm_px).

Pakai helper ini di SEMUA tempat yang memakai kernel/ambang di atas,
jangan tulis angka 5/21/30/480 secara hardcode di tempat lain.
"""
import math


def odd_kernel(base_k, scale):
    """Kernel (ganjil) yang di-scale. base_k=5, scale=4 -> 21."""
    k = int(round(float(base_k) * float(scale)))
    if k % 2 == 0:
        k += 1
    return max(k, 1)


def scaled_area(base_area, scale):
    """Ambang luas yang di-scale (kuadrat). base 30, scale=4 -> 480."""
    return float(base_area) * float(scale) * float(scale)


def mic_kernel_params(scale):
    """Parameter MIC (mic.py) untuk satu skala gambar.

    scale = faktor upscale gambar vs RAW (1.0 RAW, 2/3/4 SR/Bicubic).
    Kembalikan dict blur_k, close_k, min_area.
    scale=1.0 menghasilkan nilai lama persis (5, 5, 30) — backward compatible.
    """
    s = float(scale)
    return {
        "blur_k": odd_kernel(5, s),
        "close_k": odd_kernel(5, s),
        "min_area": scaled_area(30, s),
    }


def battery_kernel_params(scale):
    """Parameter battery (battery.py) untuk satu skala gambar.

    blur_k untuk GaussianBlur di segment_crop/canny_points,
    median_k untuk medianBlur di HOUGH.
    """
    s = float(scale)
    return {
        "blur_k": odd_kernel(5, s),
        "median_k": odd_kernel(5, s),
    }
