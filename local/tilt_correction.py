"""Koreksi tilt per lubang: faktor linear skala mm/px.

Tilt kamera membuat skala mm/px berubah menurut posisi di citra.
Koreksi ini menilai mm/px di pusat tiap lubang dengan faktor linear:

    f = 1 + GX * (x / W - 0.5) + GY * (y / H - 0.5)
    mm_per_px_lubang = mm_per_px_tengah * f

GX, GY adalah gradien skala relatif dari papan kalibrasi yang difoto
pada posisi yang sama dengan plat. Ini aproksimasi orde-1 homografi
untuk tilt kecil; prinsip koreksi tilt homografi: Wang et al. 2025,
Sensors 25, 1891 (DOI 10.3390/s25061891).

Keputusan pemakaian per posisi, dari hasil tilt posisi itu sendiri:
- Tilt kuat (6L, GX -0.125): koreksi membantu, foto 11/11 dari 0 jadi 84.
- Tilt lemah (10L, GX -0.058): koreksi merugikan, 230 jadi 188, jangan dipakai.
Gradien tidak boleh dipinjam dari posisi lain; papan harus difoto
pada posisi yang sama dengan plat.
"""


def tilt_factor(x, y, width, height, gx, gy):
    """Faktor skala relatif di titik (x, y) citra selebar width, setinggi height."""
    return 1.0 + gx * (x / width - 0.5) + gy * (y / height - 0.5)


def mm_per_px_at_hole(cx, cy, width, height, mm_per_px_center, gx, gy):
    """mm/px di pusat lubang (cx, cy), dikoreksi tilt."""
    return mm_per_px_center * tilt_factor(cx, cy, width, height, gx, gy)


def diameter_mm(diameter_px, cx, cy, width, height, mm_per_px_center, gx, gy):
    """Diameter lubang dalam mm dengan koreksi tilt per lubang."""
    return diameter_px * mm_per_px_at_hole(
        cx, cy, width, height, mm_per_px_center, gx, gy
    )
