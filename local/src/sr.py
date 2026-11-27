"""Upscale SR untuk satu crop / satu folder crop.

Model x4 (EDSR, HAT, Real-ESRGAN). Skala:
- 4x: langsung.
- 2x / 3x: x4 lalu bicubic ke target (pendekatan lokal; run Kaggle
  memakai bobot native x2/x3).
- 8x: x4 lalu x4 lagi, lalu bicubic ke 8x (cascade; ablasi: 2x lalu 4x).
- 16x: x4 lalu x4 lagi (cascade; ablasi: 4x lalu 4x).
Bicubic dan RAW tidak butuh model (cv2 / tanpa ubah).
"""
from pathlib import Path

import cv2
import numpy as np
import torch

import config
from src import models


def _to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    return t.permute(2, 0, 1).unsqueeze(0)


def _to_bgr(t):
    arr = t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    arr = (arr * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _bicubic_resize(bgr, fx, fy=None):
    fy = fx if fy is None else fy
    h, w = bgr.shape[:2]
    return cv2.resize(bgr, (round(w * fx), round(h * fy)),
                      interpolation=cv2.INTER_CUBIC)


@torch.no_grad()
def _model_x4(net, dev, bgr):
    t = _to_tensor(bgr).to(dev)
    out = net(t)
    return _to_bgr(out)


def upscale(bgr, model_name, scale, net=None, dev=None):
    """Upscale satu gambar BGR ke `scale` kali ukuran.

    Args:
        bgr: gambar input (BGR uint8).
        model_name: RAW / BICUBIC / EDSR / HAT / Real-ESRGAN.
        scale: 2, 3, 4, 8, atau 16.
        net, dev: model yang sudah dimuat (untuk EDSR/HAT/Real-ESRGAN);
            bila None, dimuat dari config di sini.

    Returns:
        Gambar BGR hasil upscale.
    """
    if scale not in (2, 3, 4, 8, 16):
        raise ValueError(f"Skala tidak didukung: {scale}")
    if model_name == "RAW":
        return bgr.copy()
    if model_name == "BICUBIC":
        return _bicubic_resize(bgr, scale)

    if net is None:
        net, dev = models.load_model(model_name)
    if scale == 4:
        return _model_x4(net, dev, bgr)
    if scale in (2, 3):
        # x4 lalu turun ke target (pendekatan lokal, lihat docstring).
        out4 = _model_x4(net, dev, bgr)
        return _bicubic_resize(out4, scale / 4.0)
    if scale == 8:
        out16 = _model_x4(net, dev, _model_x4(net, dev, bgr))
        return _bicubic_resize(out16, 0.5)
    # scale == 16: x4 lalu x4 lagi.
    return _model_x4(net, dev, _model_x4(net, dev, bgr))


def upscale_folder(input_dir, output_dir, model_name, scale):
    """Upscale semua PNG/JPG di input_dir ke output_dir.

    Nama file dipertahankan. Mengembalikan (n_ok, n_error, [error...]).
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in input_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    net = dev = None
    if model_name not in ("RAW", "BICUBIC"):
        net, dev = models.load_model(model_name)
    ok, errors = 0, []
    for i, src in enumerate(files):
        dst = output_dir / src.name
        if dst.exists():
            ok += 1
            continue
        img = cv2.imread(str(src))
        if img is None:
            errors.append(f"{src.name}: tidak bisa dibaca")
            continue
        try:
            out = upscale(img, model_name, scale, net, dev)
        except Exception as e:  # noqa: BLE001 - catat lalu lanjut
            errors.append(f"{src.name}: {e}")
            continue
        cv2.imwrite(str(dst), out)
        ok += 1
        if (i + 1) % 50 == 0:
            print(f"  {model_name} x{scale}: {i + 1}/{len(files)}", flush=True)
    return ok, len(errors), errors
