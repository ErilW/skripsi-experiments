"""Upscale SR untuk satu crop / satu folder crop — versi clean.

Skala HANYA 2/3/4, bobot NATIVE per skala (bukan x4 lalu downscale).
8x/16x DILARANG (perintah Eril 27 Nov 2026, 21:04 WIB).
Bicubic dan RAW tidak butuh model (cv2 / tanpa ubah).

PENTING (gotcha terverifikasi): JANGAN jalankan SR di atas crop yang
sudah di-upscale (OOM di mesin kecil) — selalu dari crop native.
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
def _model_forward(net, dev, bgr):
    t = _to_tensor(bgr).to(dev)
    out = net(t)
    return _to_bgr(out)


def upscale(bgr, model_name, scale, tier="", net=None, dev=None):
    """Upscale satu gambar BGR ke `scale` kali ukuran (bobot native).

    Args:
        bgr: gambar input (BGR uint8), crop NATIVE (bukan hasil upscale).
        model_name: RAW / BICUBIC / EDSR / HAT / Real-ESRGAN / VapSR.
        scale: 2, 3, atau 4 (1 untuk RAW).
        tier: baseline/full (EDSR), S/M/L (HAT), "" (lainnya).
        net, dev: model yang sudah dimuat; bila None, dimuat di sini.

    Returns:
        Gambar BGR hasil upscale.
    """
    if model_name == "RAW":
        if scale != 1:
            raise ValueError("RAW tidak di-upscale (scale harus 1)")
        return bgr.copy()
    if scale not in (2, 3, 4):
        raise ValueError(f"Skala tidak didukung: {scale} (hanya 2/3/4)")
    if model_name == "BICUBIC":
        return _bicubic_resize(bgr, scale)
    if net is None:
        net, dev = models.load_model(model_name, tier, scale)
    return _model_forward(net, dev, bgr)


def upscale_folder(input_dir, output_dir, model_name, scale, tier=""):
    """Upscale semua PNG/JPG di input_dir ke output_dir.

    Nama file dipertahankan. File yang sudah ada di output dilewati.
    Mengembalikan (n_ok, n_error, [error...]).
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in input_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    net = dev = None
    if model_name not in ("RAW", "BICUBIC"):
        net, dev = models.load_model(model_name, tier, scale)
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
            out = upscale(img, model_name, scale, tier, net, dev)
        except Exception as e:  # noqa: BLE001 - catat lalu lanjut
            errors.append(f"{src.name}: {e}")
            continue
        cv2.imwrite(str(dst), out)
        ok += 1
        if (i + 1) % 50 == 0:
            print(f"  {model_name} {tier} x{scale}: {i + 1}/{len(files)}",
                  flush=True)
    return ok, len(errors), errors
