"""Loader model SR (pretrained, CPU-first) — versi clean.

Model final: EDSR (CNN), HAT (Transformer), Real-ESRGAN (GAN, bobot
RealESRNet_x4plus = stage-1 L1 saja), VapSR (CNN penjaga tepi,
MENGGANTI EDSR — keputusan Eril 30 Nov 2026), + Bicubic + RAW.
Semua loader mengembalikan nn.Module yang menerima tensor [0,1] RGB
dan mengembalikan tensor [0,1] RGB skala NATIVE (2x/3x/4x).
Device: CUDA bila ada, kalau tidak CPU.

ATURAN MUAT:
- Skala HANYA 2/3/4, bobot NATIVE per skala (bukan x4 lalu downscale).
- Bobot dimuat dengan weights_only=True (aman dari pickle).
- EDSR baseline = format HuggingFace asrimanth (key edsr_model.*).
- EDSR full = format resmi SNU EDSR-PyTorch (key head/body/tail);
  loader melakukan remap ke key kelas EDSR di sini.
- HAT S/M/L = config dari config.HAT_CONFIGS; bobot key params_ema.
- Real-ESRGAN HANYA 4x (tidak ada bobot x2/x3 resmi).
- VapSR HANYA 4x (bobot VapSR_X4.pth, key params_ema, config dari
  config.VAPSR_CONFIG; arsitektur di src/vendor/vapsr_arch.py).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _torch_load(path):
    """Muat checkpoint dengan weights_only=True (aman dari pickle)."""
    return torch.load(path, map_location="cpu", weights_only=True)


# ------------------------------------------------------------- RRDBNet ----
# Arsitektur Real-ESRGAN (xinntao), key layout sama dengan rrdbnet.py.
class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                 num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch)
                                    for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_realesrgan(weights_path, scale=4):
    if scale != 4:
        raise ValueError("Real-ESRGAN hanya punya bobot x4 resmi "
                         "(tidak ada x2/x3). Pakai --scale 4.")
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23)
    ckpt = _torch_load(weights_path)
    net.load_state_dict(ckpt["params_ema"], strict=True)
    return net


# ------------------------------------------------------------------ EDSR ---
# Ditulis tangan agar key-nya cocok dengan asrimanth/edsr-base-x4
# (transformers>=5 sudah menghapus EDSR).
class _MeanShift(nn.Conv2d):
    def __init__(self, rgb_range, rgb_mean, rgb_std, sign):
        super().__init__(3, 3, kernel_size=1)
        std = torch.tensor(rgb_std, dtype=torch.float32)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.tensor(rgb_mean, dtype=torch.float32) / std
        self.weight.requires_grad_(False)
        self.bias.requires_grad_(False)


class _EdsrResBlock(nn.Module):
    def __init__(self, n_feats, res_scale):
        super().__init__()
        self.edsr_body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1),
        )
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.edsr_body(x) * self.res_scale


class EDSR(nn.Module):
    """I/O [0,255]. Dibungkus jadi [0,1] oleh load_edsr().

    Skala 2/4: tail = log2(scale) tahap PixelShuffle(2).
    Skala 3: tail = satu tahap Conv -> PixelShuffle(3).
    """

    def __init__(self, n_resblocks=16, n_feats=64, res_scale=1.0, scale=4,
                 rgb_range=255, rgb_mean=(0.4488, 0.4371, 0.404),
                 rgb_std=(1.0, 1.0, 1.0)):
        super().__init__()
        import math as _math
        if scale not in (2, 3, 4):
            raise ValueError(f"Skala EDSR tidak didukung: {scale}")
        m_body = [_EdsrResBlock(n_feats, res_scale) for _ in range(n_resblocks)]
        m_body.append(nn.Conv2d(n_feats, n_feats, 3, 1, 1))
        m_tail = []
        if scale == 3:
            m_tail += [nn.Conv2d(n_feats, n_feats * 9, 3, 1, 1),
                       nn.PixelShuffle(3)]
        else:
            for _ in range(int(_math.log2(scale))):
                m_tail += [nn.Conv2d(n_feats, n_feats * 4, 3, 1, 1),
                           nn.PixelShuffle(2)]
        m_tail.append(nn.Conv2d(n_feats, 3, 3, 1, 1))
        self.sub_mean = _MeanShift(rgb_range, rgb_mean, rgb_std, -1)
        self.edsr_head = nn.Sequential(nn.Conv2d(3, n_feats, 3, 1, 1))
        self.edsr_body = nn.Sequential(*m_body)
        self.upsampler = nn.Sequential(nn.Sequential(*m_tail[:-1]), m_tail[-1])
        self.add_mean = _MeanShift(rgb_range, rgb_mean, rgb_std, +1)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.edsr_head(x)
        res = self.edsr_body(x) + x
        x = self.upsampler(res)
        return self.add_mean(x)


def _remap_edsr_official(sd, n_resblocks):
    """Remap key format resmi SNU EDSR-PyTorch -> key kelas EDSR di sini.

    Layout resmi (src/model/edsr.py, SanghyunSon/EDSR-PyTorch):
      head.0.*                    -> edsr_head.0.*
      body.<i>.body.<j>.*         -> edsr_body.<i>.edsr_body.<j>.*
      body.<N>.* (conv akhir)     -> edsr_body.<N>.*
      tail.0.<j>.* (upsampler)    -> upsampler.0.<j>.*
      tail.1.* (conv akhir)       -> upsampler.1.*
      sub_mean.* / add_mean.*     -> sama
    CATATAN: remap ini ditulis dari kode sumber resmi; verifikasi muat
    penuh butuh file .pt-nya (fetch_data.py --weights).
    """
    out = {}
    for k, v in sd.items():
        parts = k.split(".")
        if parts[0] == "head":
            out["edsr_head." + ".".join(parts[1:])] = v
        elif parts[0] == "body":
            if len(parts) >= 3 and parts[2] == "body":
                out["edsr_body." + parts[1] + ".edsr_body." +
                    ".".join(parts[3:])] = v
            else:
                out["edsr_body." + ".".join(parts[1:])] = v
        elif parts[0] == "tail":
            out["upsampler." + ".".join(parts[1:])] = v
        elif parts[0] in ("sub_mean", "add_mean"):
            out[k] = v
        else:
            out[k] = v
    return out


def load_edsr(weights_path, scale=4, tier="baseline"):
    cfg = config.EDSR_CONFIGS[tier]
    net = EDSR(n_resblocks=cfg["n_resblocks"], n_feats=cfg["n_feats"],
               res_scale=cfg["res_scale"], scale=scale)
    sd = _torch_load(weights_path)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    if tier == "baseline":
        # Format HuggingFace asrimanth: edsr_model.* + upsampler.*
        inner = {k.replace("edsr_model.", "", 1): v
                 for k, v in sd.items() if k.startswith("edsr_model.")}
        up = {k: v for k, v in sd.items() if k.startswith("upsampler.")}
        state = {**inner, **up}
    else:
        # Format resmi SNU EDSR-PyTorch: head/body/tail.
        state = _remap_edsr_official(sd, cfg["n_resblocks"])
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"{missing} {unexpected}"

    class _Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x * 255.0) / 255.0

    return _Wrap(net)


# ------------------------------------------------------------------- HAT ---
# hat_arch.py = XPixelGroup/HAT (e76bed7). Butuh stub basicsr karena
# hat_arch hanya memakai to_2tuple / trunc_normal_ dari arch_util.
def _load_hat_arch():
    from hat_arch import HAT  # noqa: F401
    return HAT


def load_hat(weights_path, scale=4, tier="M"):
    """HAT tier S/M/L. Skala HANYA 4 (bobot x2/x3 belum terverifikasi)."""
    if scale != 4:
        raise ValueError("HAT hanya punya bobot x4 terverifikasi "
                         "(x2/x3: TIDAK TERVERIFIKASI di config.py).")
    cfg = config.HAT_CONFIGS[tier]
    HAT = _load_hat_arch()
    net = HAT(
        upscale=4, in_chans=3, img_size=64, window_size=cfg["window_size"],
        compress_ratio=cfg["compress_ratio"],
        squeeze_factor=cfg["squeeze_factor"], conv_scale=0.01,
        overlap_ratio=0.5, img_range=1.0,
        depths=cfg["depths"], embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"], mlp_ratio=2,
        upsampler="pixelshuffle", resi_connection="1conv",
    )
    ckpt = _torch_load(weights_path)
    state = ckpt.get("params_ema", ckpt.get("params"))
    if state is None:
        raise ValueError(f"Checkpoint HAT tidak punya params_ema/params: "
                         f"{weights_path}")
    net.load_state_dict(state, strict=True)

    class _Wrap(nn.Module):
        """Pad ke kelipatan window 16, crop kembali ke 4H x 4W."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            h, w = x.shape[2], x.shape[3]
            pad_h = (16 - h % 16) % 16
            pad_w = (16 - w % 16) % 16
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            out = self.m(x)
            return out[:, :, : 4 * h, : 4 * w]

    return _Wrap(net)


# -------------------------------------------------------------- registry ----
# ---------------------------------------------------------------- VapSR ---
# vapsr_arch.py = salinan arsitektur zhoumumu/VapSR tanpa dependensi
# BasicSR (lihat header file itu). Bobot key params_ema (yml resmi
# options/test/VapSR_X4.yml). Pengganti EDSR (keputusan Eril 30 Nov 2026).
def load_vapsr(weights_path, scale=4):
    """VapSR x4 (pengganti EDSR). Skala HANYA 4."""
    if scale != 4:
        raise ValueError("VapSR hanya punya bobot x4 terverifikasi. "
                         "Pakai --scale 4.")
    from vapsr_arch import vapsr  # noqa: F401  (sys.path vendor di atas)
    cfg = config.VAPSR_CONFIG
    net = vapsr(num_in_ch=3, num_out_ch=3, scale=4,
                num_feat=cfg["num_feat"], num_block=cfg["num_block"],
                d_atten=cfg["d_atten"])
    ckpt = _torch_load(weights_path)
    if isinstance(ckpt, dict):
        state = ckpt.get("params_ema", ckpt.get("params"))
    else:
        state = ckpt
    if state is None:
        raise ValueError(f"Checkpoint VapSR tidak punya params_ema/params: "
                         f"{weights_path}")
    net.load_state_dict(state, strict=True)
    return net


def _weights_path(model, tier, scale):
    """Path bobot lokal; error jelas bila belum diunduh."""
    rel = config.WEIGHT_FILES.get((model, tier, scale))
    if rel is None:
        raise ValueError(
            f"Tidak ada bobot {model} tier={tier or '-'} skala x{scale} "
            f"(lihat config.TIERS).")
    p = config.MODELS_DIR / rel
    if not p.exists():
        raise FileNotFoundError(
            f"Bobot {model} tier={tier or '-'} x{scale} belum ada: {p}\n"
            f"Jalankan: python fetch_data.py --weights")
    return p


def load_model(name, tier="", scale=4):
    """Muat satu model SR (nama di config.MODELS, tanpa RAW/BICUBIC).

    Args:
        name: EDSR / HAT / Real-ESRGAN / VapSR.
        tier: baseline/full (EDSR), S/M/L (HAT), "" (Real-ESRGAN/VapSR).
        scale: 2, 3, atau 4 (bobot native).

    Mengembalikan (model, device). Model sudah eval() dan di device.
    """
    if name == "EDSR":
        if tier not in config.TIERS["EDSR"]:
            raise ValueError(f"Tier EDSR tidak dikenal: {tier} "
                             f"(pilih baseline/full)")
        if scale not in config.TIERS["EDSR"][tier]:
            raise ValueError(f"EDSR {tier} tidak punya skala x{scale}")
        net = load_edsr(_weights_path(name, tier, scale), scale, tier)
    elif name == "HAT":
        if tier not in config.TIERS["HAT"]:
            raise ValueError(f"Tier HAT tidak dikenal: {tier} (pilih S/M/L)")
        if scale not in config.TIERS["HAT"][tier]:
            raise ValueError(f"HAT {tier} tidak punya skala x{scale}")
        net = load_hat(_weights_path(name, tier, scale), scale, tier)
    elif name == "Real-ESRGAN":
        if scale != 4:
            raise ValueError("Real-ESRGAN hanya punya bobot x4 resmi.")
        net = load_realesrgan(_weights_path(name, "", 4), 4)
    elif name == "VapSR":
        if scale != 4:
            raise ValueError("VapSR hanya punya bobot x4 terverifikasi.")
        net = load_vapsr(_weights_path(name, "", 4), 4)
    else:
        raise ValueError(f"Model SR tidak dikenal: {name}")
    dev = device()
    return net.to(dev).eval(), dev
