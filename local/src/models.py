"""Loader model SR (pretrained, CPU-first).

Model final: EDSR (CNN), HAT (Transformer), Real-ESRGAN (GAN, bobot
RealESRNet_x4plus = stage-1 L1 saja), + Bicubic + RAW.
Semua loader mengembalikan nn.Module yang menerima tensor [0,1] RGB
dan mengembalikan tensor [0,1] RGB skala 4x, kecuali dinyatakan lain.
Device: CUDA bila ada, kalau tidak CPU.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "vendor"))

import config  # noqa: E402


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def load_realesrgan(weights_path):
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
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
    """I/O [0,255]. Dibungkus jadi [0,1] oleh load_edsr()."""

    def __init__(self, n_resblocks=16, n_feats=64, res_scale=1.0, scale=4,
                 rgb_range=255, rgb_mean=(0.4488, 0.4371, 0.404),
                 rgb_std=(1.0, 1.0, 1.0)):
        super().__init__()
        import math as _math
        m_body = [_EdsrResBlock(n_feats, res_scale) for _ in range(n_resblocks)]
        m_body.append(nn.Conv2d(n_feats, n_feats, 3, 1, 1))
        m_tail = []
        for _ in range(int(_math.log2(scale))):
            m_tail += [nn.Conv2d(n_feats, n_feats * 4, 3, 1, 1), nn.PixelShuffle(2)]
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


def load_edsr(weights_path):
    net = EDSR(n_resblocks=16, n_feats=64, res_scale=1.0, scale=4)
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    inner = {k.replace("edsr_model.", "", 1): v
             for k, v in sd.items() if k.startswith("edsr_model.")}
    up = {k: v for k, v in sd.items() if k.startswith("upsampler.")}
    missing, unexpected = net.load_state_dict({**inner, **up}, strict=False)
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
    # hat_arch.py import basicsr.utils.registry + basicsr.archs.arch_util;
    # stub minimalnya ada di src/vendor/basicsr/ (sudah masuk sys.path).
    from hat_arch import HAT  # noqa: F401
    return HAT


def load_hat(weights_path):
    """HAT-M (180 embed dim, depths 6x6), sesuai run re-run/ablasi."""
    import torch.nn.functional as _F

    HAT = _load_hat_arch()
    net = HAT(
        upscale=4, in_chans=3, img_size=64, window_size=16,
        compress_ratio=3, squeeze_factor=30, conv_scale=0.01,
        overlap_ratio=0.5, img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
        upsampler="pixelshuffle", resi_connection="1conv",
    )
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["params_ema"], strict=True)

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
                x = _F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            out = self.m(x)
            return out[:, :, : 4 * h, : 4 * w]

    return _Wrap(net)


# -------------------------------------------------------------- registry ----
LOADERS = {
    "EDSR": load_edsr,
    "HAT": load_hat,
    "Real-ESRGAN": load_realesrgan,
}


def load_model(name):
    """Muat satu model SR (nama di config.MODELS, tanpa RAW/BICUBIC).

    Mengembalikan (model, device). Model sudah eval() dan di device.
    """
    if name not in LOADERS:
        raise ValueError(f"Model SR tidak dikenal: {name} (pilih {list(LOADERS)})")
    weights = config.MODELS_DIR / config.WEIGHTS[name]
    if not weights.exists():
        raise FileNotFoundError(
            f"Bobot {name} tidak ada: {weights}\n"
            f"Unduh dari Drive (lihat data/README.md) lalu taruh di data/models/."
        )
    dev = device()
    net = LOADERS[name](weights).to(dev).eval()
    return net, dev
