"""Super-resolution model registry: 5 selectable pretrained models (x4)."""
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))


# ---------------------------------------------------------------- RRDBNet ---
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
    """Matches xinntao/Real-ESRGAN rrdbnet.py key layout."""

    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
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
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


# ------------------------------------------------------------- loaders ------
def load_realesrnet():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23)
    ckpt = torch.load(ROOT / 'models' / 'RealESRNet_x4plus.pth', map_location='cpu', weights_only=False)
    net.load_state_dict(ckpt['params_ema'], strict=True)
    return net


def load_swinir():
    from network_swinir import SwinIR
    net = SwinIR(
        upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.,
        depths=[6, 6, 6, 6], embed_dim=60, num_heads=[6, 6, 6, 6],
        mlp_ratio=2, upsampler='pixelshuffledirect', resi_connection='1conv')
    ckpt = torch.load(ROOT / 'models' / 'SwinIR-S_x4.pth', map_location='cpu', weights_only=False)
    net.load_state_dict(ckpt['params'], strict=True)
    return net


def load_spsr():
    # scoped torchvision stub: spsr architecture.py imports it at module level
    # but only uses it in training-only perceptual-loss classes we never touch
    import importlib.machinery
    saved = {n: sys.modules.get(n) for n in ('torchvision', 'torchvision.models')}
    for n in saved:
        mod = types.ModuleType(n)
        mod.__spec__ = importlib.machinery.ModuleSpec(n, loader=None)
        sys.modules[n] = mod
    try:
        from spsr_pkg.architecture import SPSRNet
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod
    net = SPSRNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, upscale=4,
                  norm_type=None, act_type='leakyrelu', mode='CNA', upsample_mode='upconv')
    sd = torch.load(ROOT / 'models' / 'spsr.pth', map_location='cpu', weights_only=False)
    net.load_state_dict(sd, strict=True)
    return net


# ----------------------------------------------------------------- EDSR ---
# Hand-written to match HF transformers EDSR key layout exactly
# (transformers>=5 removed EDSR).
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
    """Input/output in [0, 255]. Key layout matches asrimanth/edsr-base-x4."""

    def __init__(self, n_resblocks=17, n_feats=64, res_scale=1.0, scale=4,
                 rgb_range=255, rgb_mean=(0.4488, 0.4371, 0.404), rgb_std=(1.0, 1.0, 1.0)):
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
        res = self.edsr_body(x)
        res = res + x
        x = self.upsampler(res)
        x = self.add_mean(x)
        return x

    @staticmethod
    def wrap(model):
        """Wrap so the app can treat EDSR ([0,255] I/O) like the others ([0,1])."""
        class _W(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(x * 255.0) / 255.0
        return _W(model)


def load_edsr():
    net = EDSR(n_resblocks=16, n_feats=64, res_scale=1.0, scale=4)
    sd = torch.load(ROOT / 'models' / 'edsr' / 'pytorch_model.bin', map_location='cpu', weights_only=False)
    inner = {k.replace('edsr_model.', '', 1): v for k, v in sd.items() if k.startswith('edsr_model.')}
    up = {k: v for k, v in sd.items() if k.startswith('upsampler.')}
    missing, unexpected = net.load_state_dict({**inner, **up}, strict=False)
    # remap: our module has no 'edsr_model.' prefix at top; inner keys already stripped
    assert not missing and not unexpected, f'{missing} {unexpected}'
    return EDSR.wrap(net)


def load_mambair():
    raise RuntimeError('MambaIR membutuhkan mamba_ssm (CUDA/GPU); tidak tersedia di server CPU ini.')


MODELS = {
    'realesrnet': {
        'name': 'Real-ESRGAN 4x',
        'desc': 'RRDBNet 16.7M params — varian ringan resmi xinntao',
        'loader': load_realesrnet, 'scale': 4,
    },
    'edsr': {
        'name': 'EDSR 4x',
        'desc': 'Enhanced Deep SR, 1.5M params — paling ringan',
        'loader': load_edsr, 'scale': 4,
    },
    'swinir': {
        'name': 'SwinIR Lightweight 4x',
        'desc': 'SwinIR-S 4.2M params — transformer ringan resmi',
        'loader': load_swinir, 'scale': 4,
    },
    'spsr': {
        'name': 'SPSR 4x',
        'desc': 'Structure-Preserving SR, 24.8M params — cabang gradien',
        'loader': load_spsr, 'scale': 4,
    },
    'mambair': {
        'name': 'MambaIR Lightweight 4x',
        'desc': 'MambaIR-light 0.9M params — state-space model',
        'loader': load_mambair, 'scale': 4,
        'unavailable': 'butuh GPU — library mamba_ssm hanya jalan di CUDA',
    },
}
