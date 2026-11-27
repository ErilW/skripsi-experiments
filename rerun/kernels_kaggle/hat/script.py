#!/usr/bin/env python
"""Batch x4 super-resolution over the 286 rerun hole crops (webcam 176 + HP 110).

Common driver written for the full-grid mission. The model-specific
``setup(ctx)`` function (appended below this driver) must return a dict:
    {
      "model": <torch.nn.Module already loaded and in eval mode>,
      "report": <dict describing the verified weight load>,
      "range": 1.0 or 255.0   # input/output value range of the model,
      "forward": optional callable replacing model(tensor),
    }
Every crop PNG attached through the input dataset is upscaled and written
to the output folder under the identical file name. Per-image failures are
recorded in status.json instead of aborting the batch.
"""

import glob
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch
from PIL import Image

WORKDIR = "/kaggle/working"
OUTDIR = os.path.join(WORKDIR, "output")
os.makedirs(OUTDIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def note(msg):
    print(msg, flush=True)


def shell(cmd, cwd=None):
    note("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd)


def list_crops():
    found = []
    for path in glob.glob("/kaggle/input/**/*.png", recursive=True):
        if "_L" in os.path.basename(path):
            found.append(path)
    return sorted(found)


def download(url, dest, min_bytes=1_000_000, tries=4):
    """Download a file with retries and a size sanity check."""
    for attempt in range(1, tries + 1):
        try:
            shell(["wget", "-q", "-O", dest, url])
            if os.path.getsize(dest) >= min_bytes:
                return dest
            note(f"download attempt {attempt}: file too small, retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"download attempt {attempt} failed: {exc}")
        time.sleep(5)
    raise RuntimeError(f"could not download {url}")


def download_gdrive(file_id, dest, min_bytes=1_000_000):
    """Download a public Google Drive file by id (via gdown)."""
    try:
        import gdown  # noqa: F401
    except ImportError:
        shell([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown
    for attempt in range(1, 4):
        try:
            gdown.download(id=file_id, output=dest, quiet=True)
            if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
                return dest
            note(f"gdrive attempt {attempt}: file too small, retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"gdrive attempt {attempt} failed: {exc}")
        time.sleep(5)
    raise RuntimeError(f"could not download gdrive id {file_id}")


def sha256_file(path, chunk=1 << 20):
    """SHA-256 of a file, streamed so multi-hundred-MB weights stay cheap."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def find_attached_weight(filename, sha256, min_bytes, dataset_slug):
    """Locate a weight file inside an attached Kaggle dataset and verify it.

    Searches the weight dataset's mount dir first, then all of /kaggle/input
    (in case the mount name differs). A candidate is used only when its size
    is sane AND its SHA-256 matches the pinned official hash exactly.
    Returns the verified path, or None when no attached copy checks out.
    """
    patterns = [
        os.path.join("/kaggle/input", dataset_slug, "**", filename),
        os.path.join("/kaggle/input", "**", filename),
    ]
    seen = set()
    for pattern in patterns:
        for cand in sorted(glob.glob(pattern, recursive=True)):
            if cand in seen:
                continue
            seen.add(cand)
            size = os.path.getsize(cand)
            if size < min_bytes:
                note(f"attached weight candidate too small, skipping: {cand} ({size} bytes)")
                continue
            digest = sha256_file(cand)
            if digest != sha256:
                note(f"attached weight sha256 mismatch, skipping: {cand}")
                continue
            note(f"attached weight verified: {cand} ({size} bytes, sha256 {digest[:12]}...)")
            return cand
    return None

def get_repo(url, commit, dirname):
    """Clone an official repository and check out the pinned commit."""
    dest = os.path.join(WORKDIR, dirname)
    if not os.path.isdir(dest):
        shell(["git", "clone", "-q", url, dest])
    shell(["git", "-C", dest, "checkout", "-q", commit])
    return dest


def stub_package(name, path=None):
    """Register a package module without executing its real __init__."""
    mod = types.ModuleType(name)
    mod.__path__ = [path] if path else []
    sys.modules[name] = mod
    return mod


def stub_registry():
    """Minimal stand-in for basicsr's ARCH_REGISTRY decorator registry."""

    class _Registry:
        def __init__(self, name):
            self.name = name
            self._obj_map = {}

        def register(self, obj=None, name=None):
            def _wrap(cls):
                self._obj_map[name or cls.__name__] = cls
                return cls

            return _wrap(obj) if obj is not None else _wrap

        def get(self, name):
            return self._obj_map[name]

    mod = types.ModuleType("basicsr.utils.registry")
    mod.ARCH_REGISTRY = _Registry("arch")
    mod.MODEL_REGISTRY = _Registry("model")
    mod.DATASET_REGISTRY = _Registry("dataset")
    mod.LOSS_REGISTRY = _Registry("loss")
    mod.METRIC_REGISTRY = _Registry("metric")
    sys.modules["basicsr.utils.registry"] = mod
    return mod


def stub_basicsr_utils():
    """Stub 'basicsr.utils' exposing only what arch files ask of it."""
    mod = types.ModuleType("basicsr.utils")
    mod.get_root_logger = lambda *a, **k: logging.getLogger("basicsr")
    sys.modules["basicsr.utils"] = mod
    return mod


def stub_dcn():
    """Stub 'basicsr.ops.dcn' (deformable conv is unused by SR generators)."""
    pkg = types.ModuleType("basicsr.ops")
    pkg.__path__ = []
    sys.modules["basicsr.ops"] = pkg
    mod = types.ModuleType("basicsr.ops.dcn")

    class _Dummy(torch.nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

        def forward(self, x, *a, **k):
            return x

    mod.ModulatedDeformConvPack = _Dummy
    mod.DeformConvPack = _Dummy
    mod.modulated_deform_conv = lambda *a, **k: None
    mod.deform_conv = lambda *a, **k: None
    sys.modules["basicsr.ops.dcn"] = mod
    return mod


def load_module_from_file(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def strict_report(model, checkpoint):
    """Compare a checkpoint against a model and load it strictly.

    Returns a report dict. Raises if keys or shapes do not match exactly.
    """
    if isinstance(checkpoint, dict):
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    own = model.state_dict()
    missing = sorted(k for k in own if k not in checkpoint)
    unexpected = sorted(k for k in checkpoint if k not in own)
    shape_bad = sorted(
        k
        for k in own
        if k in checkpoint and tuple(own[k].shape) != tuple(checkpoint[k].shape)
    )
    report = {
        "checkpoint_tensors": len(checkpoint),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_bad,
    }
    note("strict-load report: " + json.dumps(report))
    if missing or unexpected or shape_bad:
        raise RuntimeError("state dict does not strictly match the model")
    torch.nn.Module.load_state_dict(model, checkpoint, strict=True)
    return report


def load_report(model, checkpoint, param_key=None):
    """Load with an explicit param key, reporting the key/shape diff."""
    if param_key is not None:
        checkpoint = checkpoint[param_key]
    own = model.state_dict()
    missing = sorted(k for k in own if k not in checkpoint)
    unexpected = sorted(k for k in checkpoint if k not in own)
    shape_bad = sorted(
        k
        for k in own
        if k in checkpoint and tuple(own[k].shape) != tuple(checkpoint[k].shape)
    )
    report = {
        "param_key": param_key,
        "checkpoint_tensors": len(checkpoint),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_bad,
    }
    note("load report: " + json.dumps(report))
    return report, checkpoint


class Ctx:
    workdir = WORKDIR
    device = DEVICE
    note = staticmethod(note)
    shell = staticmethod(shell)
    download = staticmethod(download)
    download_gdrive = staticmethod(download_gdrive)
    find_attached_weight = staticmethod(find_attached_weight)
    sha256_file = staticmethod(sha256_file)
    get_repo = staticmethod(get_repo)
    stub_package = staticmethod(stub_package)
    stub_registry = staticmethod(stub_registry)
    stub_basicsr_utils = staticmethod(stub_basicsr_utils)
    stub_dcn = staticmethod(stub_dcn)
    load_module_from_file = staticmethod(load_module_from_file)
    strict_report = staticmethod(strict_report)
    load_report = staticmethod(load_report)


def run_batch(setup_result):
    model = setup_result.get("model")
    if isinstance(model, torch.nn.Module):
        model = model.to(DEVICE).eval()
    value_range = float(setup_result.get("range", 1.0))
    forward = setup_result.get("forward")
    crops = list_crops()
    note(f"device={DEVICE} crops_found={len(crops)}")
    if len(crops) != 286:
        note(f"WARNING: expected 286 crops, found {len(crops)}")
    done, failed = [], []
    started = time.time()
    for path in crops:
        name = os.path.basename(path)
        try:
            img = Image.open(path).convert("RGB")
            arr = np.asarray(img).astype(np.float32) / 255.0 * value_range
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out = forward(tensor) if forward is not None else model(tensor)
            out = out.float().clamp(0, value_range) / value_range
            out = (out * 255.0).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
            Image.fromarray(out).save(os.path.join(OUTDIR, name))
            done.append(name)
            note(f"ok {name} {img.size} -> {Image.fromarray(out).size}")
        except Exception as exc:  # noqa: BLE001
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            failed.append({"file": name, "error": repr(exc)})
            note(f"FAIL {name}: {exc!r}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    status = {
        "model": setup_result.get("name", "unknown"),
        "repo": setup_result.get("repo"),
        "commit": setup_result.get("commit"),
        "load": setup_result.get("report"),
        "extra": setup_result.get("extra"),
        "n_ok": len(done),
        "n_failed": len(failed),
        "failed": failed,
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUTDIR, "status.json"), "w") as fh:
        json.dump(status, fh, indent=1)
    note("SUMMARY " + json.dumps({k: status[k] for k in ("n_ok", "n_failed", "seconds")}))


def main():
    result = setup(Ctx)
    run_batch(result)




# ---------------------------------------------------------------------------
# HAT (XPixelGroup/HAT @ e76bed7, release era 2023-04-28)
# Network definition exactly as options/test/HAT_SRx4_ImageNet-pretrain.yml
# (window 16, CAB compress 3 / squeeze 30, conv_scale 0.01, overlap 0.5).
# That yml sets param_key_g 'params_ema' and strict_load_g true.
# Weights: HAT_SRx4_ImageNet-pretrain.pth from the official Drive folder.
# hat_arch.py only needs to_2tuple / trunc_normal_ from
# basicsr.archs.arch_util; those helpers are re-exported from timm (their
# original source) through a small stand-in module.
# Unlike SwinIR, this HAT code has no internal check_image_size: its
# window partition requires H and W to be multiples of the window size
# (16). Inputs are therefore reflect-padded to a multiple of 16 before
# the forward pass and the output is cropped back to exactly 4H x 4W
# (the same conditioning SwinIR applies internally).
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = ctx.get_repo("https://github.com/XPixelGroup/HAT", "e76bed7", "hat_repo")
    try:
        import einops  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "einops"])
    try:
        import timm  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "timm"])
    weights = os.path.join(ctx.workdir, "HAT_SRx4_ImageNet-pretrain.pth")
    # Rerun: prefer the attached weight dataset (sha256 4ee053c4...e833,
    # 85137601 bytes); official Drive file is fallback only.
    attached = ctx.find_attached_weight(
        "HAT_SRx4_ImageNet-pretrain.pth",
        "4ee053c42461187846dc0e93aa5abd34591c0725a8e044a59000e92ee215e833",
        50_000_000,
        "hr-rerun-w-hat",
    )
    if attached is not None:
        weights = attached
    else:
        ctx.download_gdrive("1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI", weights, min_bytes=50_000_000)
    ctx.stub_package("basicsr")
    ctx.stub_registry()
    ctx.stub_package("basicsr.archs")
    from timm.models.layers import to_2tuple, trunc_normal_

    util_mod = types.ModuleType("basicsr.archs.arch_util")
    util_mod.to_2tuple = to_2tuple
    util_mod.trunc_normal_ = trunc_normal_
    sys.modules["basicsr.archs.arch_util"] = util_mod
    hat_mod = ctx.load_module_from_file(
        "hat_arch", os.path.join(repo, "hat", "archs", "hat_arch.py")
    )
    model = hat_mod.HAT(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=16,
        compress_ratio=3,
        squeeze_factor=30,
        conv_scale=0.01,
        overlap_ratio=0.5,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    report = ctx.strict_report(model, checkpoint["params_ema"])
    report["param_key"] = "params_ema"

    def forward_full(tensor):
        """Original full-frame forward: reflect-pad to a multiple of the
        window size (16), run the model, crop back to exactly 4H x 4W."""
        import torch.nn.functional as _f

        h, w = tensor.shape[2], tensor.shape[3]
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h or pad_w:
            tensor = _f.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
        out = model(tensor)
        return out[:, :, : 4 * h, : 4 * w]

    def forward(tensor):
        """Rerun: tile large inputs so IP17 crops (up to 864 px, 4x output
        up to 3456 px) no longer OOM on a 16 GB Kaggle GPU. Small inputs
        take the original full-frame path unchanged. Tiles are 256 px
        with 32 px overlap; overlapping output pixels are averaged, and
        the result is exactly 4H x 4W."""
        h, w = tensor.shape[2], tensor.shape[3]
        if max(h, w) <= 512:
            return forward_full(tensor)
        tile, overlap = 256, 32
        out = torch.zeros(
            (tensor.shape[0], tensor.shape[1], 4 * h, 4 * w),
            dtype=tensor.dtype, device=tensor.device,
        )
        weight = torch.zeros(
            (1, 1, 4 * h, 4 * w), dtype=tensor.dtype, device=tensor.device
        )

        def _starts(length):
            # Tile starts covering [0, length) with no gaps and no
            # near-duplicate starts (a duplicate would run an extra
            # forward and triple-count the overlap band).
            if length <= tile:
                return [0]
            step = tile - overlap
            starts = list(range(0, length - tile + 1, step))
            if starts[-1] != length - tile:
                starts.append(length - tile)
            return starts

        for y0 in _starts(h):
            for x0 in _starts(w):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                tile_out = forward_full(tensor[:, :, y0:y1, x0:x1])
                out[:, :, 4 * y0:4 * y1, 4 * x0:4 * x1] += tile_out
                weight[:, :, 4 * y0:4 * y1, 4 * x0:4 * x1] += 1.0
                del tile_out
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return out / weight

    return {
        "name": "HAT",
        "repo": "https://github.com/XPixelGroup/HAT",
        "commit": "e76bed7",
        "model": model,
        "forward": forward,
        "report": report,
        "extra": {
            "input_padding": "reflect to multiple of window_size 16, output cropped to 4H x 4W",
            "tiling": "tile 256 px, overlap 32 px, averaged in overlap, when max(H,W) > 512",
        },
        "range": 1.0,
    }


if __name__ == "__main__":
    main()
