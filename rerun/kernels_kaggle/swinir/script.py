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
# SwinIR (JingyunLiang/SwinIR @ 510b756, release era 2021-10-15)
# Classical SR x4 definition taken from the repo's main_test_swinir.py
# (SwinIR-M: depths 6x6, embed 180, heads 6x6, window 8, pixelshuffle,
# 1conv residual). Weights: 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
# from the official GitHub release, key 'params'.. The model is built with
# img_size=64 so the registered attention-mask buffers match the
# checkpoint; forward recomputes masks for other input sizes.
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = ctx.get_repo("https://github.com/JingyunLiang/SwinIR", "510b756", "swinir_repo")
    try:
        import timm  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "timm"])
    # Rerun: prefer the attached weight dataset (sha256 4e78e33f...9215,
    # 67869037 bytes); official GitHub release is fallback only.
    attached = ctx.find_attached_weight(
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        "4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215",
        50_000_000,
        "hr-rerun-w-swinir",
    )
    if attached is not None:
        weights = attached
    else:
            weights = os.path.join(ctx.workdir, "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth")
            ctx.download(
                "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
                "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
                weights,
                min_bytes=50_000_000,
            )
    net_mod = ctx.load_module_from_file(
        "network_swinir", os.path.join(repo, "models", "network_swinir.py")
    )
    model = net_mod.SwinIR(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    state = checkpoint["params"] if "params" in checkpoint else checkpoint
    report = ctx.strict_report(model, state)
    return {
        "name": "SwinIR",
        "repo": "https://github.com/JingyunLiang/SwinIR",
        "commit": "510b756",
        "model": model,
        "report": report,
        "range": 1.0,
    }


if __name__ == "__main__":
    main()
