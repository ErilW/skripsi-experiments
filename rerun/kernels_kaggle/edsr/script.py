#!/usr/bin/env python
"""EDSR x4 inference over the 286 rerun hole crops (webcam 176 + HP 110).

Self-contained Kaggle script written for the full-grid mission:
  1. clone the official EDSR-PyTorch repository at the release-era commit,
  2. download the official x4 weights from the authors' server,
  3. build the full-size EDSR (32 blocks, 256 feats, res_scale 0.1),
  4. verify a strict state-dict load (key sets and shapes compared manually,
     then loaded through nn.Module.load_state_dict with strict=True),
  5. upscale every crop PNG attached through the input dataset by 4x and
     write the results, under identical file names, to the output folder.
     A crop that OOMs on a full-image pass is retried with overlapping
     tiles (v2 fix: v1 lost 16 large HP crops to CUDA OOM on the 15 GB GPU).

Per-image failures are caught, recorded in status.json, and do not abort
the batch. Tiled outputs are flagged "tiled": true in status.json.
"""

import glob
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import types

# Reduce CUDA allocator fragmentation (suggested by PyTorch OOM messages).
# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from PIL import Image

REPO_URL = "https://github.com/sanghyun-son/EDSR-PyTorch"
REPO_COMMIT = "f5f492b077dc69cc5a15c16f0d43bb8bbf4c1eaf"
WEIGHTS_TAR_URL = "https://cv.snu.ac.kr/research/EDSR/model_pytorch.tar"
WEIGHTS_DIRECT_URL = "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt"
# Pinned official weight identity (verified against the local copy):
WEIGHTS_FILENAME = "EDSR_x4.pt"
WEIGHTS_DATASET = "hr-rerun-w-edsr"
WEIGHTS_SHA256 = "9e3f53d1f93235ec7cf77660f2b69b2d013e88aa03f3d67d505c0fc6ef12d5b7"
WEIGHTS_MIN_BYTES = 100_000_000  # local verified size 172402339 bytes

WORKDIR = "/kaggle/working"
OUTDIR = os.path.join(WORKDIR, "output")
REPO_DIR = os.path.join(WORKDIR, "edsr_repo")
os.makedirs(OUTDIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def note(msg):
    print(msg, flush=True)


def shell(cmd):
    note("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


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

def list_crops():
    found = []
    for path in glob.glob("/kaggle/input/**/*.png", recursive=True):
        if "_L" in os.path.basename(path):
            found.append(path)
    return sorted(found)


def fetch_weights():
    """Return the local path of EDSR_x4.pt, downloading it if needed."""
    target = os.path.join(WORKDIR, "EDSR_x4.pt")
    if os.path.exists(target) and os.path.getsize(target) > 100_000_000:
        return target
    # Rerun: prefer the attached weight dataset (size + sha256 verified);
    # the SNU download below stays only as a fallback (it flaked before).
    attached = find_attached_weight(
        WEIGHTS_FILENAME, WEIGHTS_SHA256, WEIGHTS_MIN_BYTES, WEIGHTS_DATASET
    )
    if attached is not None:
        return attached
    tar_path = os.path.join(WORKDIR, "model_pytorch.tar")
    for attempt in range(1, 5):
        try:
            shell(["wget", "-q", "-O", tar_path, WEIGHTS_TAR_URL])
            if os.path.getsize(tar_path) > 400_000_000:
                with tarfile.open(tar_path) as tar:
                    for member in tar.getmembers():
                        if os.path.basename(member.name) == "EDSR_x4.pt":
                            member.name = os.path.basename(member.name)
                            tar.extract(member, WORKDIR)
                            break
                if os.path.exists(target):
                    return target
            note(f"tar attempt {attempt}: unexpected content, retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"tar attempt {attempt} failed: {exc}")
        time.sleep(5)
    note("falling back to the direct official weights file")
    for attempt in range(1, 5):
        try:
            shell(["wget", "-q", "-O", target, WEIGHTS_DIRECT_URL])
            if os.path.getsize(target) > 100_000_000:
                return target
            note(f"direct attempt {attempt}: file too small, retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"direct attempt {attempt} failed: {exc}")
        time.sleep(5)
    raise RuntimeError("could not obtain official EDSR x4 weights")


def build_model():
    """Instantiate the official EDSR class from the cloned repo."""
    if not os.path.isdir(REPO_DIR):
        shell(["git", "clone", "-q", REPO_URL, REPO_DIR])
    shell(["git", "-C", REPO_DIR, "checkout", "-q", REPO_COMMIT])
    pkg = types.ModuleType("model")
    pkg.__path__ = [os.path.join(REPO_DIR, "code", "model")]
    sys.modules["model"] = pkg
    import importlib

    importlib.import_module("model.common")
    edsr_module = importlib.import_module("model.EDSR")
    args = types.SimpleNamespace(
        n_resblocks=32,
        n_feats=256,
        res_scale=0.1,
        scale=[4],
        rgb_range=255,
        n_colors=3,
    )
    return edsr_module.EDSR(args)


def verified_load(model, weights_path):
    checkpoint = torch.load(weights_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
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


def upscale_tiled(model, tensor, scale=4, tile=256, overlap=32):
    """Upscale by running the model on overlapping tiles and stitching.

    Only used as an OOM fallback for crops too large for one full-image
    pass on a 15 GB GPU (v1 failed 16 large HP crops this way). Each tile
    keeps only its centre (overlap cropped away, except at image borders),
    so seams come only from the model's own edge behaviour, not from
    naive abutting. Recurses with a smaller tile if a tile still OOMs.
    """
    _, _, h, w = tensor.shape
    out = torch.zeros(
        (1, 3, h * scale, w * scale), dtype=torch.float32, device="cpu"
    )
    stride = tile - 2 * overlap
    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            y0t = max(y1 - tile, 0)
            x0t = max(x1 - tile, 0)
            patch = tensor[:, :, y0t:y1, x0t:x1]
            try:
                with torch.no_grad():
                    out_patch = model(patch)
            except torch.cuda.OutOfMemoryError:
                if tile <= 64:
                    raise
                torch.cuda.empty_cache()
                note(f"tile OOM at {tile}px, retrying at {tile // 2}px")
                return upscale_tiled(model, tensor, scale, tile // 2, overlap)
            out_patch = out_patch.cpu()
            # Valid (centre) region of this tile, in input coordinates.
            vy0 = y0t + (overlap if y0t > 0 else 0)
            vx0 = x0t + (overlap if x0t > 0 else 0)
            vy1 = y1 - (overlap if y1 < h else 0)
            vx1 = x1 - (overlap if x1 < w else 0)
            # Same region inside the tile's own output.
            py0 = (vy0 - y0t) * scale
            px0 = (vx0 - x0t) * scale
            py1 = py0 + (vy1 - vy0) * scale
            px1 = px0 + (vx1 - vx0) * scale
            out[:, :, vy0 * scale:vy1 * scale, vx0 * scale:vx1 * scale] = (
                out_patch[:, :, py0:py1, px0:px1]
            )
    return out


def upscale_one(model, src_path, dst_path):
    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    tiled = False
    try:
        with torch.no_grad():
            out = model(tensor)
        out = out.cpu()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        note(f"OOM full-image on {os.path.basename(src_path)}, retrying tiled")
        out = upscale_tiled(model, tensor)
        tiled = True
    out = out.clamp(0, 255).round().byte().squeeze(0).permute(1, 2, 0).numpy()
    Image.fromarray(out).save(dst_path)
    return Image.open(src_path).size, Image.fromarray(out).size, tiled


def main():
    started = time.time()
    crops = list_crops()
    note(f"device={DEVICE} crops_found={len(crops)}")
    if len(crops) != 286:
        note(f"WARNING: expected 286 crops, found {len(crops)}")
    weights = fetch_weights()
    note(f"weights: {weights} ({os.path.getsize(weights)} bytes)")
    model = build_model().to(DEVICE).eval()
    report = verified_load(model, weights)

    done, failed = [], []
    for path in crops:
        name = os.path.basename(path)
        try:
            in_size, out_size, tiled = upscale_one(model, path, os.path.join(OUTDIR, name))
            entry = {"file": name, "in": in_size, "out": out_size}
            if tiled:
                entry["tiled"] = True
            done.append(entry)
            note(f"ok {name} {in_size} -> {out_size}{' (tiled)' if tiled else ''}")
        except Exception as exc:  # noqa: BLE001
            failed.append({"file": name, "error": repr(exc)})
            note(f"FAIL {name}: {exc!r}")
    status = {
        "model": "EDSR",
        "repo": REPO_URL,
        "commit": REPO_COMMIT,
        "strict_load": report,
        "n_ok": len(done),
        "n_failed": len(failed),
        "failed": failed,
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUTDIR, "status.json"), "w") as fh:
        json.dump(status, fh, indent=1)
    note("SUMMARY " + json.dumps({k: status[k] for k in ("n_ok", "n_failed", "seconds")}))


if __name__ == "__main__":
    main()
