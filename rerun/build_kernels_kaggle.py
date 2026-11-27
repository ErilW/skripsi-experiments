#!/usr/bin/env python3
"""Build the 6 Kaggle rerun kernels from the original 19-20 Nov fullgrid scripts.

Surgical adaptation only (see task Worker-2, 26 Nov 2026):
  - expected crops 176 -> 286 (WARNING only, never abort)
  - weights: attached Kaggle dataset first (size + sha256 verified),
    official download only as fallback; model/repo/commit untouched
  - HAT: tiled inference when max(H,W) > 512 + empty_cache per crop
  - fresh kernel-metadata.json per model (ids/titles/dataset_sources rerun)
Originals are NEVER modified; outputs go to
~/workspace/hr_test_20261125_rerun/kernels_kaggle/<model>/.
"""
import json
import os
import shutil

SRC = os.path.expanduser("~/workspace/hr_test_20261119/mission_fullgrid/kernels")
DST = os.path.expanduser("~/workspace/hr_test_20261125_rerun/kernels_kaggle")

HELPERS = '''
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

'''

CTX_HELPERS = """    find_attached_weight = staticmethod(find_attached_weight)
    sha256_file = staticmethod(sha256_file)
"""


def replace_once(text, old, new, where):
    assert text.count(old) == 1, f"{where}: pattern not found exactly once: {old[:80]!r} (count={text.count(old)})"
    return text.replace(old, new)


def common_driver_edits(text, where):
    """Edits shared by the 5 driver-based scripts (rcan/swinir/hat/realesrgan/ldl)."""
    text = replace_once(text,
        '"""Batch x4 super-resolution over the 176 full-grid hole crops.',
        '"""Batch x4 super-resolution over the 286 rerun hole crops (webcam 176 + HP 110).',
        where)
    text = replace_once(text, "import glob\nimport importlib\n",
                        "import glob\nimport hashlib\nimport importlib\n", where)
    text = replace_once(text, 'def get_repo(url, commit, dirname):',
                        HELPERS.lstrip("\n") + 'def get_repo(url, commit, dirname):', where)
    text = replace_once(text,
        "    download_gdrive = staticmethod(download_gdrive)\n",
        "    download_gdrive = staticmethod(download_gdrive)\n" + CTX_HELPERS, where)
    text = replace_once(text, "    if len(crops) != 176:\n        note(f\"WARNING: expected 176 crops, found {len(crops)}\")",
                        "    if len(crops) != 286:\n        note(f\"WARNING: expected 286 crops, found {len(crops)}\")",
                        where)
    return text


def attached_first(old_block, filename, sha256, dataset_slug, where):
    """Wrap an existing download block so the attached dataset is tried first."""
    new_block = (
        f"    attached = ctx.find_attached_weight(\n"
        f"        \"{filename}\",\n"
        f"        \"{sha256}\",\n"
        f"        50_000_000,\n"
        f"        \"{dataset_slug}\",\n"
        f"    )\n"
        f"    if attached is not None:\n"
        f"        weights = attached\n"
        f"    else:\n"
        + "\n".join("        " + line if line else line for line in old_block.split("\n"))
    )
    return new_block


def build_edsr():
    src = open(os.path.join(SRC, "edsr", "script.py")).read()
    where = "edsr"
    src = replace_once(src,
        '"""EDSR x4 inference over the 176 full-grid hole crops.',
        '"""EDSR x4 inference over the 286 rerun hole crops (webcam 176 + HP 110).',
        where)
    src = replace_once(src, "import glob\nimport json\n",
                       "import glob\nimport hashlib\nimport json\n", where)
    src = replace_once(src,
        'WEIGHTS_DIRECT_URL = "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt"',
        'WEIGHTS_DIRECT_URL = "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt"\n'
        '# Pinned official weight identity (verified against the local copy):\n'
        'WEIGHTS_FILENAME = "EDSR_x4.pt"\n'
        'WEIGHTS_DATASET = "hr-rerun-w-edsr"\n'
        'WEIGHTS_SHA256 = "9e3f53d1f93235ec7cf77660f2b69b2d013e88aa03f3d67d505c0fc6ef12d5b7"\n'
        'WEIGHTS_MIN_BYTES = 100_000_000  # local verified size 172402339 bytes',
        where)
    src = replace_once(src,
        'def list_crops():',
        HELPERS.lstrip("\n") + 'def list_crops():', where)
    src = replace_once(src,
        '    tar_path = os.path.join(WORKDIR, "model_pytorch.tar")',
        '    # Rerun: prefer the attached weight dataset (size + sha256 verified);\n'
        '    # the SNU download below stays only as a fallback (it flaked before).\n'
        '    attached = find_attached_weight(\n'
        '        WEIGHTS_FILENAME, WEIGHTS_SHA256, WEIGHTS_MIN_BYTES, WEIGHTS_DATASET\n'
        '    )\n'
        '    if attached is not None:\n'
        '        return attached\n'
        '    tar_path = os.path.join(WORKDIR, "model_pytorch.tar")',
        where)
    src = replace_once(src, "    if len(crops) != 176:\n        note(f\"WARNING: expected 176 crops, found {len(crops)}\")",
                       "    if len(crops) != 286:\n        note(f\"WARNING: expected 286 crops, found {len(crops)}\")",
                       where)
    return src


def build_rcan():
    src = open(os.path.join(SRC, "rcan", "script.py")).read()
    src = common_driver_edits(src, "rcan")
    old = (
        '    zpath = os.path.join(ctx.workdir, "models_ECCV2018RCAN.zip")\n'
        '    ctx.download(\n'
        '        "https://www.dropbox.com/s/qm9vc0p0w9i4s0n/models_ECCV2018RCAN.zip?dl=1",\n'
        '        zpath,\n'
        '        min_bytes=50_000_000,\n'
        '    )'
    )
    new = (
        '    zpath = os.path.join(ctx.workdir, "models_ECCV2018RCAN.zip")\n'
        '    # Rerun: prefer the attached weight dataset (zip size + sha256 verified:\n'
        '    # 44d97388...ef80e, 289751189 bytes); official Dropbox link is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        '        "models_ECCV2018RCAN.zip",\n'
        '        "44d97388bb4d94f629cb11d9a26134b056878d6f5d56c134d0179d6acd5ef80e",\n'
        '        50_000_000,\n'
        '        "hr-rerun-w-rcan",\n'
        '    )\n'
        '    if attached is not None:\n'
        '        zpath = attached\n'
        '    else:\n'
        '        ctx.download(\n'
        '            "https://www.dropbox.com/s/qm9vc0p0w9i4s0n/models_ECCV2018RCAN.zip?dl=1",\n'
        '            zpath,\n'
        '            min_bytes=50_000_000,\n'
        '        )'
    )
    src = replace_once(src, old, new, "rcan")
    return src


def build_swinir():
    src = open(os.path.join(SRC, "swinir", "script.py")).read()
    src = common_driver_edits(src, "swinir")
    old = (
        '    weights = os.path.join(ctx.workdir, "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth")\n'
        '    ctx.download(\n'
        '        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"\n'
        '        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",\n'
        '        weights,\n'
        '        min_bytes=50_000_000,\n'
        '    )'
    )
    new = attached_first(old,
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        "4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215",
        "hr-rerun-w-swinir", "swinir")
    new = new.replace(
        '    attached = ctx.find_attached_weight(',
        '    # Rerun: prefer the attached weight dataset (sha256 4e78e33f...9215,\n'
        '    # 67869037 bytes); official GitHub release is fallback only.\n'
        '    attached = ctx.find_attached_weight(', 1)
    src = replace_once(src, old, new, "swinir")
    return src


def build_hat():
    src = open(os.path.join(SRC, "hat", "script.py")).read()
    src = common_driver_edits(src, "hat")
    # --- weight: attached first, gdrive fallback ---
    old = (
        '    weights = os.path.join(ctx.workdir, "HAT_SRx4_ImageNet-pretrain.pth")\n'
        '    ctx.download_gdrive("1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI", weights, min_bytes=50_000_000)'
    )
    new = (
        '    weights = os.path.join(ctx.workdir, "HAT_SRx4_ImageNet-pretrain.pth")\n'
        '    # Rerun: prefer the attached weight dataset (sha256 4ee053c4...e833,\n'
        '    # 85137601 bytes); official Drive file is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        '        "HAT_SRx4_ImageNet-pretrain.pth",\n'
        '        "4ee053c42461187846dc0e93aa5abd34591c0725a8e044a59000e92ee215e833",\n'
        '        50_000_000,\n'
        '        "hr-rerun-w-hat",\n'
        '    )\n'
        '    if attached is not None:\n'
        '        weights = attached\n'
        '    else:\n'
        '        ctx.download_gdrive("1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI", weights, min_bytes=50_000_000)'
    )
    src = replace_once(src, old, new, "hat")
    # --- tiled forward: replace the single full-frame forward ---
    old_fwd = (
        '    def forward(tensor):\n'
        '        import torch.nn.functional as _f\n'
        '\n'
        '        h, w = tensor.shape[2], tensor.shape[3]\n'
        '        pad_h = (16 - h % 16) % 16\n'
        '        pad_w = (16 - w % 16) % 16\n'
        '        if pad_h or pad_w:\n'
        '            tensor = _f.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")\n'
        '        out = model(tensor)\n'
        '        return out[:, :, : 4 * h, : 4 * w]\n'
    )
    new_fwd = (
        '    def forward_full(tensor):\n'
        '        """Original full-frame forward: reflect-pad to a multiple of the\n'
        '        window size (16), run the model, crop back to exactly 4H x 4W."""\n'
        '        import torch.nn.functional as _f\n'
        '\n'
        '        h, w = tensor.shape[2], tensor.shape[3]\n'
        '        pad_h = (16 - h % 16) % 16\n'
        '        pad_w = (16 - w % 16) % 16\n'
        '        if pad_h or pad_w:\n'
        '            tensor = _f.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")\n'
        '        out = model(tensor)\n'
        '        return out[:, :, : 4 * h, : 4 * w]\n'
        '\n'
        '    def forward(tensor):\n'
        '        """Rerun: tile large inputs so IP17 crops (up to 864 px, 4x output\n'
        '        up to 3456 px) no longer OOM on a 16 GB Kaggle GPU. Small inputs\n'
        '        take the original full-frame path unchanged. Tiles are 256 px\n'
        '        with 32 px overlap; overlapping output pixels are averaged, and\n'
        '        the result is exactly 4H x 4W."""\n'
        '        h, w = tensor.shape[2], tensor.shape[3]\n'
        '        if max(h, w) <= 512:\n'
        '            return forward_full(tensor)\n'
        '        tile, overlap = 256, 32\n'
        '        out = torch.zeros(\n'
        '            (tensor.shape[0], tensor.shape[1], 4 * h, 4 * w),\n'
        '            dtype=tensor.dtype, device=tensor.device,\n'
        '        )\n'
        '        weight = torch.zeros(\n'
        '            (1, 1, 4 * h, 4 * w), dtype=tensor.dtype, device=tensor.device\n'
        '        )\n'
        '\n'
        '        def _starts(length):\n'
        '            # Tile starts covering [0, length) with no gaps and no\n'
        '            # near-duplicate starts (a duplicate would run an extra\n'
        '            # forward and triple-count the overlap band).\n'
        '            if length <= tile:\n'
        '                return [0]\n'
        '            step = tile - overlap\n'
        '            starts = list(range(0, length - tile + 1, step))\n'
        '            if starts[-1] != length - tile:\n'
        '                starts.append(length - tile)\n'
        '            return starts\n'
        '\n'
        '        for y0 in _starts(h):\n'
        '            for x0 in _starts(w):\n'
        '                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)\n'
        '                tile_out = forward_full(tensor[:, :, y0:y1, x0:x1])\n'
        '                out[:, :, 4 * y0:4 * y1, 4 * x0:4 * x1] += tile_out\n'
        '                weight[:, :, 4 * y0:4 * y1, 4 * x0:4 * x1] += 1.0\n'
        '                del tile_out\n'
        '                if torch.cuda.is_available():\n'
        '                    torch.cuda.empty_cache()\n'
        '        return out / weight\n'
    )
    src = replace_once(src, old_fwd, new_fwd, "hat")
    # --- record tiling in the setup report ---
    src = replace_once(src,
        '        "extra": {"input_padding": "reflect to multiple of window_size 16, output cropped to 4H x 4W"},',
        '        "extra": {\n'
        '            "input_padding": "reflect to multiple of window_size 16, output cropped to 4H x 4W",\n'
        '            "tiling": "tile 256 px, overlap 32 px, averaged in overlap, when max(H,W) > 512",\n'
        '        },',
        "hat")
    # --- empty_cache after every crop (HAT only) ---
    src = replace_once(src,
        '            failed.append({"file": name, "error": repr(exc)})\n'
        '            note(f"FAIL {name}: {exc!r}")\n'
        '    status = {',
        '            failed.append({"file": name, "error": repr(exc)})\n'
        '            note(f"FAIL {name}: {exc!r}")\n'
        '        if torch.cuda.is_available():\n'
        '            torch.cuda.empty_cache()\n'
        '    status = {',
        "hat")
    return src


def build_realesrgan():
    src = open(os.path.join(SRC, "realesrgan", "script.py")).read()
    src = common_driver_edits(src, "realesrgan")
    old = (
        '    weights = os.path.join(ctx.workdir, "RealESRGAN_x4plus.pth")\n'
        '    ctx.download(\n'
        '        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"\n'
        '        "RealESRGAN_x4plus.pth",\n'
        '        weights,\n'
        '        min_bytes=50_000_000,\n'
        '    )'
    )
    new = attached_first(old,
        "RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "hr-rerun-w-realesrgan", "realesrgan")
    new = new.replace(
        '    attached = ctx.find_attached_weight(',
        '    # Rerun: prefer the attached weight dataset (sha256 4fa0d389...682f1,\n'
        '    # 67040989 bytes); official GitHub release is fallback only.\n'
        '    attached = ctx.find_attached_weight(', 1)
    src = replace_once(src, old, new, "realesrgan")
    return src


def build_ldl():
    src = open(os.path.join(SRC, "ldl", "script.py")).read()
    src = common_driver_edits(src, "ldl")
    old = (
        '    weights = os.path.join(ctx.workdir, "net_g_DF2K_RRDB+LDL.pth")\n'
        '    ctx.download_gdrive("12Vj98wPd5N2H9mghS8fBpMQNvL-Vv35F", weights, min_bytes=50_000_000)'
    )
    new = (
        '    weights = os.path.join(ctx.workdir, "net_g_DF2K_RRDB+LDL.pth")\n'
        '    # Rerun: prefer the attached weight dataset (sha256 5eafbbb4...ca8d5,\n'
        '    # 66919232 bytes); official Drive file is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        '        "net_g_DF2K_RRDB+LDL.pth",\n'
        '        "5eafbbb4842deec44cf9dbb8216c8bb4236ca7a502c8dfaeb403b8ef09cca8d5",\n'
        '        50_000_000,\n'
        '        "hr-rerun-w-ldl",\n'
        '    )\n'
        '    if attached is not None:\n'
        '        weights = attached\n'
        '    else:\n'
        '        ctx.download_gdrive("12Vj98wPd5N2H9mghS8fBpMQNvL-Vv35F", weights, min_bytes=50_000_000)'
    )
    src = replace_once(src, old, new, "ldl")
    return src


BUILDERS = {
    "edsr": build_edsr,
    "rcan": build_rcan,
    "swinir": build_swinir,
    "hat": build_hat,
    "realesrgan": build_realesrgan,
    "ldl": build_ldl,
}

METADATA = {
    "edsr": ("erilsanjayatif2023/hr-rerun-edsr-x4", "hr rerun edsr x4",
             ["erilsanjayatif2023/hr-rerun-crops-286", "erilsanjayatif2023/hr-rerun-w-edsr"]),
    "rcan": ("erilsanjayatif2023/hr-rerun-rcan-x4", "hr rerun rcan x4",
             ["erilsanjayatif2023/hr-rerun-crops-286", "erilsanjayatif2023/hr-rerun-w-rcan"]),
    "swinir": ("erilsanjayatif2023/hr-rerun-swinir-x4", "hr rerun swinir x4",
               ["erilsanjayatif2023/hr-rerun-crops-286", "erilsanjayatif2023/hr-rerun-w-swinir"]),
    "hat": ("erilsanjayatif2023/hr-rerun-hat-x4", "hr rerun hat x4",
            ["erilsanjayatif2023/hr-rerun-crops-286", "erilsanjayatif2023/hr-rerun-w-hat"]),
    "realesrgan": ("uverstiffilm/hr-rerun-realesrgan-x4", "hr rerun realesrgan x4",
                   ["uverstiffilm/hr-rerun-crops-286", "uverstiffilm/hr-rerun-w-realesrgan"]),
    "ldl": ("uverstiffilm/hr-rerun-ldl-x4", "hr rerun ldl x4",
            ["uverstiffilm/hr-rerun-crops-286", "uverstiffilm/hr-rerun-w-ldl"]),
}


def main():
    for model, builder in BUILDERS.items():
        script = builder()
        assert "/vol" not in script, f"{model}: stray /vol path!"
        assert "!= 176" not in script and "expected 176" not in script, f"{model}: leftover 176 logic!"
        assert "286" in script, f"{model}: missing 286 expectation"
        outdir = os.path.join(DST, model)
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "script.py"), "w") as fh:
            fh.write(script)
        kid, title, sources = METADATA[model]
        meta = {
            "id": kid,
            "title": title,
            "code_file": "script.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_internet": "true",
            "dataset_sources": sources,
            "competition_sources": [],
            "kernel_sources": [],
        }
        with open(os.path.join(outdir, "kernel-metadata.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
            fh.write("\n")
        print(f"built {model}: {len(script.splitlines())} lines -> {outdir}")


if __name__ == "__main__":
    main()
