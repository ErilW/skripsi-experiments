#!/usr/bin/env python3
"""Build the ablation Kaggle kernels from the rerun (26 Nov) kernel scripts.

Grid (GAS Eril 26 Nov 23:37 WIB, SCOPE BARU Eril 23:48 WIB — 4x TIDAK diulang,
baseline 4x sudah ada dari re-run 26 Nov):
  Skala langsung: 2x, 3x (semua kamera, 286 crop).
  Cascaded: 8x = 2x lalu 4x (tahap-2 x4-on-x2); 16x = 4x lalu 4x (tahap-2
  x4-on-x4, input = output 4x re-run yang SUDAH ADA di sr_out_new/<model>/).
  HAT  S/M/L  x 2/3               (6 kernel) + x4-on-x2 (3) + x4-on-x4 (1, M saja)
  EDSR baseline/full x 2/3       (4 kernel) + x4-on-x2 (2) + x4-on-x4 (1, full saja)
  Real-ESRGAN x2plus x2          (1 kernel) + x4plus x4-on-x2 (1) + x4-on-x4 (1)
  Total: 20 kernel. (x3 GAN: TIDAK ADA bobot publik; anime_6B: hanya x4,
  jadi tidak ada kernel x2/x3/8x/16x untuk anime.)
  Prioritas runner: (1) 2x+3x medium semua kamera, (2) 8x, (3) 16x,
  (4) ringan/berat. "Medium" = tier re-run (HAT-M, EDSR-full, GAN-x4plus).

Sources (never modified):
  ~/workspace/hr_test_20261125_rerun/kernels_kaggle/{edsr,hat,realesrgan}/script.py
Outputs:
  ~/workspace/hr_test_20261126_ablasi/kernels_kaggle/<kernel-name>/
    script.py + kernel-metadata.json
Weight identities come from dl_tmp/hashes.tsv (fresh downloads, official
sources) plus the three locally verified rerun weights. A kernel is built
only when its weight's sha256 is known; missing sha256 -> kernel SKIPPED
and listed at the end (never build with an unpinned weight).
"""
import json
import os
import sys

BASE = os.path.expanduser("~/workspace/hr_test_20261126_ablasi")
RERUN = os.path.expanduser("~/workspace/hr_test_20261125_rerun/kernels_kaggle")
DST = os.path.join(BASE, "kernels_kaggle")
DL = os.path.join(BASE, "dl_tmp")

# Locally verified rerun weights (STATE.md / LAPORAN_AKHIR.md §5).
LOCAL = {
    "HAT_SRx4_ImageNet-pretrain.pth": (
        85137601,
        "4ee053c42461187846dc0e93aa5abd34591c0725a8e044a59000e92ee215e833"),
    "EDSR_x4.pt": (
        172402339,
        "9e3f53d1f93235ec7cf77660f2b69b2d013e88aa03f3d67d505c0fc6ef12d5b7"),
    "RealESRGAN_x4plus.pth": (
        67040989,
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
}


def load_hashes():
    table = dict(LOCAL)
    path = os.path.join(DL, "hashes.tsv")
    if os.path.exists(path):
        for line in open(path):
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 4:
                fname, size, digest, _src = parts
                table[fname] = (int(size), digest)
    return table


HASHES = load_hashes()

# ---------------------------------------------------------------- HAT ---
HAT_GDRIVE = {
    "HAT-S_SRx2.pth": "1Y7-3IgWfIAui9BMQIsFT9CzZXVMlx__e",
    "HAT-S_SRx3.pth": "1yBoJkvvvQ5GcPxV8cF0z6KGgOF5pMclX",
    "HAT-S_SRx4.pth": "1YvU9PF1XqlP8TVzH7P0bg-YlfP1TKDPC",
    "HAT_SRx2_ImageNet-pretrain.pth": "11WDyK4MMcRapHs_aKJKHaYAFsb29SoCw",
    "HAT_SRx3_ImageNet-pretrain.pth": "1ugC8yyya4Gcvlo01rfGYRFjcpXJ-U-Sm",
    "HAT_SRx4_ImageNet-pretrain.pth": "1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI",
    "HAT-L_SRx2_ImageNet-pretrain.pth": "16xtMezHvckdWEuSiOxcO-dgOlsI0rEUg",
    "HAT-L_SRx3_ImageNet-pretrain.pth": "1f0iVM1coyVx5KffUYWw9g4JB1IG0QCEc",
    "HAT-L_SRx4_ImageNet-pretrain.pth": "1uefIctjoNE3Tg6GTzelesTTshVogQdUf",
}
# tier -> (weight filename template, embed_dim, compress, squeeze, depths, heads)
HAT_TIERS = {
    "s": ("HAT-S_SRx{scale}.pth", 144, 24, 24, [6, 6, 6, 6, 6, 6]),
    "m": ("HAT_SRx{scale}_ImageNet-pretrain.pth", 180, 3, 30, [6, 6, 6, 6, 6, 6]),
    "l": ("HAT-L_SRx{scale}_ImageNet-pretrain.pth", 180, 3, 30,
          [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]),
}
HAT_TIER_NAME = {"s": "HAT-S", "m": "HAT", "l": "HAT-L"}

# --------------------------------------------------------------- EDSR ---
# (filename, direct URL, n_resblocks, n_feats, min_bytes)
EDSR_VARIANTS = {
    ("baseline", 2): ("edsr_baseline_x2-1bc95232.pt",
                      "https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x2-1bc95232.pt",
                      16, 64, 5_000_000),
    ("baseline", 3): ("edsr_baseline_x3-abf2a44e.pt",
                      "https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x3-abf2a44e.pt",
                      16, 64, 5_000_000),
    ("baseline", 4): ("edsr_baseline_x4-6b446fab.pt",
                      "https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt",
                      16, 64, 5_000_000),
    ("full", 2): ("edsr_x2-0edfb8a3.pt",
                  "https://cv.snu.ac.kr/research/EDSR/models/edsr_x2-0edfb8a3.pt",
                  32, 256, 100_000_000),
    ("full", 3): ("edsr_x3-ea3ef2c6.pt",
                  "https://cv.snu.ac.kr/research/EDSR/models/edsr_x3-ea3ef2c6.pt",
                  32, 256, 100_000_000),
    ("full", 4): ("EDSR_x4.pt",
                  "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt",
                  32, 256, 100_000_000),
}

# --------------------------------------------------------- Real-ESRGAN ---
# (filename, URL, num_block) — RRDBNet 64 feat, 32 grow_ch for all three.
GAN_VARIANTS = {
    "x4plus": ("RealESRGAN_x4plus.pth",
               "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
               23),
    "x2plus": ("RealESRGAN_x2plus.pth",
               "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
               23),
    "anime-6b": ("RealESRGAN_x4plus_anime_6B.pth",
                 "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                 6),
}
GAN_SCALE = {"x4plus": 4, "x2plus": 2, "anime-6b": 4}


def replace_once(text, old, new, where):
    assert text.count(old) == 1, (
        f"{where}: pattern not found exactly once: {old[:80]!r} "
        f"(count={text.count(old)})")
    return text.replace(old, new)


def common_driver_edits(text, scale, where):
    """Shared edits for the driver-based scripts (hat, realesrgan).

    Scope baru 23:48 WIB: 286 crop semua kamera (sama seperti re-run),
    jadi pengecekan 286 dipertahankan; hanya skala + label misi yang diubah.
    """
    text = replace_once(text,
        '"""Batch x4 super-resolution over the 286 rerun hole crops (webcam 176 + HP 110).',
        f'"""Batch x{scale} super-resolution over the 286 ablation hole crops (webcam 176 + HP 110).',
        where)
    return text


def split_setup(text, marker):
    """Split a driver script into (driver, setup) at the setup header."""
    idx = text.find(marker)
    assert idx > 0, f"setup marker not found: {marker[:60]!r}"
    return text[:idx], text[idx:]


def write_kernel(name, script, account, crops_ds, weight_ds, kernel_sources=None):
    assert "/vol" not in script, f"{name}: stray /vol path!"
    assert "expected 286 crops" in script, f"{name}: missing 286 expectation"
    assert "expected 176 crops" not in script, f"{name}: leftover 176 expectation!"
    outdir = os.path.join(DST, name)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "script.py"), "w") as fh:
        fh.write(script)
    kid = f"{account}/{name}"
    meta = {
        "id": kid,
        "title": name.replace("hr-ablasi-", "hr ablasi ").replace("-", " "),
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [s for s in [crops_ds, weight_ds] if s],
        "competition_sources": [],
        "kernel_sources": kernel_sources or [],
    }
    with open(os.path.join(outdir, "kernel-metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    print(f"built {name}: {len(script.splitlines())} lines -> {outdir}")
    return kid


def build_hat(tier, scale, stage2=None):
    """stage2: None = direct x{scale}; 'x2' = tahap-2 x4-on-x2 (8x);
    'x4' = tahap-2 x4-on-x4 (16x, input = output 4x re-run)."""
    fname_tmpl, embed, compress, squeeze, depths = HAT_TIERS[tier]
    fname = fname_tmpl.format(scale=scale)
    if fname not in HASHES:
        return None, f"no verified sha256 for {fname}"
    size, sha = HASHES[fname]
    gdrive = HAT_GDRIVE[fname]
    tier_name = HAT_TIER_NAME[tier]
    name = (f"hr-ablasi-hat-{tier}-x{scale}-on-{stage2}" if stage2
            else f"hr-ablasi-hat-{tier}-x{scale}")
    if stage2 == "x2":
        display = f"{tier_name}-x{scale} (tahap-2 cascaded 8x, input = output x2)"
    elif stage2 == "x4":
        display = f"{tier_name}-x{scale} (tahap-2 cascaded 16x, input = output 4x re-run)"
    else:
        display = f"{tier_name}-x{scale}"
    src = open(os.path.join(RERUN, "hat", "script.py")).read()
    src = common_driver_edits(src, scale, name)
    driver, setup = split_setup(src, "# ---------------------------------------------------------------------------\n# HAT")
    heads = str(depths).replace("6", "6")  # num_heads mirrors depths length
    setup = replace_once(setup,
        "# HAT (XPixelGroup/HAT @ e76bed7, release era 2023-04-28)",
        f"# HAT ablation {display} (XPixelGroup/HAT @ e76bed7)\n# Weight: {fname} (official Drive folder 1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0)",
        name)
    old_w = (
        '    weights = os.path.join(ctx.workdir, "HAT_SRx4_ImageNet-pretrain.pth")\n'
        '    # Rerun: prefer the attached weight dataset (sha256 4ee053c4...e833,\n'
        '    # 85137601 bytes); official Drive file is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        '        "HAT_SRx4_ImageNet-pretrain.pth",\n'
        '        "4ee053c42461187846dc0e93aa5abd34591c0725a8e044a59000e92ee215e833",\n'
        '        50_000_000,\n'
        '        "hr-rerun-w-hat",\n'
        '    )'
    )
    new_w = (
        f'    weights = os.path.join(ctx.workdir, "{fname}")\n'
        f'    # Ablation: prefer the attached weight dataset (sha256 {sha[:12]}...,\n'
        f'    # {size} bytes); official Drive file is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        f'        "{fname}",\n'
        f'        "{sha}",\n'
        '        50_000_000,\n'
        f'        "hr-ablasi-w-hat-{tier}",\n'
        '    )'
    )
    setup = replace_once(setup, old_w, new_w, name)
    setup = replace_once(setup,
        '        ctx.download_gdrive("1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI", weights, min_bytes=50_000_000)',
        f'        ctx.download_gdrive("{gdrive}", weights, min_bytes=50_000_000)',
        name)
    setup = replace_once(setup, "    model = hat_mod.HAT(\n        upscale=4,",
                         f"    model = hat_mod.HAT(\n        upscale={scale},", name)
    setup = replace_once(setup, "        compress_ratio=3,", f"        compress_ratio={compress},", name)
    setup = replace_once(setup, "        squeeze_factor=30,", f"        squeeze_factor={squeeze},", name)
    setup = replace_once(setup, "        depths=[6, 6, 6, 6, 6, 6],",
                         f"        depths={depths},", name)
    setup = replace_once(setup, "        embed_dim=180,", f"        embed_dim={embed},", name)
    setup = replace_once(setup, "        num_heads=[6, 6, 6, 6, 6, 6],",
                         f"        num_heads={[6] * len(depths)},", name)
    # parametrize the scale in forward_full / forward (was hardcoded 4)
    setup = setup.replace("return out[:, :, : 4 * h, : 4 * w]",
                          f"return out[:, :, : {scale} * h, : {scale} * w]")
    setup = setup.replace("(tensor.shape[0], tensor.shape[1], 4 * h, 4 * w),",
                          f"(tensor.shape[0], tensor.shape[1], {scale} * h, {scale} * w),")
    setup = setup.replace("(1, 1, 4 * h, 4 * w), dtype=tensor.dtype, device=tensor.device",
                          f"(1, 1, {scale} * h, {scale} * w), dtype=tensor.dtype, device=tensor.device")
    setup = setup.replace("out[:, :, 4 * y0:4 * y1, 4 * x0:4 * x1] += tile_out",
                          f"out[:, :, {scale} * y0:{scale} * y1, {scale} * x0:{scale} * x1] += tile_out")
    setup = setup.replace("weight[:, :, 4 * y0:4 * y1, 4 * x0:4 * x1] += 1.0",
                          f"weight[:, :, {scale} * y0:{scale} * y1, {scale} * x0:{scale} * x1] += 1.0")
    setup = setup.replace("the result is exactly 4H x 4W.",
                          f"the result is exactly {scale}H x {scale}W.")
    setup = setup.replace(
        '"""Rerun: tile large inputs so IP17 crops (up to 864 px, 4x output\n'
        '        up to 3456 px) no longer OOM on a 16 GB Kaggle GPU.',
        f'"""Ablation: tile large inputs (crops up to 864 px, x{scale}\n'
        '        output up to {864 * scale} px; cascaded tahap-2 inputs up to 3456 px)\n'
        '        so large outputs no longer OOM on a 16 GB Kaggle GPU.')
    setup = setup.replace("4H x 4W", f"{scale}H x {scale}W")
    setup = replace_once(setup, '        "name": "HAT",',
                         f'        "name": "{tier_name}-x{scale}' + (f'-on-{stage2}' if stage2 else '') + '",', name)
    if scale != 4:
        assert "4 * h" not in setup and "4 * w" not in setup, f"{name}: leftover hardcoded 4x in HAT setup"
    script = driver + setup
    return script, None


def build_edsr(tier, scale, stage2=None):
    """stage2: None = direct x{scale}; 'x2' = tahap-2 x4-on-x2 (8x);
    'x4' = tahap-2 x4-on-x4 (16x, input = output 4x re-run)."""
    fname, url, n_blocks, n_feats, min_bytes = EDSR_VARIANTS[(tier, scale)]
    if fname not in HASHES:
        return None, f"no verified sha256 for {fname}"
    size, sha = HASHES[fname]
    name = (f"hr-ablasi-edsr-{tier}-x{scale}-on-{stage2}" if stage2
            else f"hr-ablasi-edsr-{tier}-x{scale}")
    src = open(os.path.join(RERUN, "edsr", "script.py")).read()
    src = replace_once(src,
        '"""EDSR x4 inference over the 286 rerun hole crops (webcam 176 + HP 110).',
        f'"""EDSR-{tier} x{scale} inference over the 286 ablation hole crops (webcam 176 + HP 110).',
        name)
    src = src.replace("upscale every crop PNG attached through the input dataset by 4x and",
                      f"upscale every crop PNG attached through the input dataset by {scale}x and")
    src = src.replace('"""Return the local path of EDSR_x4.pt, downloading it if needed."""',
                      f'"""Return the local path of {fname}, downloading it if needed."""')
    src = replace_once(src,
        '  3. build the full-size EDSR (32 blocks, 256 feats, res_scale 0.1),',
        f'  3. build the EDSR-{tier} model ({n_blocks} blocks, {n_feats} feats, res_scale 0.1),',
        name)
    src = replace_once(src,
        'WEIGHTS_DIRECT_URL = "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt"\n'
        '# Pinned official weight identity (verified against the local copy):\n'
        'WEIGHTS_FILENAME = "EDSR_x4.pt"\n'
        'WEIGHTS_DATASET = "hr-rerun-w-edsr"\n'
        'WEIGHTS_SHA256 = "9e3f53d1f93235ec7cf77660f2b69b2d013e88aa03f3d67d505c0fc6ef12d5b7"\n'
        'WEIGHTS_MIN_BYTES = 100_000_000  # local verified size 172402339 bytes',
        f'WEIGHTS_DIRECT_URL = "{url}"\n'
        '# Pinned official weight identity (verified against the downloaded/local copy):\n'
        f'WEIGHTS_FILENAME = "{fname}"\n'
        f'WEIGHTS_DATASET = "hr-ablasi-w-edsr-{tier}"\n'
        f'WEIGHTS_SHA256 = "{sha}"\n'
        f'WEIGHTS_MIN_BYTES = {min_bytes}  # verified size {size} bytes',
        name)
    src = replace_once(src, '    target = os.path.join(WORKDIR, "EDSR_x4.pt")',
                       '    target = os.path.join(WORKDIR, WEIGHTS_FILENAME)', name)
    src = replace_once(src,
        '    if os.path.exists(target) and os.path.getsize(target) > 100_000_000:\n        return target',
        '    if os.path.exists(target) and os.path.getsize(target) > WEIGHTS_MIN_BYTES:\n        return target',
        name)
    # drop the model_pytorch.tar fallback (it only ever yields EDSR_x4.pt,
    # wrong for every scale/tier except full-x4); direct URL stays.
    tar_block = (
        '    tar_path = os.path.join(WORKDIR, "model_pytorch.tar")\n'
        '    for attempt in range(1, 5):\n'
        '        try:\n'
        '            shell(["wget", "-q", "-O", tar_path, WEIGHTS_TAR_URL])\n'
        '            if os.path.getsize(tar_path) > 400_000_000:\n'
        '                with tarfile.open(tar_path) as tar:\n'
        '                    for member in tar.getmembers():\n'
        '                        if os.path.basename(member.name) == "EDSR_x4.pt":\n'
        '                            member.name = os.path.basename(member.name)\n'
        '                            tar.extract(member, WORKDIR)\n'
        '                            break\n'
        '                if os.path.exists(target):\n'
        '                    return target\n'
        '            note(f"tar attempt {attempt}: unexpected content, retrying")\n'
        '        except Exception as exc:  # noqa: BLE001\n'
        '            note(f"tar attempt {attempt} failed: {exc}")\n'
        '        time.sleep(5)\n'
        '    note("falling back to the direct official weights file")\n'
    )
    src = replace_once(src, tar_block,
                       '    note("attached weight not found; downloading the direct official weights file")\n',
                       name)
    src = replace_once(src,
        '            if os.path.getsize(target) > 100_000_000:\n                return target',
        '            if os.path.getsize(target) > WEIGHTS_MIN_BYTES:\n                return target',
        name)
    src = replace_once(src, "        n_resblocks=32,\n        n_feats=256,",
                       f"        n_resblocks={n_blocks},\n        n_feats={n_feats},", name)
    src = replace_once(src, "        scale=[4],", f"        scale=[{scale}],", name)
    src = replace_once(src, "        out = upscale_tiled(model, tensor)",
                       f"        out = upscale_tiled(model, tensor, scale={scale})", name)
    # FIX stride-0 (27 Nov 2026, kernel v2): upscale_tiled rekursi tile
    # 256->128->64 dengan overlap tetap 32 membuat stride = 64-2*32 = 0,
    # lalu range(0, h, 0) crash (2 crop X3 L05 di EDSR-full 8x, input 1496px).
    # Perbaikan: overlap ikut mengecil saat tile mengecil + stride di-floor
    # ke >= 1, jadi stride tidak pernah 0. Tile awal 256/overlap 32 untuk
    # crop normal TIDAK berubah; model, bobot, dan ukuran tile awal sama.
    src = replace_once(src,
        "    stride = tile - 2 * overlap\n",
        "    # FIX v2 (27 Nov 2026): overlap tidak boleh >= tile/2, kalau tidak\n"
        "    # stride = tile - 2*overlap <= 0 dan range(0, h, stride) crash\n"
        "    # (terjadi di tile=64/overlap=32 pada 2 crop X3 L05 di EDSR-full 8x).\n"
        "    # Kecilkan overlap mengikuti tile; stride di-floor ke >= 1.\n"
        "    overlap = min(overlap, (tile - 1) // 2)\n"
        "    stride = max(1, tile - 2 * overlap)\n",
        name)
    src = replace_once(src,
        "                if tile <= 64:\n"
        "                    raise\n"
        "                torch.cuda.empty_cache()\n"
        '                note(f"tile OOM at {tile}px, retrying at {tile // 2}px")\n'
        "                return upscale_tiled(model, tensor, scale, tile // 2, overlap)",
        "                if tile <= 32:\n"
        "                    raise\n"
        "                torch.cuda.empty_cache()\n"
        '                note(f"tile OOM at {tile}px, retrying at {tile // 2}px")\n'
        "                # FIX v2: overlap ikut mengecil (32->16->8->4) supaya\n"
        "                # stride tile berikutnya tetap > 0 (64px/overlap 8 -> stride 48).\n"
        "                return upscale_tiled(model, tensor, scale, tile // 2, max(1, overlap // 2))",
        name)
    # Scope baru 23:48 WIB: 286 crop semua kamera — pengecekan 286 re-run
    # dipertahankan apa adanya (tidak diubah ke 176).
    src = replace_once(src, '        "model": "EDSR",',
                       f'        "model": "EDSR-{tier}-x{scale}' + (f'-on-{stage2}' if stage2 else '') + '",', name)
    if stage2 == "x2":
        src = src.replace(
            f'"""EDSR-{tier} x{scale} inference over the 286 ablation hole crops (webcam 176 + HP 110).',
            f'"""EDSR-{tier} x{scale} inference (TAHAP-2 cascaded 8x: input = output of the x2 kernel, same filenames).')
    elif stage2 == "x4":
        src = src.replace(
            f'"""EDSR-{tier} x{scale} inference over the 286 ablation hole crops (webcam 176 + HP 110).',
            f'"""EDSR-{tier} x{scale} inference (TAHAP-2 cascaded 16x: input = output 4x re-run, same filenames).')
    return src, None


def build_gan(variant, stage2=None):
    """stage2: None = direct x{scale}; 'x2' = tahap-2 x4-on-x2 (8x);
    'x4' = tahap-2 x4-on-x4 (16x, input = output 4x re-run)."""
    fname, url, n_blocks = GAN_VARIANTS[variant]
    scale = GAN_SCALE[variant]
    if fname not in HASHES:
        return None, f"no verified sha256 for {fname}"
    size, sha = HASHES[fname]
    name = (f"hr-ablasi-realesrgan-{variant}-x{scale}-on-{stage2}" if stage2
            else f"hr-ablasi-realesrgan-{variant}-x{scale}")
    src = open(os.path.join(RERUN, "realesrgan", "script.py")).read()
    src = common_driver_edits(src, scale, name)
    driver, setup = split_setup(src, "# ---------------------------------------------------------------------------\n# Real-ESRGAN")
    setup = replace_once(setup,
        "# Real-ESRGAN (xinntao/Real-ESRGAN @ 2ed9863, tag v0.1.1, 2021-07-25)",
        f"# Real-ESRGAN ablation {variant} x{scale} (xinntao/Real-ESRGAN @ 2ed9863)\n# Weight: {fname} ({size} bytes, sha256 {sha[:12]}...)",
        name)
    setup = setup.replace("23 blocks,\n# 32 growth, scale 4)",
                          f"{n_blocks} blocks,\n# 32 growth, scale {scale})")
    setup = setup.replace("RealESRGAN_x4plus.pth (official GitHub release v0.1.0)",
                          f"{fname} (official GitHub release)")
    old_w = (
        '    # Rerun: prefer the attached weight dataset (sha256 4fa0d389...682f1,\n'
        '    # 67040989 bytes); official GitHub release is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        '        "RealESRGAN_x4plus.pth",\n'
        '        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",\n'
        '        50_000_000,\n'
        '        "hr-rerun-w-realesrgan",\n'
        '    )\n'
        '    if attached is not None:\n'
        '        weights = attached\n'
        '    else:\n'
        '            weights = os.path.join(ctx.workdir, "RealESRGAN_x4plus.pth")\n'
        '            ctx.download(\n'
        '                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"\n'
        '                "RealESRGAN_x4plus.pth",\n'
        '                weights,\n'
        '                min_bytes=50_000_000,\n'
        '            )'
    )
    new_w = (
        f'    # Ablation: prefer the attached weight dataset (sha256 {sha[:12]}...,\n'
        f'    # {size} bytes); official GitHub release is fallback only.\n'
        '    attached = ctx.find_attached_weight(\n'
        f'        "{fname}",\n'
        f'        "{sha}",\n'
        '        1_000_000,\n'
        '        "hr-ablasi-w-realesrgan",\n'
        '    )\n'
        '    if attached is not None:\n'
        '        weights = attached\n'
        '    else:\n'
        f'        weights = os.path.join(ctx.workdir, "{fname}")\n'
        '        ctx.download(\n'
        f'            "{url}",\n'
        '            weights,\n'
        '            min_bytes=1_000_000,\n'
        '        )'
    )
    setup = replace_once(setup, old_w, new_w, name)
    setup = replace_once(setup,
        "    model = rrdb_mod.RRDBNet(\n        num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4\n    )",
        f"    model = rrdb_mod.RRDBNet(\n        num_in_ch=3, num_out_ch=3, num_feat=64, num_block={n_blocks}, num_grow_ch=32, scale={scale}\n    )",
        name)
    # Tiled forward (new for ablation): RRDBNet has no padding requirement,
    # but a cascaded tahap-2 input can be ~1728 px wide (x2 output of an
    # 864 px IP17 crop) or ~3456 px (4x re-run output) -> 4x output up to
    # ~13824 px. Tile 256/overlap 32, averaged in overlap, when
    # max(H,W) > 512 — same scheme as the rerun HAT tiling.
    tiling_fn = f'''
    def forward(tensor):
        """Ablation: full-frame forward for small inputs; tiled forward
        (tile 256 px, overlap 32 px, averaged in overlap) when
        max(H, W) > 512, so cascaded tahap-2 inputs do not OOM. The
        result is exactly {scale}H x {scale}W."""
        h, w = tensor.shape[2], tensor.shape[3]
        if max(h, w) <= 512:
            return model(tensor)
        tile, overlap = 256, 32
        out = torch.zeros(
            (tensor.shape[0], tensor.shape[1], {scale} * h, {scale} * w),
            dtype=tensor.dtype, device=tensor.device,
        )
        weight = torch.zeros(
            (1, 1, {scale} * h, {scale} * w), dtype=tensor.dtype, device=tensor.device
        )

        def _starts(length):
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
                tile_out = model(tensor[:, :, y0:y1, x0:x1])
                out[:, :, {scale} * y0:{scale} * y1, {scale} * x0:{scale} * x1] += tile_out
                weight[:, :, {scale} * y0:{scale} * y1, {scale} * x0:{scale} * x1] += 1.0
                del tile_out
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return out / weight

'''
    setup = replace_once(setup,
        '    return {\n        "name": "Real-ESRGAN",',
        tiling_fn + '    return {\n        "name": "Real-ESRGAN-' + variant + f'-x{scale}' + (f'-on-{stage2}' if stage2 else '') + '",',
        name)
    setup = replace_once(setup,
        '        "report": report,\n        "range": 1.0,\n    }',
        '        "report": report,\n'
        '        "forward": forward,\n'
        '        "range": 1.0,\n'
        '        "extra": {\n'
        f'            "arch": "RRDBNet 64 feat, {n_blocks} blocks, 32 grow_ch, scale {scale}",\n'
        '            "tiling": "tile 256 px, overlap 32 px, averaged in overlap, when max(H,W) > 512",\n'
        '        },\n'
        '    }',
        name)
    if stage2 == "x2":
        setup = setup.replace(
            f"# Real-ESRGAN ablation {variant} x{scale} (xinntao/Real-ESRGAN @ 2ed9863)",
            f"# Real-ESRGAN ablation {variant} x{scale} TAHAP-2 cascaded 8x (input = output of the x2 kernel)")
    elif stage2 == "x4":
        setup = setup.replace(
            f"# Real-ESRGAN ablation {variant} x{scale} (xinntao/Real-ESRGAN @ 2ed9863)",
            f"# Real-ESRGAN ablation {variant} x{scale} TAHAP-2 cascaded 16x (input = output 4x re-run)")
    script = driver + setup
    return script, None


def main():
    skipped = []
    built = []
    # Scope baru 23:48 WIB: dataset crop re-run (286, semua kamera) dipakai
    # ulang — sudah ready di kedua akun, tidak dibuat dataset crop baru.
    crops_eril = "erilsanjayatif2023/hr-rerun-crops-286"
    crops_uver = "uverstiffilm/hr-rerun-crops-286"

    def add(script, err, label, name, account, crops_ds, weight_ds,
            kernel_sources=None):
        if err:
            skipped.append((label, err))
            return
        kid = write_kernel(name, script, account, crops_ds, weight_ds,
                           kernel_sources=kernel_sources)
        built.append(kid)

    # HAT S/M/L x 2/3, lalu tahap-2 x4-on-x2 (8x) tiap tier,
    # dan x4-on-x4 (16x) hanya medium (input 4x re-run hanya ada untuk M).
    for tier in ("s", "m", "l"):
        for scale in (2, 3):
            script, err = build_hat(tier, scale)
            add(script, err, f"hat-{tier}-x{scale}",
                f"hr-ablasi-hat-{tier}-x{scale}", "erilsanjayatif2023",
                crops_eril, f"erilsanjayatif2023/hr-ablasi-w-hat-{tier}")
        script, err = build_hat(tier, 4, stage2="x2")
        add(script, err, f"hat-{tier}-x4-on-x2",
            f"hr-ablasi-hat-{tier}-x4-on-x2", "erilsanjayatif2023",
            None, f"erilsanjayatif2023/hr-ablasi-w-hat-{tier}",
            kernel_sources=[f"erilsanjayatif2023/hr-ablasi-hat-{tier}-x2"])
    script, err = build_hat("m", 4, stage2="x4")
    add(script, err, "hat-m-x4-on-x4",
        "hr-ablasi-hat-m-x4-on-x4", "erilsanjayatif2023",
        None, "erilsanjayatif2023/hr-ablasi-w-hat-m",
        kernel_sources=["erilsanjayatif2023/hr-rerun-hat-x4"])

    # EDSR baseline/full x 2/3, lalu tahap-2 x4-on-x2 (8x) tiap tier,
    # dan x4-on-x4 (16x) hanya full (input 4x re-run hanya ada untuk full).
    for tier in ("baseline", "full"):
        for scale in (2, 3):
            script, err = build_edsr(tier, scale)
            add(script, err, f"edsr-{tier}-x{scale}",
                f"hr-ablasi-edsr-{tier}-x{scale}", "erilsanjayatif2023",
                crops_eril, f"erilsanjayatif2023/hr-ablasi-w-edsr-{tier}")
        script, err = build_edsr(tier, 4, stage2="x2")
        add(script, err, f"edsr-{tier}-x4-on-x2",
            f"hr-ablasi-edsr-{tier}-x4-on-x2", "erilsanjayatif2023",
            None, f"erilsanjayatif2023/hr-ablasi-w-edsr-{tier}",
            kernel_sources=[f"erilsanjayatif2023/hr-ablasi-edsr-{tier}-x2"])
    script, err = build_edsr("full", 4, stage2="x4")
    add(script, err, "edsr-full-x4-on-x4",
        "hr-ablasi-edsr-full-x4-on-x4", "erilsanjayatif2023",
        None, "erilsanjayatif2023/hr-ablasi-w-edsr-full",
        kernel_sources=["erilsanjayatif2023/hr-rerun-edsr-x4"])

    # Real-ESRGAN: hanya x2plus-x2 langsung (x3 TIDAK ADA bobot; anime_6B
    # hanya x4 sehingga tidak punya kaki 2x/3x). Tahap-2 x4plus: 8x dari
    # output x2plus, 16x dari output 4x re-run.
    script, err = build_gan("x2plus")
    add(script, err, "realesrgan-x2plus-x2",
        "hr-ablasi-realesrgan-x2plus-x2", "uverstiffilm",
        crops_uver, "uverstiffilm/hr-ablasi-w-realesrgan")
    script, err = build_gan("x4plus", stage2="x2")
    add(script, err, "realesrgan-x4plus-x4-on-x2",
        "hr-ablasi-realesrgan-x4plus-x4-on-x2", "uverstiffilm",
        None, "uverstiffilm/hr-ablasi-w-realesrgan",
        kernel_sources=["uverstiffilm/hr-ablasi-realesrgan-x2plus-x2"])
    script, err = build_gan("x4plus", stage2="x4")
    add(script, err, "realesrgan-x4plus-x4-on-x4",
        "hr-ablasi-realesrgan-x4plus-x4-on-x4", "uverstiffilm",
        None, "uverstiffilm/hr-ablasi-w-realesrgan",
        kernel_sources=["uverstiffilm/hr-rerun-realesrgan-x4"])

    print(f"\nBUILT {len(built)} kernels")
    for kid in built:
        print(f"  {kid}")
    if skipped:
        print(f"SKIPPED {len(skipped)} (no verified weight — NOT a failure, see weights.md):")
        for n, e in skipped:
            print(f"  {n}: {e}")
    else:
        print("SKIPPED none")


if __name__ == "__main__":
    main()
