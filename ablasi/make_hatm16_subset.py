#!/usr/bin/env python3
"""Bangun kernel subset HAT-M 16x (pola ONLY_CROPS seperti v2 EDSR 8x).

Dipakai Koordinator-2 setelah output parsial kernel HAT-M 16x yang dibatalkan
batas waktu (~12 jam) selesai diunduh ke sr_out/hr-ablasi-hat-m-x4-on-x4/.

  python3 make_hatm16_subset.py [--max-per-kernel N]

- Daftar lengkap 286 crop diambil dari sr_out/hr-ablasi-hat-m-x4-on-x2/output/
  (nama file output = nama file input, skrip kernel menyimpan nama identik).
- Selesai = PNG yang ada di sr_out/hr-ablasi-hat-m-x4-on-x4/output/.
- Sisa dibagi per scope: webcam (nama diawali digit) vs HP (IP17/X3/X7).
  Bila satu scope > max-per-kernel (default 150), dipecah lagi per kamera.
- Setiap subset ditulis ke kernels_kaggle/hr-ablasi-hat-m-x4-on-x4-v2[-<scope>]/
  berisi script.py (salinan skrip asli + ONLY_CROPS) dan kernel-metadata.json.
- TIDAK mengubah skrip asli, bobot, atau logika eksperimen.
"""
import argparse
import json
import os
import shutil
import sys

MISSION = os.path.dirname(os.path.abspath(__file__))
FULL_DIR = os.path.join(MISSION, "sr_out", "hr-ablasi-hat-m-x4-on-x2", "output")
PARTIAL_DIR = os.path.join(MISSION, "sr_out", "hr-ablasi-hat-m-x4-on-x4", "output")
SRC_DIR = os.path.join(MISSION, "kernels_kaggle", "hr-ablasi-hat-m-x4-on-x4")
BASE_ID = "erilsanjayatif2023/hr-ablasi-hat-m-x4-on-x4"


def scope_of(name):
    return "webcam" if name[0].isdigit() else "hp"


def camera_of(name):
    if name[0].isdigit():
        return name.split("_")[0]  # 001046 / 1080 / 720 / 2K / 4K prefix
    return name.split("_")[0]  # IP17 / X3 / X7


def build_subset(names, suffix, model_name):
    dst = os.path.join(MISSION, "kernels_kaggle",
                       f"hr-ablasi-hat-m-x4-on-x4-v2{suffix}")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(SRC_DIR, "script.py")) as fh:
        src = fh.read()

    only = ",\n    ".join(f'"{n}"' for n in sorted(names))
    only_block = (
        "# v2 SUBSET (Koordinator-2): hanya crop yang belum selesai di kernel\n"
        "# HAT-M 16x asli yang dibatalkan batas waktu ~12 jam Kaggle. Framework\n"
        "# kernel tidak punya mekanisme subset, jadi daftar ini di-hardcode;\n"
        "# crop yang sudah jadi di output parsial TIDAK diulang.\n"
        f"ONLY_CROPS = frozenset({{\n    {only},\n}})\n\n\n"
        "def list_crops():\n"
        "    found = []\n"
        "    for path in glob.glob(\"/kaggle/input/**/*.png\", recursive=True):\n"
        "        if os.path.basename(path) in ONLY_CROPS:\n"
        "            found.append(path)\n"
        "    return sorted(found)\n"
    )
    old_list = '''def list_crops():
    found = []
    for path in glob.glob("/kaggle/input/**/*.png", recursive=True):
        if "_L" in os.path.basename(path):
            found.append(path)
    return sorted(found)'''
    assert old_list in src, "list_crops asli tidak ditemukan (skrip berubah?)"
    src = src.replace(old_list, only_block)
    old_warn = '''    if len(crops) != 286:
        note(f"WARNING: expected 286 crops, found {len(crops)}")'''
    assert old_warn in src, "peringatan jumlah crop tidak ditemukan"
    src = src.replace(old_warn,
                      '''    if len(crops) != len(ONLY_CROPS):
        note(f"WARNING: expected {len(ONLY_CROPS)} crops (v2 subset), found {len(crops)}")''')
    old_name = '"name": "HAT-x4-on-x4",'
    assert old_name in src, "nama model di setup() tidak ditemukan"
    src = src.replace(old_name, f'"name": "{model_name}",', 1)
    with open(os.path.join(dst, "script.py"), "w") as fh:
        fh.write(src)

    with open(os.path.join(SRC_DIR, "kernel-metadata.json")) as fh:
        meta = json.load(fh)
    meta["id"] = BASE_ID + f"-v2{suffix}"
    meta["title"] = f"hr ablasi hat m x4 on x4 v2{suffix.replace('-', ' ')}"
    with open(os.path.join(dst, "kernel-metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-kernel", type=int, default=150)
    args = ap.parse_args()

    full = sorted(n for n in os.listdir(FULL_DIR) if n.endswith(".png"))
    assert len(full) == 286, f"daftar lengkap: {len(full)} PNG, bukan 286"
    done = set(n for n in os.listdir(PARTIAL_DIR) if n.endswith(".png")) \
        if os.path.isdir(PARTIAL_DIR) else set()
    remaining = [n for n in full if n not in done]
    print(f"full=286 done={len(done)} remaining={len(remaining)}")
    if not remaining:
        print("SEMUA SELESAI — tidak ada subset.")
        return 0

    groups = {}
    for n in remaining:
        groups.setdefault(scope_of(n), []).append(n)
    subsets = []  # (suffix, model_name, names)
    for scope in ("webcam", "hp"):
        names = sorted(groups.get(scope, []))
        if not names:
            continue
        if len(names) <= args.max_per_kernel:
            subsets.append((f"-{scope}", f"HAT-x4-on-x4-v2-{scope}", names))
        else:
            by_cam = {}
            for n in names:
                by_cam.setdefault(camera_of(n), []).append(n)
            for cam, cnames in sorted(by_cam.items()):
                subsets.append((f"-{scope}-{cam}",
                                f"HAT-x4-on-x4-v2-{scope}-{cam}",
                                sorted(cnames)))
    for suffix, model_name, names in subsets:
        dst = build_subset(names, suffix, model_name)
        print(f"subset {suffix}: {len(names)} crop -> {dst}")
        print(f"  push: kaggle kernels push -p kernels_kaggle/"
              f"hr-ablasi-hat-m-x4-on-x4-v2{suffix}")
    print("URUTAN: push subset satu per satu (1 slot GPU kosong per giliran), "
          "gabung tiap output ke sr_out/hr-ablasi-hat-m-x4-on-x4/output/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
