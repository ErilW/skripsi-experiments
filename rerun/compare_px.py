#!/usr/bin/env python3
"""Pixel-compare new Kaggle SR output vs old output (same filename).
Usage: compare_px.py <model> [n_sample]
Prints per-file max/mean abs diff for a deterministic sample across sources.
"""
import sys, os
import numpy as np
from PIL import Image

MODEL = sys.argv[1]
NEW_DIR = sys.argv[3] if len(sys.argv) > 3 else MODEL.lower()
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
NEW = os.path.expanduser(f"~/workspace/hr_test_20261125_rerun/sr_out_new/{NEW_DIR}/output")
OLD_SOURCES = [
    os.path.expanduser(f"~/workspace/hr_test_20261119/mission_fullgrid/citra/{MODEL}/"),
    os.path.expanduser(f"~/workspace/hr_test_20261121_hp/sr_out/{MODEL}/"),
    os.path.expanduser(f"~/workspace/hr_test_20261121_hp/sr_out_ip17/{MODEL}/"),
]

def load(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.int16)

new_files = sorted(f for f in os.listdir(NEW) if f.endswith(".png"))
print(f"new files: {len(new_files)} in {NEW}")
# deterministic sample: spread across sorted list
idx = sorted(set([round(i * (len(new_files) - 1) / max(N - 1, 1)) for i in range(N)])) if len(new_files) > 1 else [0]
worst_max, worst_mean = 0, 0.0
compared = 0
for i in idx:
    fn = new_files[i]
    old = None
    for src in OLD_SOURCES:
        p = os.path.join(src, fn)
        if os.path.exists(p):
            old = p
            break
    if old is None:
        print(f"{fn}: NO OLD MATCH (new-only file)")
        continue
    a, b = load(os.path.join(NEW, fn)), load(old)
    if a.shape != b.shape:
        print(f"{fn}: SHAPE MISMATCH new {a.shape} vs old {b.shape} ({old})")
        continue
    d = np.abs(a - b)
    print(f"{fn}: max={int(d.max())} mean={float(d.mean()):.4f} shape={a.shape} old={old}")
    worst_max = max(worst_max, int(d.max()))
    worst_mean = max(worst_mean, float(d.mean()))
    compared += 1
print(f"compared={compared} worst_max={worst_max} worst_mean={worst_mean:.4f}")
