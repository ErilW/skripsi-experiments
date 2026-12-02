#!/usr/bin/env python3
"""Cari box tiap crop RAW di foto penuhnya.

Strategi:
- HP (IP17/X3/X7): box dari manifest terverifikasi (manifest_crops_ip17.json,
  manifest_crops_hp.json) — dicek spot-check via template matching
  (3 crop acak per kamera harus cocok persis).
- Webcam (1080/2K/4K/720/44cm): template matching TM_SQDIFF (exact -> 0).
  Foto webcam <= 4K sehingga ini cepat.

Output: boxes.csv — camera,photo_id,hole_id,fname,x,y,size,match_min,cx,cy
cx,cy = pusat box (= pusat lubang terdeteksi semula, +-0.5 px).
"""
import csv, json, os, random, sys
import cv2
sys.path.insert(0, "/home/hatch/workspace/calib_layers")
from common import WS, PHOTOS, crop_path, photo_path

OUT = "/home/hatch/workspace/calib_layers/boxes.csv"

def list_crops():
    crops = []
    plat = os.path.join(WS, "skripsi-clean/data/plat")
    for cam in sorted(os.listdir(plat)):
        d = os.path.join(plat, cam)
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.endswith(".png"):
                continue
            stem = fname[:-4]
            hole = stem.rsplit("_", 1)[1]
            rest = stem[: -len(hole) - 1]
            photo_id = rest.split("_", 1)[1].lstrip("0") or "0"
            crops.append({"camera": cam, "photo_id": photo_id,
                          "hole_id": hole, "fname": fname})
    d44 = os.path.join(WS, "exp_30nov/data/44cm/crops")
    for fname in sorted(os.listdir(d44)):
        if not fname.endswith(".png"):
            continue
        stem = fname[:-4]
        hole = stem.rsplit("_", 1)[1]
        rest = stem[: -len(hole) - 1]
        photo_id = rest.split("_", 1)[1].lstrip("0") or "0"
        crops.append({"camera": "webcam_4K_44cm", "photo_id": photo_id,
                      "hole_id": hole, "fname": fname})
    return crops

def load_manifests():
    man = {}
    for p in ["hr_test_20261121_hp/manifest_crops_ip17.json",
              "hr_test_20261121_hp/manifest_crops_hp.json"]:
        m = json.load(open(os.path.join(WS, p)))
        for c in m["crops"]:
            man[c["crop_id"]] = c
    return man

def main():
    crops = list_crops()
    man = load_manifests()
    print(f"n_crops={len(crops)} manifest_hp={len(man)}", flush=True)
    photos = {}
    rows, bad = [], []
    rng = random.Random(20261202)
    # spot-check: 3 crop acak per kamera HP
    hp_crops = [c for c in crops if c["camera"] in ("IP17", "X3", "X7")]
    spot = []
    for cam in ("IP17", "X3", "X7"):
        cc = [c for c in hp_crops if c["camera"] == cam]
        spot.extend(rng.sample(cc, min(3, len(cc))))
    for c in spot:
        photo = cv2.imread(photo_path(c["camera"], c["photo_id"]), cv2.IMREAD_GRAYSCALE)
        crop = cv2.imread(crop_path(c["camera"], c["fname"]), cv2.IMREAD_GRAYSCALE)
        res = cv2.matchTemplate(photo, crop, cv2.TM_SQDIFF_NORMED)
        mn, _, mnloc, _ = cv2.minMaxLoc(res)
        mb = man[c["fname"][:-4]]["box"]
        ok = (list(mnloc) + [crop.shape[0]] == mb) and mn < 1e-4
        print(f"  SPOT {c['fname']}: match_min={mn:.6f} at={mnloc} manifest={mb} -> {'OK' if ok else 'MISMATCH!'}", flush=True)
        if not ok:
            bad.append(c["fname"])
    for c in crops:
        cid = c["fname"][:-4]
        if cid in man:
            x, y, w = man[cid]["box"]
            rows.append({"camera": c["camera"], "photo_id": c["photo_id"],
                         "hole_id": c["hole_id"], "fname": c["fname"],
                         "x": x, "y": y, "size": w, "match_min": 0.0,
                         "cx": x + w / 2.0, "cy": y + w / 2.0,
                         "source": "manifest"})
            continue
        key = (c["camera"], c["photo_id"])
        if key not in photos:
            p = cv2.imread(photo_path(c["camera"], c["photo_id"]), cv2.IMREAD_GRAYSCALE)
            assert p is not None, f"photo tidak terbaca: {key}"
            photos[key] = p
        crop = cv2.imread(crop_path(c["camera"], c["fname"]), cv2.IMREAD_GRAYSCALE)
        assert crop is not None, f"crop tidak terbaca: {c['fname']}"
        h, w = crop.shape
        assert h == w, f"crop tidak bujur sangkar: {c['fname']} {crop.shape}"
        res = cv2.matchTemplate(photos[key], crop, cv2.TM_SQDIFF)
        mn, _, mnloc, _ = cv2.minMaxLoc(res)
        x, y = mnloc
        rows.append({"camera": c["camera"], "photo_id": c["photo_id"],
                     "hole_id": c["hole_id"], "fname": c["fname"],
                     "x": x, "y": y, "size": w, "match_min": round(float(mn), 3),
                     "cx": x + w / 2.0, "cy": y + w / 2.0,
                     "source": "match"})
        if mn > 1.0:
            bad.append((c["fname"], mn))
    rows.sort(key=lambda r: (r["camera"], int(r["photo_id"]), r["hole_id"]))
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print(f"boxes -> {OUT} n={len(rows)} bad={bad}", flush=True)

if __name__ == "__main__":
    main()
