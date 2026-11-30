#!/usr/bin/env python3
"""Unduh semua data + bobot ke data/ (idempotent, aman diulang).

Sumber (lihat config.py LINKS):
- Bundle Drive Eril (286 crop + 3 bobot x4): dicoba lewat gdown.
  File Drive ini TIDAK PUBLIK (dicek 27 Nov 2026) — gdown hanya jalan
  bila Eril mengubah sharing jadi "siapa saja yang punya link".
  Kalau gagal, script mencetak cara download manual yang jelas.
- Bobot HF (EDSR baseline x2/x3/x4): link resolve langsung.
- Bobot SNU (EDSR full x2/x3/x4): server resmi EDSR-PyTorch.
- Bobot HAT S/M (Google Drive resmi): link drive.usercontent.
- Bobot Real-ESRGAN x4: GitHub release resmi.

Semua file yang sudah ada + SHA cocok dilewati (tidak diunduh ulang).
Link TIDAK TERVERIFIKASI tidak pernah diunduh diam-diam.

Pemakaian:
    python fetch_data.py            # semua (crop + semua bobot)
    python fetch_data.py --crops    # hanya crop (dari bundle Drive)
    python fetch_data.py --weights  # hanya bobot
    python fetch_data.py --check    # cek apa yang sudah ada / kurang
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url, dest, expect_sha=None, expect_size=None):
    """Unduh url -> dest (urllib, tanpa login). Return True bila OK.

    Diulang 2x bila gagal (proxy egress VM ini lambat/flaky).
    """
    import time
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expect_sha and sha256_of(dest) == expect_sha:
            print(f"  ada + SHA cocok: {dest.name} (lewati)", flush=True)
            return True
        if expect_size and dest.stat().st_size == expect_size and not expect_sha:
            print(f"  ada + ukuran cocok: {dest.name} (lewati)", flush=True)
            return True
        print(f"  ada tapi tidak cocok, unduh ulang: {dest.name}", flush=True)
    for attempt in (1, 2):
        print(f"  unduh (coba {attempt}/2) {url} -> {dest}", flush=True)
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, \
                    open(dest, "wb") as f:
                got = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                print(f"    diterima {got} byte", flush=True)
        except Exception as e:  # noqa: BLE001 - coba lagi sekali
            print(f"  GAGAL coba {attempt}: {e}", flush=True)
            if dest.exists() and dest.stat().st_size == 0:
                dest.unlink()
            if attempt == 1:
                time.sleep(10)
                continue
            return False
        if expect_sha and sha256_of(dest) != expect_sha:
            print(f"  GAGAL: SHA tidak cocok untuk {dest.name}", flush=True)
            return False
        if expect_size and dest.stat().st_size != expect_size:
            print(f"  GAGAL: ukuran {dest.stat().st_size} != {expect_size}",
                  flush=True)
            return False
        print(f"  OK: {dest.name} ({dest.stat().st_size} byte)", flush=True)
        return True
    return False


def distribute_crops():
    """Pindahkan crop hasil ekstrak ke data/plat/<kamera>/.

    Bundle Drive berisi crop FLAT di data/crops/ (286 file, tanpa folder
    per kamera) di bawah folder atas 'data/' — setelah extractall ke
    data/, file mendarat di data/data/crops/. Tanpa ini, hitungan crop
    di data/plat/ tetap 0 dan run_all.py SKIP 98/98 (28 Nov 2026).
    """
    prefix_to_cam = {
        "1080": "webcam_1080",
        "2K": "webcam_2K",
        "4K": "webcam_4K",
        "720": "webcam_720",
        "IP17": "IP17",
        "X3": "X3",
        "X7": "X7",
    }
    moved = 0
    for png in sorted(config.DATA_DIR.rglob("*.png")):
        if png.parent.parent == config.PLAT_DIR:
            continue  # sudah di tempat yang benar
        prefix = png.name.split("_", 1)[0]
        cam = prefix_to_cam.get(prefix)
        if cam is None:
            continue
        dest_dir = config.PLAT_DIR / cam
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / png.name
        if dest.exists():
            png.unlink()
            continue
        png.rename(dest)
        moved += 1
    if moved:
        print(f"  pindah {moved} crop ke data/plat/<kamera>/")
    return moved


def fetch_crops():
    """Crop 286 dari bundle Drive (gdown) atau manual."""
    print("== Crop (286) ==")
    have = sum(len(list((config.PLAT_DIR / c).glob("*.png")))
               for c in config.CAMERAS)
    if have == config.N_CROPS_TOTAL:
        print(f"  sudah lengkap: {have}/{config.N_CROPS_TOTAL} crop")
        return True
    bundle = config.LINKS["drive_bundle"]
    print(f"  crop di lokal: {have}/{config.N_CROPS_TOTAL} — coba bundle Drive")
    try:
        import gdown
    except ImportError:
        print("  gdown belum terpasang (pip install -r requirements.txt)")
        print_manual_crops()
        return False
    tmp_zip = config.DATA_DIR / bundle["name"]
    url = f"https://drive.google.com/uc?id={bundle['file_id']}"
    print(f"  gdown {url}")
    try:
        gdown.download(url, str(tmp_zip), quiet=False)
    except Exception as e:  # noqa: BLE001
        print(f"  gdown GAGAL: {e}")
        print_manual_crops()
        return False
    if not tmp_zip.exists() or tmp_zip.stat().st_size < 1_000_000:
        print("  gdown gagal (file kecil/tidak ada) — kemungkinan file "
              "Drive belum publik.")
        print_manual_crops()
        return False
    print(f"  ekstrak {tmp_zip} -> {config.DATA_DIR}/")
    with zipfile.ZipFile(tmp_zip) as z:
        z.extractall(config.DATA_DIR)
    tmp_zip.unlink()
    distribute_crops()
    have = sum(len(list((config.PLAT_DIR / c).glob("*.png")))
               for c in config.CAMERAS)
    print(f"  crop sekarang: {have}/{config.N_CROPS_TOTAL}")
    if have != config.N_CROPS_TOTAL:
        print("  PERINGATAN: jumlah crop belum 286 — cek isi zip.")
        return False
    return True


def print_manual_crops():
    b = config.LINKS["drive_bundle"]
    print("  CARA MANUAL (bundle Drive belum publik):")
    print(f"  1. Buka Drive, cari file '{b['name']}'")
    print("     (atau minta Eril ubah sharing jadi 'siapa saja yang "
          "punya link')")
    print("  2. Download, lalu ekstrak ke folder data/ di repo ini,")
    print("     sehingga ada data/plat/<kamera>/*.png (286 crop)")
    print("     dan data/models/ (3 bobot x4).")
    print("  3. Jalankan lagi: python fetch_data.py --check")


def fetch_weights():
    """Semua bobot TERVERIFIKASI di config.LINKS."""
    print("== Bobot ==")
    ok_all = True
    for key in ("edsr_baseline_x2", "edsr_baseline_x3", "edsr_baseline_x4",
                "edsr_full_x2", "edsr_full_x3", "edsr_full_x4",
                "hat_S_x4", "hat_M_x4_imagenet", "realesrgan_x4",
                "vapsr_x4"):
        link = config.LINKS[key]
        if link["status"] != "verified" or not link.get("url"):
            print(f"  SKIP {key}: tidak terverifikasi")
            ok_all = False
            continue
        dest = config.MODELS_DIR / link["dest"]
        ok = download_url(link["url"], dest,
                          expect_sha=link.get("sha256"),
                          expect_size=link.get("size"))
        ok_all = ok_all and ok
    # File lokal HAT DF2K (dari bundle Drive, bukan unduhan langsung).
    local_hat = config.MODELS_DIR / config.LINKS["hat_M_x4_df2k"]["dest"]
    if local_hat.exists():
        print(f"  ada: {local_hat.name} (varian DF2K, dari bundle Drive)")
    else:
        print(f"  belum ada: {local_hat.name} (ikut bundle Drive, "
              f"lihat --crops)")
    # Yang tidak terverifikasi: laporkan, jangan unduh.
    print("== Tidak terverifikasi (TIDAK diunduh) ==")
    for key in ("hat_L_x4", "hat_x2_x3", "realesrgan_x2_x3"):
        link = config.LINKS[key]
        print(f"  {key}: {link['note']}")
        if link.get("folder"):
            print(f"    folder resmi: {link['folder']}")
    return ok_all


def check_consistency():
    """Cek angka config lawan file data (GT + kalibrasi)."""
    print("== Cek konsistensi config vs file data ==")
    ok = True
    gt_txt = {}
    try:
        for line in open(config.GT_FILE):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tag, val = line.split()
            gt_txt[int(tag[1:])] = float(val)
    except FileNotFoundError:
        print(f"  {config.GT_FILE} tidak ada (jalanin fetch dulu)")
        return False
    if gt_txt != config.GT:
        print(f"  GT TIDAK COCOK: {config.GT_FILE} vs config.py!")
        ok = False
    else:
        print(f"  GT cocok: {len(gt_txt)} lubang")
    try:
        import yaml
    except ImportError:
        print("  pyyaml belum terpasang — lewati cek kalibrasi")
        return ok
    for cam, info in config.CAMERAS.items():
        yf = config.CALIBS_DIR / f"{cam}.yaml"
        if not yf.exists():
            print(f"  {yf} tidak ada")
            ok = False
            continue
        mm = yaml.safe_load(open(yf))["mm_per_px"]
        if abs(mm - config.MM_PER_PX[info["calib"]]) > 1e-9:
            print(f"  kalibrasi {cam} TIDAK COCOK: {mm} vs "
                  f"{config.MM_PER_PX[info['calib']]}")
            ok = False
    if ok:
        print("  kalibrasi cocok: 7 kamera")
    return ok


def check_status():
    """Cek apa yang sudah ada / kurang (tanpa mengunduh).

    Bobot yang SHA-nya dikenal di config.LINKS ikut dicek SHA-nya
    (bukan cuma keberadaan file) — file yang SHA-nya salah dilaporkan
    KURANG/SHA SALAH supaya fetch_data.py --weights mengunduh ulang.
    """
    print("== Status data/ ==")
    have = sum(len(list((config.PLAT_DIR / c).glob("*.png")))
               for c in config.CAMERAS)
    print(f"  crop: {have}/{config.N_CROPS_TOTAL}")
    sha_by_dest = {link["dest"]: link["sha256"]
                   for link in config.LINKS.values()
                   if link.get("status") == "verified"
                   and link.get("sha256") and link.get("dest")}
    weights_ok = True
    for (model, tier, scale), rel in sorted(config.WEIGHT_FILES.items()):
        p = config.MODELS_DIR / rel
        tag = f"{model} {tier or '-'} x{scale}"
        if not p.exists():
            print(f"  bobot {tag:22s} KURANG  {rel}")
            weights_ok = False
            continue
        expect_sha = sha_by_dest.get(rel)
        if expect_sha is None:
            print(f"  bobot {tag:22s} ADA (SHA tidak dikenal)  {rel}")
            continue
        if sha256_of(p) == expect_sha:
            print(f"  bobot {tag:22s} ADA + SHA cocok  {rel}")
        else:
            print(f"  bobot {tag:22s} ADA tapi SHA SALAH  {rel}")
            weights_ok = False
    check_consistency()
    return have == config.N_CROPS_TOTAL and weights_ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crops", action="store_true", help="hanya crop")
    p.add_argument("--weights", action="store_true", help="hanya bobot")
    p.add_argument("--check", action="store_true", help="cek saja")
    args = p.parse_args()
    if args.check:
        return 0 if check_status() else 1
    if not args.crops and not args.weights:
        args.crops = args.weights = True
    ok = True
    if args.crops:
        ok = fetch_crops() and ok
    if args.weights:
        ok = fetch_weights() and ok
    check_consistency()
    print("SELESAI" if ok else "SELESAI DENGAN YANG KURANG (lihat di atas)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
