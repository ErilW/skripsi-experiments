#!/usr/bin/env python3
"""Push port lapis 4 (koreksi bias scale2) ke ErilW/measurement
branch redesign-3-tahap sebagai SATU commit terpisah.

File yang masuk (dari ~/workspace/calib_layers/app_redesign/):
  core/bias_correction.py, core/bias_correction_scale2.json (baru)
  core/calibration_manager.py, ui3/tahap2_pengukuran.py (diubah)
  test_bias_correction.py, seed_bias_correction.py (baru, root)
Mekanisme: Git Data API + base_tree (seperti push_paper10.py).
Abort bila repo tidak private. TIDAK menyentuh skripsi-clean /
skripsi-experiments / luffy-ai-dev.
"""
import base64, json, os, sys, urllib.request, urllib.error

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry, ensure_allowed_url

CRED = "custom.github-eril"
HOST = "api.github.com"
REPO = "ErilW/measurement"
BRANCH = "redesign-3-tahap"
SRC = os.path.expanduser("~/workspace/calib_layers/app_redesign")
FILES = ["core/bias_correction.py", "core/bias_correction_scale2.json",
         "core/calibration_manager.py", "ui3/tahap2_pengukuran.py",
         "test_bias_correction.py", "seed_bias_correction.py"]
MESSAGE = ("lapis4: koreksi bias kalibrasi scale2 (bias = a + b*GT) sebagai "
           "opsi profil, default MATI\n\n"
           "- core/bias_correction.py + bias_correction_scale2.json: rumus + "
           "tabel (a,b) per kamera/mode/metode (fit OLS paper10, RAW_x1 + "
           "BICUBIC_x4_TUNED + EDSR_x4; held-out EDSR_x4 ZERNIKE_LS 280/330)\n"
           "- core/calibration_manager.py: field bias_corr_* di "
           "CalibrationProfile (default enabled=False)\n"
           "- ui3/tahap2_pengukuran.py: terapkan koreksi setelah diameter "
           "terpilih (fail-closed bila metode/mode tak cocok atau nominal "
           "kosong); nilai mentah disimpan di diameter_mm_raw; checkbox S4\n"
           "- test_bias_correction.py (14 cek, semua OK) + "
           "seed_bias_correction.py (isi (a,b) profil dari tabel)\n"
           "Belum terverifikasi end-to-end di PC (load .pth diblokir di VM); "
           "aktivasi oleh Eril di PC-nya.")

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")

SURR = None

def api(method, path, data=None):
    url = f"https://{HOST}{path}"
    ensure_allowed_url(url, [HOST])
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("User-Agent", "curl/8.0")
    req.add_header("Authorization", f"Bearer {SURR}")
    req.add_header("Accept", "application/vnd.github+json")
    if body:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code} on {method} {path}: {e.read().decode()[:300]}")
        raise

def main():
    global SURR
    SURR = dynamic_credential_entry(CRED)["surrogate"]
    _, repo = api("GET", f"/repos/{REPO}")
    print("repo:", repo["full_name"], "private:", repo["private"])
    if not repo["private"]:
        raise SystemExit("ABORT: repo tidak private, jangan push")
    _, ref = api("GET", f"/repos/{REPO}/git/ref/heads/{BRANCH}")
    head = ref["object"]["sha"]
    print("head:", head[:8])
    _, commit = api("GET", f"/repos/{REPO}/git/commits/{head}")
    base_tree = commit["tree"]["sha"]
    tree = []
    for rel in FILES:
        with open(os.path.join(SRC, rel), "rb") as f:
            content = base64.b64encode(f.read()).decode()
        _, blob = api("POST", f"/repos/{REPO}/git/blobs",
                      {"content": content, "encoding": "base64"})
        tree.append({"path": rel, "mode": "100644", "type": "blob", "sha": blob["sha"]})
        print(f"  blob {rel} {blob['sha'][:8]}")
    _, tree_obj = api("POST", f"/repos/{REPO}/git/trees",
                      {"base_tree": base_tree, "tree": tree})
    print("new tree:", tree_obj["sha"][:8])
    _, new_commit = api("POST", f"/repos/{REPO}/git/commits",
                        {"message": MESSAGE, "tree": tree_obj["sha"],
                         "parents": [head]})
    print("new commit:", new_commit["sha"])
    api("PATCH", f"/repos/{REPO}/git/refs/heads/{BRANCH}", {"sha": new_commit["sha"]})
    print("PUSH COMPLETE:", new_commit["sha"])

if __name__ == "__main__":
    main()
