"""Adapt Kaggle kernel scripts to Modal volume layout. Reads ORIGINAL kernels,
writes adapted copies to modal_scripts/. Originals untouched."""
import pathlib, re
SRC = pathlib.Path.home()/"workspace/hr_test_20261119/mission_fullgrid/kernels"
DST = pathlib.Path.home()/"workspace/hr_test_20261125_rerun/modal_scripts"
DST.mkdir(parents=True, exist_ok=True)
MODELS = ["edsr","rcan","swinir","hat","realesrgan","ldl"]

ONLY_FILTER = '''
    _only = os.environ.get("SR_ONLY", "")
    if _only:
        _want = set(_only.split(","))
        crops = [p for p in crops if os.path.basename(p) in _want]
        note(f"SR_ONLY filter: {len(crops)} crops")
'''

for m in MODELS:
    src = (SRC/m/"script.py").read_text()
    s = src
    s = s.replace('WORKDIR = "/kaggle/working"', 'WORKDIR = "/vol"')
    s = s.replace('glob.glob("/kaggle/input/**/*.png", recursive=True)',
                  'glob.glob("/vol/crops/**/*.png", recursive=True)')
    s = s.replace('if len(crops) != 176:', 'if len(crops) != 286:')
    s = s.replace('note(f"WARNING: expected 176 crops, found {len(crops)}")',
                  'note(f"WARNING: expected 286 crops, found {len(crops)}")')
    # per-model output dir
    s = s.replace('OUTDIR = os.path.join(WORKDIR, "output")',
                  f'OUTDIR = os.path.join(WORKDIR, "out", "{m}")')
    # skip downloads when the file is already on the volume (uploaded once)
    s = s.replace('''def download(url, dest, min_bytes=1_000_000, tries=4):
    """Download a file with retries and a size sanity check."""''',
'''def download(url, dest, min_bytes=1_000_000, tries=4):
    """Download a file with retries and a size sanity check."""
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        note(f"download skipped (already on volume): {dest}")
        return dest''')
    s = s.replace('''def download_gdrive(file_id, dest, min_bytes=1_000_000):
    """Download a public Google Drive file by id (via gdown)."""''',
'''def download_gdrive(file_id, dest, min_bytes=1_000_000):
    """Download a public Google Drive file by id (via gdown)."""
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        note(f"gdrive download skipped (already on volume): {dest}")
        return dest''')
    # SR_ONLY smoke filter: insert after every `crops = list_crops()` line
    s = re.sub(r'(    crops = list_crops\(\)\n)', r'\1' + ONLY_FILTER, s)
    # EDSR standalone: its main also uses `crops = list_crops()` (covered above)
    (DST/f"{m}.py").write_text(s)
    print(m, "ok, bytes:", len(s))
print("done")
