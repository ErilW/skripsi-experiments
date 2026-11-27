"""Modal app for SR re-run 2026-11-25 (worker-1).

Volume sr-rerun-20261125 layout:
  /crops/webcam/*.png, /crops/hp/*.png   (286 crops)
  /<weights files>, /<*_repo>            (uploaded once, local verified)
  /scripts/<model>.py                    (adapted Kaggle kernels)
  /out/<model>/                          (PNG outputs + status.json)
Run: ~/workspace/sr-app/modal.sh run ~/workspace/hr_test_20261125_rerun/modal_app.py::run_model_a10g --model edsr
Smoke: add --only 4K_001046_L01.png,IP17_1795257144834_L01.png
"""
import os
import subprocess
import sys

import modal

VOL = modal.Volume.from_name("sr-rerun-20261125", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget")
    .pip_install(
        "torch==2.14.1",
        "torchvision==0.29.1",
        "timm==1.0.30",
        "einops==0.8.2",
        "gdown==6.4.1",
        "numpy",
        "pillow",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
)

app = modal.App("sr-rerun-20261125", image=image)


def _gpu(name: str):
    # Modal 1.6.1: GPU is a plain string, e.g. "A10G" / "A100-40GB".
    return name


def _run(model: str, only: str):
    script = f"/vol/scripts/{model}.py"
    assert os.path.exists(script), f"missing script {script}"
    env = dict(os.environ)
    if only:
        env["SR_ONLY"] = only
    print(f"MODEL={model} ONLY={only!r} script={script}", flush=True)
    r = subprocess.run(
        [sys.executable, script], env=env, cwd="/vol",
    )
    print(f"exit_code={r.returncode}", flush=True)
    st = f"/vol/out/{model}/status.json"
    if os.path.exists(st):
        print(open(st).read()[:2000], flush=True)
    else:
        print("WARNING: no status.json at " + st, flush=True)
    try:
        VOL.commit()
    except Exception as exc:  # noqa: BLE001
        print(f"volume commit note: {exc!r}", flush=True)
    return r.returncode


@app.function(volumes={"/vol": VOL}, gpu="A10G", timeout=7200)
def run_model_a10g(model: str, only: str = ""):
    return _run(model, only)


@app.function(volumes={"/vol": VOL}, gpu="A100-40GB", timeout=7200)
def run_model_a100(model: str, only: str = ""):
    return _run(model, only)
