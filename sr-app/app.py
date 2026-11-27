"""SRVision backend: 5-model super-resolution web API (x4)."""
import io
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from PIL import Image
import numpy as np

import sr_models

torch.set_num_threads(2)

app = FastAPI(title='SRVision')
_loaded = {}   # key -> model
_failed = {}   # key -> error message

TILE = 128
OVERLAP = 16
MAX_SIDE = 384  # cap LR input on longest side (CPU safety)


def get_model(key):
    if key not in sr_models.MODELS:
        raise HTTPException(400, f'unknown model: {key}')
    if sr_models.MODELS[key].get('unavailable'):
        raise HTTPException(503, f"model unavailable: {sr_models.MODELS[key]['unavailable']}")
    if key in _failed:
        raise HTTPException(503, f'model unavailable: {_failed[key]}')
    if key not in _loaded:
        try:
            m = sr_models.MODELS[key]['loader']()
            m.eval()
            _loaded[key] = m
        except Exception as e:
            _failed[key] = str(e)[:200]
            raise HTTPException(503, f'model unavailable: {_failed[key]}')
    return _loaded[key]


@torch.no_grad()
def inference_tiled(model, img, scale=4):
    """img: (1,3,h,w) float32 in [0,1]. Returns (1,3,h*4,w*4)."""
    _, _, h, w = img.shape
    pad_h = (TILE - h % TILE) % TILE
    pad_w = (TILE - w % TILE) % TILE
    if pad_h or pad_w:
        img = F.pad(img, (0, pad_w, 0, pad_h), mode='replicate')
    _, _, H, W = img.shape
    out = torch.zeros(1, 3, H * scale, W * scale)
    weight = torch.zeros(1, 1, H * scale, W * scale)
    stride = TILE - OVERLAP
    ys = list(range(0, H - OVERLAP, stride))
    xs = list(range(0, W - OVERLAP, stride))
    for y in ys:
        for x_ in xs:
            y2, x2 = min(y + TILE, H), min(x_ + TILE, W)
            y1, x1 = max(y2 - TILE, 0), max(x2 - TILE, 0)
            tile = img[:, :, y1:y2, x1:x2]
            r = model(tile)
            if isinstance(r, tuple):
                r = r[1] if len(r) > 1 else r[0]
            r = r.clamp(0, 1)
            oy1, ox1 = y1 * scale, x1 * scale
            oy2, ox2 = oy1 + r.shape[2], ox1 + r.shape[3]
            out[:, :, oy1:oy2, ox1:ox2] += r
            weight[:, :, oy1:oy2, ox1:ox2] += 1
    out = out / weight.clamp(min=1e-6)
    return out[:, :, :h * scale, :w * scale]


@app.get('/api/models')
def list_models():
    items = []
    for key, m in sr_models.MODELS.items():
        if m.get('unavailable'):
            status, err = 'error', m['unavailable']
        else:
            status = 'loaded' if key in _loaded else ('error' if key in _failed else 'ready')
            err = _failed.get(key)
        items.append({
            'key': key, 'name': m['name'], 'desc': m['desc'],
            'scale': m['scale'], 'status': status, 'error': err,
        })
    return {'models': items}


@app.post('/api/upscale')
async def upscale(model: str = Form(...), image: UploadFile = File(...)):
    t0 = time.time()
    net = get_model(model)
    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw)).convert('RGB')
    except Exception:
        raise HTTPException(400, 'file bukan gambar yang valid')
    if max(pil.size) > MAX_SIDE:
        r = MAX_SIDE / max(pil.size)
        pil = pil.resize((int(pil.width * r), int(pil.height * r)), Image.LANCZOS)
    arr = np.array(pil).astype(np.float32) / 255.0
    inp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    try:
        out = inference_tiled(net, inp, scale=sr_models.MODELS[model]['scale'])
    except Exception as e:
        raise HTTPException(500, f'inference gagal: {str(e)[:200]}')
    out = (out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format='PNG')
    buf.seek(0)
    dt = time.time() - t0
    headers = {
        'X-Elapsed': f'{dt:.1f}',
        'X-Input-Size': f'{pil.width}x{pil.height}',
        'X-Output-Size': f'{out.shape[1]}x{out.shape[0]}',
    }
    return StreamingResponse(buf, media_type='image/png', headers=headers)


@app.get('/', response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / 'frontend.html').read_text()


@app.get('/api/health')
def health():
    return {'ok': True}
