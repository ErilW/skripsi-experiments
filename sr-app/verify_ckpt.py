import torch, sys
from pathlib import Path

M = Path('/home/hatch/workspace/sr-app/models')

def info(name, sd):
    n = sum(p.numel() for p in sd.values())
    print(f'  params: {n/1e6:.2f}M | tensors: {len(sd)}')
    ks = list(sd.keys())
    print(f'  sample keys: {ks[0]}, {ks[len(ks)//2]}, {ks[-1]}')

def load(p):
    d = torch.load(p, map_location='cpu', weights_only=False)
    if isinstance(d, dict):
        for k in ('params', 'params_ema', 'state_dict', 'model', 'net'):
            if k in d:
                print(f'  wrapped in key: {k}')
                return d[k]
    return d

for f in ['RealESRNet_x4plus.pth', 'SwinIR-S_x4.pth', 'MambaIR_lightSR4.pth', 'spsr.pth']:
    print(f'[{f}]')
    try:
        sd = load(M / f)
        info(f, sd)
    except Exception as e:
        print(f'  ERROR: {type(e).__name__}: {str(e)[:200]}')
    print()

print('[edsr/pytorch_model.bin]')
try:
    sd = load(M / 'edsr' / 'pytorch_model.bin')
    info('edsr', sd)
except Exception as e:
    print(f'  ERROR: {type(e).__name__}: {str(e)[:200]}')
