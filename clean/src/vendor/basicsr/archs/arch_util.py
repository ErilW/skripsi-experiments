"""Stub minimal basicsr.archs.arch_util.

hat_arch.py hanya memakai to_2tuple dan trunc_normal_.
"""
import math

import torch


def to_2tuple(x):
    if isinstance(x, (list, tuple)):
        return tuple(x)
    return (x, x)


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Isi tensor dengan truncated normal (salinan perilaku torch)."""
    with torch.no_grad():
        # Algoritma sederhana: sample normal lalu clip + resample yang keluar.
        tmp = tensor.new_empty(tensor.shape).normal_(mean=mean, std=std)
        mask = (tmp < a) | (tmp > b)
        while mask.any():
            tmp[mask] = tmp.new_empty(mask.sum()).normal_(mean=mean, std=std)
            mask = (tmp < a) | (tmp > b)
        tensor.copy_(tmp)
    return tensor
