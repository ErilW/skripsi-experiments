"""Stub minimal basicsr.utils.registry.

hat_arch.py hanya memakai ARCH_REGISTRY sebagai decorator
(@ARCH_REGISTRY.register()). Implementasi ini cukup untuk itu;
bukan basicsr lengkap.
"""


class _Registry:
    def __init__(self):
        self._map = {}

    def register(self, name=None):
        def deco(cls):
            key = name or cls.__name__
            self._map[key] = cls
            return cls
        return deco

    def get(self, name):
        return self._map[name]


ARCH_REGISTRY = _Registry()
