"""JIT-built CUDA soft rasterizer (csrc/softras.cu). Run inside a VS dev env: scripts\\p2_run.bat works for P3 too.

version 0: one block per 256 consecutive pixels, every face tested; plain atomics in the backward.
version 1 (default): 16x16 pixel tiles with per-tile face culling; warp-reduced atomics in the backward.
version 2: tiles, plain atomics (measures the two changes separately).
"""
import os

import torch
from torch.utils.cpp_extension import load

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc")
_ext = None


def ext():
    global _ext
    if _ext is None and os.environ.get("INGP_PREBUILT"):
        from torch.utils.cpp_extension import _get_build_directory, _import_module_from_library
        _ext = _import_module_from_library("softras_cuda", _get_build_directory("softras_cuda", False), True)
    if _ext is None:
        _ext = load(name="softras_cuda", sources=[os.path.join(_SRC, "softras.cu")],
                    extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math"], verbose=False)
    return _ext


class SoftRasFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fv, colors, H, W, sigma, gamma, eps, znear, zfar, bg, version):
        fv, colors = fv.contiguous(), colors.contiguous()
        out, aux = ext().softras_fwd(fv, colors, H, W, sigma, gamma, eps, znear, zfar, list(bg), version)
        ctx.save_for_backward(fv, colors, out, aux)
        ctx.args = (sigma, gamma, eps, znear, zfar, list(bg), version)
        return out

    @staticmethod
    def backward(ctx, g):
        fv, colors, out, aux = ctx.saved_tensors
        gfv, gcol = ext().softras_bwd(fv, colors, out, aux, g.contiguous(), *ctx.args)
        return gfv, gcol, None, None, None, None, None, None, None, None, None


def soft_rasterize(fv, colors, H, W, sigma=1e-4, gamma=1e-4, eps=1e-3, znear=1.0, zfar=100.0, bg=(0.0, 0.0, 0.0),
                   version=1):
    """Same signature and output as reference.soft_rasterize."""
    return SoftRasFn.apply(fv, colors, H, W, sigma, gamma, eps, znear, zfar, tuple(bg), version)
