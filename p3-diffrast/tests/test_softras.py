"""Soft rasterizer: gradcheck of the PyTorch reference, CUDA kernels vs the reference (forward and gradients against
fp64), and timing.

  scripts\\p2_run.bat p3-diffrast\\tests\\test_softras.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from softras import cuda, reference  # noqa: E402
from softras.mesh import icosphere, look_at_cameras, project  # noqa: E402


VERSIONS = (0, 2, 1)  # v0, tiles, tiles + warp-reduced atomics


def bench(fn, reps=20, warmup=5):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def random_faces(B, F, g, dtype=torch.float32):
    xy = (torch.rand(B, F, 3, 2, generator=g, device="cuda", dtype=dtype) * 2 - 1) * 0.9
    z = 2 + 3 * torch.rand(B, F, 3, 1, generator=g, device="cuda", dtype=dtype)
    return torch.cat([xy, z], -1), torch.rand(B, F, 3, generator=g, device="cuda", dtype=dtype)


def sphere_faces(subdiv, n_views, g):
    v, f = icosphere(subdiv)
    eye, rot = look_at_cameras(n_views)
    fv = project(v * 0.8, eye, rot)[:, f]  # [N, F, 3, 3]
    return fv.contiguous(), torch.rand(n_views, f.shape[0], 3, generator=g, device="cuda")


def gradcheck_reference():
    g = torch.Generator(device="cuda").manual_seed(0)
    fv, col = random_faces(1, 4, g, torch.float64)
    fv.requires_grad_()
    col.requires_grad_()
    fn = lambda a, b: reference.soft_rasterize(a, b, 8, 8, sigma=0.02, gamma=0.05, eps=0.05)  # noqa: E731
    ok = torch.autograd.gradcheck(fn, (fv, col), eps=1e-6, atol=1e-5, rtol=1e-4)
    print(f"reference gradcheck (fp64, 4 faces, 8x8): {ok}")


def compare(name, fv, col, H, W, **kw):
    g = torch.Generator(device="cuda").manual_seed(1)
    gout = torch.randn(*fv.shape[:1], H, W, 4, generator=g, device="cuda")

    def run(fn, a, b, go):
        a = a.detach().requires_grad_()
        b = b.detach().requires_grad_()
        out = fn(a, b, H, W, **kw)
        out.backward(go)
        return [out, a.grad, b.grad]

    r64 = run(reference.soft_rasterize, fv.double(), col.double(), gout.double())
    r32 = run(reference.soft_rasterize, fv, col, gout)
    rcu = [run(lambda *a, **k: cuda.soft_rasterize(*a, **k, version=v), fv, col, gout) for v in VERSIONS]
    print(f"{name}: max err / max |fp64|        torch fp32" + "".join(f"    cuda v{v}" for v in VERSIONS))
    for i, n in enumerate(["image", "d face verts", "d colors"]):
        a = r64[i]
        scale = a.abs().max().item()
        e32 = (r32[i].double() - a).abs().max().item() / scale
        ecu = [(r[i].double() - a).abs().max().item() / scale for r in rcu]
        print(f"  {n:13s} {e32:18.2e}" + "".join(f" {e:11.2e}" for e in ecu))
        for e in ecu:
            assert e < max(10 * e32, 1e-5), n


def main():
    gradcheck_reference()
    g = torch.Generator(device="cuda").manual_seed(0)
    fv, col = random_faces(2, 40, g)
    compare("random overlapping faces, 32x32, sigma 1e-3, gamma 1e-2", fv, col, 32, 32, sigma=1e-3, gamma=1e-2)
    compare("same, sigma 1e-4, gamma 1e-4 (the fitting settings)", fv, col, 32, 32, sigma=1e-4, gamma=1e-4)
    fv, col = sphere_faces(2, 2, g)
    compare("icosphere (320 faces), 2 views, 64x64", fv, col, 64, 64, sigma=1e-4, gamma=1e-4)

    fv, col = sphere_faces(3, 4, g)
    t = [bench(lambda f=f: f(fv, col, 64, 64)) for f in (reference.soft_rasterize, cuda.soft_rasterize)]
    print(f"forward, icosphere 1280 faces, 4 views, 64x64: torch {t[0]:.3f} ms  cuda {t[1]:.3f} ms")
    for size in (64, 128):
        fv, col = sphere_faces(4, 24, g)
        fv.requires_grad_()
        go = torch.randn(24, size, size, 4, device="cuda")
        for v in VERSIONS:
            tf = bench(lambda: cuda.soft_rasterize(fv, col, size, size, version=v))
            tb = bench(lambda: cuda.soft_rasterize(fv, col, size, size, version=v).backward(go))
            print(f"cuda v{v}, icosphere 5120 faces, 24 views, {size}x{size}: fwd {tf:.3f} ms  fwd+bwd {tb:.3f} ms")


if __name__ == "__main__":
    main()
