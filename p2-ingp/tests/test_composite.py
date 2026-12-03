"""csrc/composite.cu vs render.py: the prune decisions, and compositing forward and backward against fp64 autograd.

  scripts\\p2_run.bat p2-ingp\\tests\\test_composite.py [--ckpt outputs\\p2\\ref_lego\\field.pt]
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ingp.cuda_ext import CompositeFn, ext  # noqa: E402
from ingp.render import OccupancyGrid, composite, march, transmittance  # noqa: E402
from test_cuda import bench  # noqa: E402

DT = math.sqrt(3) * 3.0 / 1024
THRESH = 1e-4


def prune_ref(sigma, ray, t, n_rays):
    T, _ = transmittance(sigma, DT, ray, n_rays)
    keep = T > THRESH
    return ray[keep], t[keep]


def prune_fused(sigma, ray, t, n_rays):
    return ext().prune_samples(sigma, ray, t, ext().ray_ranges(ray, n_rays), DT, THRESH)


def check_prune(name, sigma, ray, t, n_rays):
    r_ref, t_ref = prune_ref(sigma, ray, t, n_rays)
    r_cu, t_cu, rng = prune_fused(sigma, ray, t, n_rays)
    c_ref = torch.bincount(r_ref, minlength=n_rays)
    c_cu = (rng[:, 1] - rng[:, 0]).long()
    assert torch.equal(c_cu, torch.bincount(r_cu, minlength=n_rays)), "ranges disagree with ray_idx"
    diff = (c_ref != c_cu).sum().item()
    print(f"{name}: {ray.numel()} -> {r_ref.numel()} samples (fused {r_cu.numel()}), rays with a different cut: {diff}")
    # T crosses the threshold between two samples; the fp64 global cumsum and the per-ray sum can disagree by one there
    assert (c_ref - c_cu).abs().max().item() <= 1 and diff <= max(2, n_rays // 10000)
    if not diff:
        assert torch.equal(r_ref, r_cu) and torch.equal(t_ref, t_cu)
    return r_cu, t_cu, rng


def run(fn, sigma, rgb, gc, ga):
    sigma = sigma.detach().requires_grad_()
    rgb = rgb.detach().requires_grad_()
    color, acc = fn(sigma, rgb)
    torch.autograd.backward([color, acc], [gc, ga])
    return [color, acc, sigma.grad, rgb.grad]


def check_composite(name, sigma, rgb, ray, rng, n_rays):
    g = torch.Generator(device="cuda").manual_seed(2)
    gc = torch.randn(n_rays, 3, device="cuda", generator=g)
    ga = torch.randn(n_rays, device="cuda", generator=g)
    ref = lambda s, c: composite(s, c, DT, ray, n_rays)  # noqa: E731
    fused = lambda s, c: CompositeFn.apply(s, c, rng, DT)  # noqa: E731
    r64 = run(ref, sigma.double(), rgb.double(), gc.double(), ga.double())
    r32 = run(ref, sigma, rgb, gc, ga)
    rcu = run(fused, sigma, rgb, gc, ga)
    print(f"{name}: max err / max |fp64|   {'torch fp32':>11s} {'fused':>11s}")
    for n, a, b, c in zip(["color", "acc", "d sigma", "d rgb"], r64, r32, rcu):
        scale = a.abs().max().item()
        e32, ecu = ((x.double() - a).abs().max().item() / scale for x in (b, c))
        print(f"  {n:8s} {e32:11.2e} {ecu:11.2e}")
        assert ecu < max(10 * e32, 1e-5), n
    return ref, fused, gc, ga


def synthetic():
    g = torch.Generator(device="cuda").manual_seed(0)
    n_rays = 2000
    counts = torch.randint(0, 300, (n_rays,), device="cuda", generator=g)
    counts[::7] = 0  # empty rays, including the first one
    ray = torch.repeat_interleave(torch.arange(n_rays, device="cuda"), counts)
    t = torch.rand(ray.numel(), device="cuda", generator=g)
    sigma = torch.rand(ray.numel(), device="cuda", generator=g) ** 4 * 200
    rgb = torch.rand(ray.numel(), 3, device="cuda", generator=g)
    rng = ext().ray_ranges(ray, n_rays)
    nz = counts > 0
    assert torch.equal((rng[:, 1] - rng[:, 0]).long(), counts)
    assert torch.equal(rng[nz, 0].long(), (torch.cumsum(counts, 0) - counts)[nz])
    check_prune("synthetic prune", sigma, ray, t, n_rays)
    check_composite("synthetic composite", sigma, rgb, ray, rng, n_rays)


def lego(ckpt, data):
    from ingp.data import BlenderScene
    from ingp.model import NGPField
    aabb = torch.tensor([-1.5] * 3 + [1.5] * 3, device="cuda")
    field = NGPField(aabb).cuda()
    field.load_state_dict(torch.load(ckpt, map_location="cuda"))
    field.encoding.backend = "cuda"
    grid = OccupancyGrid(aabb)
    with torch.no_grad():
        for _ in range(30):
            grid.update(lambda p: field.density(p), DT)
    scene = BlenderScene(data, "train", "cuda")
    torch.manual_seed(0)
    n_rays = 48872
    o, d, _ = scene.sample_batch(n_rays)
    ray, t = march(o, d, aabb, grid, DT, True, backend="cuda")
    with torch.no_grad():
        sigma = field.density(o[ray] + t[:, None] * d[ray])
    ray_k, t_k, rng = check_prune("lego prune", sigma, ray, t, n_rays)
    with torch.no_grad():
        sigma_k, rgb_k = field(o[ray_k] + t_k[:, None] * d[ray_k], d[ray_k])
    ref, fused, gc, ga = check_composite("lego composite", sigma_k, rgb_k, ray_k, rng, n_rays)

    tp = [bench(lambda f=f: f(sigma, ray, t, n_rays)) for f in (prune_ref, prune_fused)]
    tb = [bench(lambda f=f: run(f, sigma_k, rgb_k, gc, ga)) for f in (ref, fused)]
    print(f"{n_rays} rays, {ray.numel()} marched, {ray_k.numel()} kept; ms      torch   fused")
    print(f"prune (after the density query)    {tp[0]:7.3f} {tp[1]:7.3f}")
    print(f"composite fwd+bwd                  {tb[0]:7.3f} {tb[1]:7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/p2/ref_lego/field.pt")
    ap.add_argument("--data", default="data/nerf_synthetic/lego")
    a = ap.parse_args()
    synthetic()
    if os.path.exists(a.ckpt):
        lego(a.ckpt, a.data)


if __name__ == "__main__":
    main()
