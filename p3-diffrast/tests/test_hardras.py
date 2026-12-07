"""Hard rasterizer + analytic antialiasing: CUDA vs the PyTorch references, gradcheck of the antialias reference
(ids fixed), and timing next to the soft rasterizer.

  scripts\\p2_run.bat p3-diffrast\\tests\\test_hardras.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from softras import cuda, hard  # noqa: E402
from softras.mesh import icosphere, look_at_cameras, project  # noqa: E402
from test_softras import bench, random_faces  # noqa: E402


def sphere(subdiv, n_views, scale=0.8):
    v, f = icosphere(subdiv)
    fv = project(v * scale, *look_at_cameras(n_views))[:, f].contiguous()
    return fv, hard.edge_neighbors(f).int()


def check_front_facing():
    fv, _ = sphere(3, 4)
    front = hard.front_facing(fv)
    z = fv[..., 2].mean(-1)
    zf, zb = z[front].mean().item(), z[~front].mean().item()
    print(f"front-facing sign: {front.float().mean().item():.3f} of faces, mean depth front {zf:.3f} < back {zb:.3f}")
    assert zf < zb


def check_raster(name, fv, H, W):
    i_cu, d_cu = hard.rasterize(fv, H, W)
    i_ref, d_ref = hard.rasterize_ref(fv.double(), H, W)
    same = (i_cu == i_ref).float().mean().item()
    hit = i_ref >= 0
    derr = ((d_cu.double() - d_ref)[hit].abs() / d_ref[hit]).max().item() if hit.any() else 0.0
    print(f"{name}: ids equal {same * 100:.3f}% of pixels, covered {hit.float().mean().item() * 100:.1f}%, "
          f"max rel depth err {derr:.1e}")
    assert same > 0.999


def check_antialias(name, fv, nbr, H, W, C=3):
    g = torch.Generator(device="cuda").manual_seed(2)
    idx, depth = hard.rasterize(fv, H, W)
    if nbr is None:  # every edge a silhouette: no walk
        nbr = torch.full((fv.shape[1], 3), -1, dtype=torch.int32, device="cuda")
        sil = torch.full(fv.shape[:2], 7, dtype=torch.uint8, device="cuda")
    else:
        sil = hard.silhouette_bits(fv, nbr.long())
    img = torch.rand(*idx.shape, C, generator=g, device="cuda")
    gout = torch.randn(*idx.shape, C, generator=g, device="cuda")

    def run(fn, im, f):
        im, f = im.detach().requires_grad_(), f.detach().requires_grad_()
        out = fn(im, f, idx, depth, sil, nbr)
        out.backward(gout.to(out.dtype))
        return [out, im.grad, f.grad]

    r64 = run(hard.antialias_ref, img.double(), fv.double())
    rcu = run(hard.antialias, img, fv)
    blended = (r64[0] != img.double()).any(-1).float().mean().item()
    print(f"{name}: {blended * 100:.1f}% of pixels blended; max err / max |fp64|:", end="")
    assert blended > 0
    for n, a, c in zip(["image", "d image", "d face verts"], r64, rcu):
        e = (c.double() - a).abs().max().item() / a.abs().max().item()
        print(f"  {n} {e:.1e}", end="")
        assert e < 1e-4, n
    print()


def gradcheck_antialias_ref():
    """Finite differences on the reference with the ids held fixed: the function antialias defines is smooth in the
    vertices between id changes, so this checks the crossing and blend derivatives."""
    fv, nbr = sphere(1, 1, 0.5)
    idx, depth = hard.rasterize(fv, 16, 16)
    sil = hard.silhouette_bits(fv, nbr.long())
    img = torch.rand(*idx.shape, 2, device="cuda", dtype=torch.float64)
    f64 = fv.double().requires_grad_()
    fn = lambda f: hard.antialias_ref(img, f, idx, depth, sil, nbr)  # noqa: E731
    ok = torch.autograd.gradcheck(fn, (f64,), eps=1e-7, atol=1e-6, rtol=1e-4)
    print(f"antialias reference gradcheck (fp64, 80 faces, 16x16, ids fixed): {ok}")


def main():
    check_front_facing()
    gradcheck_antialias_ref()
    g = torch.Generator(device="cuda").manual_seed(0)
    fv, _ = random_faces(2, 60, g)
    check_raster("random overlapping faces, 48x40", fv, 48, 40)
    check_antialias("random overlapping faces, every edge a silhouette, 48x40", fv, None, 48, 40)
    fv, nbr = sphere(3, 4)
    check_raster("icosphere 1280 faces, 4 views, 64x64", fv, 64, 64)
    fv, nbr = sphere(3, 4, 0.4)
    check_antialias("icosphere 1280 faces at half size, 4 views, 64x64", fv, nbr, 64, 64)

    for size in (64, 128):
        fv, nbr = sphere(4, 24)
        fv.requires_grad_()
        col = torch.zeros(24, fv.shape[1], 3, device="cuda")
        go = torch.randn(24, size, size, device="cuda")
        tr = bench(lambda: hard.rasterize(fv, size, size))
        th = bench(lambda: hard.render_silhouette(fv, nbr, size, size))
        thb = bench(lambda: hard.render_silhouette(fv, nbr, size, size).backward(go))
        ts = bench(lambda: cuda.soft_rasterize(fv, col, size, size)[..., 3])
        tsb = bench(lambda: cuda.soft_rasterize(fv, col, size, size)[..., 3].backward(go))
        print(f"5120 faces, 24 views, {size}x{size} silhouette: raster {tr:.3f} ms, hard+AA fwd {th:.3f} ms  fwd+bwd {thb:.3f} ms | "
              f"soft fwd {ts:.3f} ms  fwd+bwd {tsb:.3f} ms")


if __name__ == "__main__":
    main()
