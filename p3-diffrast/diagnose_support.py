r"""Why the hard path fits the cube worse: how the silhouette gradient behaves for the soft rasterizer at several
sigmas and for hard + antialiasing, on the sphere-to-cube task (24 views, 64x64 unless stated).

  participation  (sum |g_v|)^2 / sum |g_v|^2: how many vertices the gradient is effectively spread over
  stability      cosine between the gradient at v and at v + a random 0.1-pixel perturbation (mean of 8 draws)

Two states: the start of the fit (the sphere) and near the end (the cube with 0.005 noise per coordinate).

  scripts\p2_run.bat p3-diffrast\diagnose_support.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_mesh import iou, render  # noqa: E402
from softras import hard  # noqa: E402
from softras.mesh import icosphere, look_at_cameras, project  # noqa: E402

PIXEL = 2 / 64 * 2.732 / 3.732  # one 64x64 pixel at the origin, in world units (f = 1 / tan 15 deg)


def grad(verts, target, faces, nbr, train, size, raster, sigma):
    v = verts.clone().requires_grad_()
    if raster == "hard":
        sil = hard.render_silhouette(project(v, *train)[:, faces], nbr, size, size)
        sil_t = hard.render_silhouette(project(target, *train)[:, faces], nbr, size, size)
    else:
        sil = render(v, faces, train, size, sigma)[..., 3]
        sil_t = render(target, faces, train, size, sigma)[..., 3]
    (1 - iou(sil, sil_t.detach())).mean().backward()
    return v.grad


def main():
    torch.manual_seed(0)
    sphere, faces = icosphere(4)
    sphere = sphere * 0.5
    target = sphere / sphere.abs().amax(1, keepdim=True) * 0.42
    nbr = hard.edge_neighbors(faces).int()
    train = look_at_cameras(24, 30.0)
    states = [("start (sphere)", sphere), ("near the end (cube + noise)", target + 0.005 * torch.randn_like(target))]
    for name, verts in states:
        print(f"{name}: participation (of {verts.shape[0]} vertices), stability")
        for raster, sigma in [("hard", None)] + [("soft", s) for s in (1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)]:
            g = grad(verts, target, faces, nbr, train, 64, raster, sigma)
            n = g.norm(dim=1)
            part = (n.sum() ** 2 / (n ** 2).sum()).item()
            cos = []
            for _ in range(8):
                gp = grad(verts + 0.1 * PIXEL * torch.randn_like(verts), target, faces, nbr, train, 64, raster, sigma)
                cos.append(torch.nn.functional.cosine_similarity(g.flatten(), gp.flatten(), 0).item())
            label = "hard + AA" if raster == "hard" else f"soft sigma {sigma:g}"
            print(f"  {label:18s} {part:7.0f}   {sum(cos) / len(cos):6.3f}")


if __name__ == "__main__":
    main()
