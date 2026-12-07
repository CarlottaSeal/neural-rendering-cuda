"""Fit an icosphere's vertices to multi-view silhouettes with the soft rasterizer and a Laplacian regularizer.

  --task noisy: the target is a sphere of radius 0.5; the start is the same mesh with Gaussian noise on every vertex.
                Vertex correspondence is known, so the error is measured per vertex (and radially).
  --task cube:  the target is the sphere pushed out to a cube (each vertex divided by its max |coordinate|);
                the start is the sphere. Measured by Chamfer distance on surface samples.

Both report silhouette IoU on held-out views (other elevations than the training ring) at 128 x 128, rendered almost
hard and thresholded at 0.5, and the Chamfer distance; "target" rows give the Chamfer floor of the sampling.

  scripts\\p2_run.bat p3-diffrast\\fit_mesh.py --task noisy --out outputs\\p3\\noisy
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softras import cuda, hard  # noqa: E402
from softras.mesh import chamfer, icosphere, laplacian_loss, look_at_cameras, neighbors, project, sample_surface  # noqa: E402


def render(verts, faces, cams, size, sigma, gamma=1e-4, colors=None):
    eye, rot = cams
    fv = project(verts, eye, rot)[:, faces]
    if colors is None:
        colors = torch.zeros(fv.shape[0], faces.shape[0], 3, device=verts.device)
    return cuda.soft_rasterize(fv, colors, size, size, sigma=sigma, gamma=gamma)


def face_normals(verts, faces):
    v = verts[faces]
    return torch.nn.functional.normalize(torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1), dim=1)


def shaded(verts, faces, cams, size, albedo=None):
    """Faces colored by albedo times a Lambert term of their world normal (fixed light), rendered almost hard."""
    light = torch.nn.functional.normalize(torch.tensor([0.5, 1.0, 0.8], device=verts.device), dim=0)
    c = (0.25 + 0.75 * (face_normals(verts, faces) @ light).clamp(min=0))[:, None]
    c = c * albedo if albedo is not None else c.expand(-1, 3)
    n_views = cams[0].shape[0]
    return render(verts, faces, cams, size, 1e-6, 1e-5, c[None].expand(n_views, -1, -1).contiguous())


def headlit(verts, faces, cams, size, sigma, gamma, albedo=None):
    """Faces colored by albedo * n . (direction to the eye): each view lights what it sees, so every visible face
    has a color that depends on its normal. Differentiable in the vertices through both geometry and color, and in
    the albedo through the color."""
    v = verts[faces]
    to_eye = torch.nn.functional.normalize(cams[0][:, None] - v.mean(1)[None], dim=-1)  # [N, F, 3]
    c = (face_normals(verts, faces)[None] * to_eye).sum(-1).clamp(min=0)[..., None]
    c = c * albedo[None] if albedo is not None else c.expand(-1, -1, 3)
    return render(verts, faces, cams, size, sigma, gamma, c.contiguous())


def checker_albedo(verts, faces, cells=1.5):
    """A 3D color checker evaluated at the face centers: each channel flips on its own axis."""
    p = verts[faces].mean(1) * cells / 0.42
    return 0.15 + 0.7 * (torch.sin(math.pi * p) > 0).float()


def iou(a, b):
    return ((a * b).sum((1, 2)) / (a + b - a * b).sum((1, 2)).clamp(min=1e-8))


def save_grid(path, rows):
    """rows: list of [N, H, W, 3] in [0, 1]; one image row per entry."""
    import cv2
    img = torch.cat([torch.cat(list(r), 1) for r in rows], 0)
    cv2.imwrite(path, (img.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype("uint8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["noisy", "cube"], default="noisy")
    ap.add_argument("--out", default="outputs/p3/noisy")
    ap.add_argument("--subdiv", type=int, default=4)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=1e-4)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lap", type=float, default=None, help="Laplacian weight (default 5000 noisy, 500 cube)")
    ap.add_argument("--shade", type=float, default=0.0, help="weight of the head-lit image MSE (0: silhouettes only)")
    ap.add_argument("--gamma", type=float, default=1e-4, help="softmax depth temperature for the shaded images")
    ap.add_argument("--albedo", action="store_true", help="also fit a per-face albedo (target: 3D color checker)")
    ap.add_argument("--albedo_lr", type=float, default=5e-2)
    ap.add_argument("--noise", type=float, default=0.05, help="per-coordinate vertex noise std (task noisy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raster", choices=["soft", "hard"], default="soft",
                    help="hard: hard rasterizer + analytic antialiasing (edge gradients), silhouettes only")
    a = ap.parse_args()
    if a.lap is None:
        a.lap = 5000.0 if a.task == "noisy" else 500.0
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    sphere, faces = icosphere(a.subdiv)
    sphere = sphere * 0.5
    if a.task == "noisy":
        target = sphere
        init = sphere + a.noise * torch.randn_like(sphere)
    else:
        target = sphere / sphere.abs().amax(1, keepdim=True) * 0.42
        init = sphere
    lap = neighbors(faces, sphere.shape[0])
    nbr = hard.edge_neighbors(faces).int()
    if a.raster == "hard":
        assert a.shade == 0 and not a.albedo, "the hard path fits silhouettes only"

    def silhouette(v, cams):
        if a.raster == "hard":
            return hard.render_silhouette(project(v, *cams)[:, faces], nbr, a.size, a.size)
        return render(v, faces, cams, a.size, a.sigma)[..., 3]

    train = look_at_cameras(a.views, 30.0)
    held = tuple(torch.cat(x) for x in zip(look_at_cameras(8, -20.0), look_at_cameras(8, 60.0)))
    alb_t = checker_albedo(target, faces) if a.albedo else None
    with torch.no_grad():
        sil_t = silhouette(target, train)
        img_t = headlit(target, faces, train, a.size, a.sigma, a.gamma, alb_t)[..., :3]
        hard_t = (render(target, faces, held, 128, 1e-6)[..., 3] > 0.5).float()

    disp = torch.zeros_like(init, requires_grad=True)
    params = [{"params": [disp], "lr": a.lr}]
    if a.albedo:
        alb_logit = torch.zeros(faces.shape[0], 3, device="cuda", requires_grad=True)  # sigmoid(0) = 0.5 gray
        params.append({"params": [alb_logit], "lr": a.albedo_lr})
        # faces some training view lights: the only ones whose albedo the images constrain
        probe = torch.ones(faces.shape[0], 3, device="cuda", requires_grad=True)
        headlit(target, faces, train, a.size, a.sigma, a.gamma, probe)[..., :3].sum().backward()
        seen = probe.grad.abs().sum(1) > 1e-3 * probe.grad.abs().sum(1).max()
    albedo = lambda: torch.sigmoid(alb_logit) if a.albedo else None  # noqa: E731
    opt = torch.optim.Adam(params)
    log = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in range(1, a.iters + 1):
        v = init + disp
        if a.shade > 0:
            out = headlit(v, faces, train, a.size, a.sigma, a.gamma, albedo())
            sil, l_img = out[..., 3], (out[..., :3] - img_t).pow(2).mean()
        else:
            sil, l_img = silhouette(v, train), torch.zeros((), device="cuda")
        l_iou = (1 - iou(sil, sil_t)).mean()
        l_lap = laplacian_loss(v, lap)
        loss = l_iou + a.shade * l_img + a.lap * l_lap
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 100 == 0 or it == 1:
            log.append({"iter": it, "iou_loss": l_iou.item(), "img": l_img.item(), "lap": l_lap.item()})
            print(json.dumps(log[-1]), flush=True)
    torch.cuda.synchronize()
    t_fit = time.perf_counter() - t0

    def metrics(v, alb=None):
        with torch.no_grad():
            m = {"heldout_iou": iou((render(v, faces, held, 128, 1e-6)[..., 3] > 0.5).float(), hard_t).mean().item()}
            if a.task == "noisy":
                m["vertex_rmse"] = (v - target).norm(dim=1).pow(2).mean().sqrt().item()
                m["radial_rmse"] = (v.norm(dim=1) - 0.5).pow(2).mean().sqrt().item()
            g = torch.Generator(device="cuda").manual_seed(0)
            m["chamfer"] = chamfer(sample_surface(v, faces, 20000, g), sample_surface(target, faces, 20000, g)).item()
            if alb is not None:
                err = (alb - alb_t).pow(2).mean(1)
                m["albedo_rmse_seen"] = err[seen].mean().sqrt().item()
                m["albedo_rmse_all"] = err.mean().sqrt().item()
                # against the checker at where each face is now, not where its index sits on the target
                err_pos = (alb - checker_albedo(v, faces)).pow(2).mean(1)
                m["albedo_rmse_seen_at_position"] = err_pos[seen].mean().sqrt().item()
                m["albedo_median_abs_seen"] = (alb - alb_t).abs().mean(1)[seen].median().item()
                mse = (shaded(v, faces, held, 128, alb)[..., :3] - shaded(target, faces, held, 128, alb_t)[..., :3])
                m["heldout_psnr"] = (-10 * torch.log10(mse.pow(2).mean())).item()
            return m

    v = (init + disp).detach()
    gray = torch.full_like(alb_t, 0.5) if a.albedo else None
    alb = albedo().detach() if a.albedo else None
    res = {"args": vars(a), "fit_s": t_fit, "ms_per_iter": t_fit / a.iters * 1e3, "faces": faces.shape[0],
           "init": metrics(init, gray), "final": metrics(v, alb), "target": metrics(target, alb_t), "log": log}
    if a.albedo:
        res["seen_faces"] = int(seen.sum())
    print(json.dumps({k: res[k] for k in ("fit_s", "ms_per_iter", "init", "final", "target")}))
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)

    show = tuple(x[::6] for x in train)  # 4 of the training views
    with torch.no_grad():
        sil = lambda x: render(x, faces, show, 128, 1e-6)[..., 3:].expand(-1, -1, -1, 3)  # noqa: E731
        save_grid(os.path.join(a.out, "silhouettes.png"), [sil(target), sil(init), sil(v)])
        save_grid(os.path.join(a.out, "shaded.png"),
                  [shaded(target, faces, show, 128, alb_t)[..., :3], shaded(init, faces, show, 128, gray)[..., :3],
                   shaded(v, faces, show, 128, alb)[..., :3]])
        if a.albedo:  # the views the fit never saw from: below and above the training ring
            hv = tuple(x[::4] for x in held)
            save_grid(os.path.join(a.out, "heldout.png"),
                      [shaded(target, faces, hv, 128, alb_t)[..., :3], shaded(v, faces, hv, 128, alb)[..., :3]])


if __name__ == "__main__":
    main()
