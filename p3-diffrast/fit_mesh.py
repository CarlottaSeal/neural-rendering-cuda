"""Fit an icosphere's vertices to multi-view silhouettes with the soft rasterizer and a Laplacian regularizer.

  --task noisy: the target is a sphere of radius 0.5; the start is the same mesh with Gaussian noise on every vertex.
                Vertex correspondence is known, so the error is measured per vertex (and radially).
  --task cube:  the target is the sphere pushed out to a cube (each vertex divided by its max |coordinate|);
                the start is the sphere. Measured by Chamfer distance on surface samples.
  --task spot:  the target is Keenan Crane's Spot (its own 5856 faces, per-face albedo from its texture);
                the start is the sphere. No vertex correspondence: image metrics and Chamfer only.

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
from softras.mesh import (chamfer, face_colors_from_texture, icosphere, laplacian_loss, load_obj, look_at_cameras,  # noqa: E402
                          nearest_face, neighbors, normalize, project, remesh, sample_surface,
                          subdivide)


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
    ap.add_argument("--task", choices=["noisy", "cube", "spot"], default="noisy")
    ap.add_argument("--spot_dir", default="data/spot", help="unzipped spot.zip (Keenan Crane model repository)")
    ap.add_argument("--elev", default="30", help="comma-separated elevations of the training camera rings (degrees)")
    ap.add_argument("--out", default="outputs/p3/noisy")
    ap.add_argument("--subdiv", type=int, default=4)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=1e-4)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lap", type=float, default=None, help="Laplacian weight (default 5000 noisy, 500 cube and spot)")
    ap.add_argument("--shade", type=float, default=0.0, help="weight of the head-lit image MSE (0: silhouettes only)")
    ap.add_argument("--gamma", type=float, default=1e-4, help="softmax depth temperature for the shaded images")
    ap.add_argument("--albedo", action="store_true", help="also fit a per-face albedo (cube: 3D color checker; spot: its texture)")
    ap.add_argument("--albedo_lr", type=float, default=5e-2)
    ap.add_argument("--noise", type=float, default=0.05, help="per-coordinate vertex noise std (task noisy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", type=int, default=128, help="resolution of the saved images")
    ap.add_argument("--stages", type=int, default=1, help="coarse to fine: subdivide (1 face -> 4) between stages, --iters each")
    ap.add_argument("--lap_scale", type=float, default=1.0, help="Laplacian weight multiplier per stage")
    ap.add_argument("--refine", choices=["subdivide", "remesh"], default="subdivide",
                    help="between stages: split each face in 4, or isotropic remeshing to 4x the faces (pymeshlab)")
    ap.add_argument("--alb_smooth", type=float, default=0.0, help="weight of the L1 albedo difference across edges")
    ap.add_argument("--edge", type=float, default=0.0, help="weight of the edge-length variance (over mean squared)")
    ap.add_argument("--raster", choices=["soft", "hard"], default="soft",
                    help="hard: hard rasterizer + analytic antialiasing (edge gradients), silhouettes only")
    a = ap.parse_args()
    if a.lap is None:
        a.lap = {"noisy": 5000.0, "cube": 500.0, "spot": 500.0}[a.task]
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    sphere, faces = icosphere(a.subdiv)
    sphere = sphere * 0.5
    tfaces, alb_t = faces, None  # target mesh faces (same as the fitted mesh except for spot), target albedo
    if a.task == "noisy":
        target = sphere
        init = sphere + a.noise * torch.randn_like(sphere)
    elif a.task == "cube":
        target = sphere / sphere.abs().amax(1, keepdim=True) * 0.42
        init = sphere
        if a.albedo:
            alb_t = checker_albedo(target, faces)
    else:
        import cv2
        tv, tfaces, uv = load_obj(os.path.join(a.spot_dir, "spot_triangulated.obj"))
        target = normalize(tv, 0.6)
        init = sphere
        if a.albedo:
            tex = cv2.imread(os.path.join(a.spot_dir, "spot_texture.png"))[..., ::-1].copy()
            alb_t = face_colors_from_texture(uv, torch.tensor(tex, device="cuda").float() / 255)
    lap = neighbors(faces, sphere.shape[0])
    nbr = hard.edge_neighbors(faces).int()
    tnbr = hard.edge_neighbors(tfaces).int()
    if a.raster == "hard":
        assert a.shade == 0 and not a.albedo, "the hard path fits silhouettes only"
    assert a.stages == 1 or a.task == "spot", "coarse to fine is for --task spot: the other targets share the fitted faces"

    def silhouette(v, f, cams, nb):
        if a.raster == "hard":
            return hard.render_silhouette(project(v, *cams)[:, f], nb, a.size, a.size)
        return render(v, f, cams, a.size, a.sigma)[..., 3]

    elevs = [float(e) for e in a.elev.split(",")]
    train = tuple(torch.cat(x) for x in zip(*(look_at_cameras(a.views, e) for e in elevs)))
    held = tuple(torch.cat(x) for x in zip(look_at_cameras(8, -20.0), look_at_cameras(8, 60.0)))
    with torch.no_grad():
        sil_t = silhouette(target, tfaces, train, tnbr)
        img_t = headlit(target, tfaces, train, a.size, a.sigma, a.gamma, alb_t)[..., :3]
        hard_t = (render(target, tfaces, held, 128, 1e-6)[..., 3] > 0.5).float()

    seen = None
    alb_logit = None
    if a.albedo:
        alb_logit = torch.zeros(faces.shape[0], 3, device="cuda")  # sigmoid(0) = 0.5 gray
        if a.task == "cube":
            # faces some training view lights: the only ones whose albedo the images constrain
            probe = torch.ones(faces.shape[0], 3, device="cuda", requires_grad=True)
            headlit(target, faces, train, a.size, a.sigma, a.gamma, probe)[..., :3].sum().backward()
            seen = probe.grad.abs().sum(1) > 1e-3 * probe.grad.abs().sum(1).max()

    # coarse to fine: after each stage but the first, split every face in 4 and keep fitting from there
    faces0, verts = faces, init
    log = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for stage in range(a.stages):
        if stage > 0:
            if a.refine == "remesh":
                nv, nf = remesh(verts, faces, faces.shape[0] * 4)
                if alb_logit is not None:
                    alb_logit = alb_logit[nearest_face(verts, faces, nv, nf)]
                verts, faces = nv, nf
            else:
                verts, faces = subdivide(verts, faces)
                if alb_logit is not None:
                    alb_logit = alb_logit.repeat_interleave(4, 0)
            lap, nbr = neighbors(faces, verts.shape[0]), hard.edge_neighbors(faces).int()
        lam = a.lap * a.lap_scale ** stage
        nb = nbr.long()
        edge_pairs = torch.stack([torch.arange(faces.shape[0], device="cuda").repeat_interleave(3), nb.flatten()], 1)
        edge_pairs = edge_pairs[edge_pairs[:, 1] >= 0]
        ev = torch.unique(torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(1).values, dim=0)
        disp = torch.zeros_like(verts, requires_grad=True)
        params = [{"params": [disp], "lr": a.lr}]
        if alb_logit is not None:
            alb_logit = alb_logit.detach().requires_grad_()
            params.append({"params": [alb_logit], "lr": a.albedo_lr})
        albedo = lambda: torch.sigmoid(alb_logit) if a.albedo else None  # noqa: E731
        opt = torch.optim.Adam(params)
        for it in range(1, a.iters + 1):
            v = verts + disp
            if a.shade > 0:
                out = headlit(v, faces, train, a.size, a.sigma, a.gamma, albedo())
                sil, l_img = out[..., 3], (out[..., :3] - img_t).pow(2).mean()
            else:
                sil, l_img = silhouette(v, faces, train, nbr), torch.zeros((), device="cuda")
            l_iou = (1 - iou(sil, sil_t)).mean()
            l_lap = laplacian_loss(v, lap)
            l_alb = torch.zeros((), device="cuda")
            if a.albedo and a.alb_smooth > 0:
                alb_v = albedo()
                l_alb = (alb_v[edge_pairs[:, 0]] - alb_v[edge_pairs[:, 1]]).abs().mean()
            l_edge = torch.zeros((), device="cuda")
            if a.edge > 0:
                el = (v[ev[:, 0]] - v[ev[:, 1]]).norm(dim=1)
                l_edge = el.var() / el.mean() ** 2
            loss = l_iou + a.shade * l_img + lam * l_lap + a.alb_smooth * l_alb + a.edge * l_edge
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if it % 100 == 0 or it == 1:
                log.append({"stage": stage, "iter": it, "faces": faces.shape[0], "iou_loss": l_iou.item(),
                            "img": l_img.item(), "lap": l_lap.item()})
                print(json.dumps(log[-1]), flush=True)
        verts = (verts + disp).detach()
    torch.cuda.synchronize()
    t_fit = time.perf_counter() - t0

    def metrics(v, f, alb=None):
        with torch.no_grad():
            m = {"heldout_iou": iou((render(v, f, held, 128, 1e-6)[..., 3] > 0.5).float(), hard_t).mean().item()}
            if a.task == "noisy":
                m["vertex_rmse"] = (v - target).norm(dim=1).pow(2).mean().sqrt().item()
                m["radial_rmse"] = (v.norm(dim=1) - 0.5).pow(2).mean().sqrt().item()
            g = torch.Generator(device="cuda").manual_seed(0)
            m["chamfer"] = chamfer(sample_surface(v, f, 20000, g), sample_surface(target, tfaces, 20000, g)).item()
            if alb is not None:
                mse = (shaded(v, f, held, 128, alb)[..., :3] - shaded(target, tfaces, held, 128, alb_t)[..., :3])
                m["heldout_psnr"] = (-10 * torch.log10(mse.pow(2).mean())).item()
                if seen is not None:  # per-face errors need face correspondence: cube only
                    err = (alb - alb_t).pow(2).mean(1)
                    m["albedo_rmse_seen"] = err[seen].mean().sqrt().item()
                    m["albedo_rmse_all"] = err.mean().sqrt().item()
                    # against the checker at where each face is now, not where its index sits on the target
                    err_pos = (alb - checker_albedo(v, faces)).pow(2).mean(1)
                    m["albedo_rmse_seen_at_position"] = err_pos[seen].mean().sqrt().item()
                    m["albedo_median_abs_seen"] = (alb - alb_t).abs().mean(1)[seen].median().item()
            return m

    v = verts
    gray = torch.full((faces0.shape[0], 3), 0.5, device="cuda") if a.albedo else None
    alb = albedo().detach() if a.albedo else None
    res = {"args": vars(a), "fit_s": t_fit, "ms_per_iter": t_fit / (a.iters * a.stages) * 1e3, "faces": faces.shape[0],
           "target_faces": tfaces.shape[0], "init": metrics(init, faces0, gray), "final": metrics(v, faces, alb),
           "target": metrics(target, tfaces, alb_t), "log": log}
    if seen is not None:
        res["seen_faces"] = int(seen.sum())
    print(json.dumps({k: res[k] for k in ("fit_s", "ms_per_iter", "init", "final", "target")}))
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    torch.save({"verts": v.cpu(), "faces": faces.cpu(), "albedo": alb.cpu() if alb is not None else None},
               os.path.join(a.out, "mesh.pt"))

    show = tuple(x[::a.views // 4] for x in look_at_cameras(a.views, elevs[0]))  # 4 of the training views
    with torch.no_grad():
        sil = lambda x, f: render(x, f, show, a.fig, 1e-6)[..., 3:].expand(-1, -1, -1, 3)  # noqa: E731
        save_grid(os.path.join(a.out, "silhouettes.png"), [sil(target, tfaces), sil(init, faces0), sil(v, faces)])
        save_grid(os.path.join(a.out, "shaded.png"),
                  [shaded(target, tfaces, show, a.fig, alb_t)[..., :3], shaded(init, faces0, show, a.fig, gray)[..., :3],
                   shaded(v, faces, show, a.fig, alb)[..., :3]])
        if a.albedo or a.task == "spot":  # views the fit never saw from: below and above the training rings
            hv = tuple(x[::4] for x in held)
            save_grid(os.path.join(a.out, "heldout.png"),
                      [shaded(target, tfaces, hv, a.fig, alb_t)[..., :3], shaded(v, faces, hv, a.fig, alb)[..., :3]])


if __name__ == "__main__":
    main()
