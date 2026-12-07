r"""Where the light streak on the back of the coarse-to-fine Spot fit comes from: geometry or albedo.

From the held-out view where it shows (60 deg elevation, from behind), renders the target, the fit, the fit's
geometry alone (gray albedo, lit), its albedo alone (unlit), the faces' sliver measure, and the target's albedo
alone. Reads outputs\p3\spot_c2f\mesh.pt from fit_mesh.py.

  scripts\p2_run.bat p3-diffrast\diagnose_streak.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_mesh import render, save_grid, shaded  # noqa: E402
from softras.mesh import face_colors_from_texture, load_obj, look_at_cameras, normalize  # noqa: E402


def sliver(verts, faces):
    """Longest edge squared over the area, scaled so an equilateral triangle is 1."""
    v = verts[faces]
    e = torch.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]], 1).norm(dim=-1)
    area = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1).norm(dim=1) / 2
    return e.max(1).values ** 2 / area * (math.sqrt(3) / 4)


def heat(x, lo, hi):
    t = ((x.log() - math.log(lo)) / (math.log(hi) - math.log(lo))).clamp(0, 1)[:, None]
    return torch.cat([t, 1 - (2 * t - 1).abs(), 1 - t], 1)  # blue -> green -> red


def main(out="outputs/p3/spot_c2f", spot="data/spot", size=384):
    import cv2
    m = torch.load(os.path.join(out, "mesh.pt"))
    v, f, alb = m["verts"].cuda(), m["faces"].cuda(), m["albedo"].cuda()
    tv, tf, uv = load_obj(os.path.join(spot, "spot_triangulated.obj"))
    tv = normalize(tv, 0.6)
    tex = cv2.imread(os.path.join(spot, "spot_texture.png"))[..., ::-1].copy()
    talb = face_colors_from_texture(uv, torch.tensor(tex, device="cuda").float() / 255)
    eye, rot = look_at_cameras(8, 60.0)
    cam = (eye[:1], rot[:1])
    s = sliver(v, f)
    print(f"sliver measure, fit: median {s.median().item():.2f}, 99th pct {s.quantile(0.99).item():.1f}, "
          f"max {s.max().item():.0f}; faces above 10: {(s > 10).sum().item()} of {len(s)}")
    st = sliver(tv, tf)
    print(f"sliver measure, target: median {st.median().item():.2f}, 99th pct {st.quantile(0.99).item():.1f}")
    unlit = lambda verts, faces, c: render(verts, faces, cam, size, 1e-6, 1e-5, c[None].contiguous())[..., :3]  # noqa: E731
    with torch.no_grad():
        row1 = [shaded(tv, tf, cam, size, talb)[..., :3], shaded(v, f, cam, size, alb)[..., :3],
                shaded(v, f, cam, size, torch.full_like(alb, 0.8))[..., :3]]
        row2 = [unlit(tv, tf, talb), unlit(v, f, alb), unlit(v, f, heat(s, 1, 30))]
        path = os.path.join(out, "streak_diagnosis.png")
        save_grid(path, [torch.cat(row1), torch.cat(row2)])
    print("wrote", path, "(top: target, fit, fit geometry with gray albedo; bottom: target albedo, fit albedo, "
          "fit sliver measure 1 blue .. 30 red)")


if __name__ == "__main__":
    main()
