"""Soft rasterizer (SoftRas, Liu et al. 2019) in plain PyTorch, dense over pixels x faces. The CUDA kernels must match it.

For pixel p and face j, with d_j the distance from p to the triangle's edges in NDC:
  x_j = +d_j^2 / sigma inside the triangle, -d_j^2 / sigma outside;  D_j = sigmoid(x_j)
  silhouette  S = 1 - prod_j (1 - D_j),  computed as 1 - exp(-sum_j softplus(x_j))
  color       softmax over logits l_j = log D_j + z_j / gamma and a background logit eps / gamma,
              z_j = (zfar - depth_j) / (zfar - znear), depth_j interpolated with barycentrics clamped to [0, 1],
              renormalized, perspective-correct (linear in 1 / depth)
Faces outside the triangle with D_j < 1e-4 are skipped (they do not enter S or the softmax), as are degenerate
faces. Inputs per face: fv [B, F, 3 verts, (x_ndc, y_ndc, depth)], colors [B, F, 3]. Output [B, H, W, 4] = rgb, S.
"""
import math

import torch
import torch.nn.functional as Fn

X_CUT = math.log(1e4 - 1)  # D < 1e-4  <=>  x < -X_CUT
MIN_AREA = 1e-10


def pixel_grid(H, W, device, dtype):
    ys = 1 - 2 * (torch.arange(H, device=device, dtype=dtype) + 0.5) / H
    xs = 2 * (torch.arange(W, device=device, dtype=dtype) + 0.5) / W - 1
    py, px = torch.meshgrid(ys, xs, indexing="ij")
    return px.reshape(-1), py.reshape(-1)


def cross(ax, ay, bx, by):
    return ax * by - ay * bx


def seg_dist2(px, py, ax, ay, bx, by):
    ex, ey = bx - ax, by - ay
    t = (((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey)).clamp(0, 1)
    qx, qy = ax + t * ex, ay + t * ey
    return (px - qx) ** 2 + (py - qy) ** 2


def soft_rasterize(fv, colors, H, W, sigma=1e-4, gamma=1e-4, eps=1e-3, znear=1.0, zfar=100.0, bg=(0.0, 0.0, 0.0)):
    B, F = fv.shape[:2]
    px, py = pixel_grid(H, W, fv.device, fv.dtype)
    px, py = px[None, :, None], py[None, :, None]  # [1, P, 1]
    g = lambda i, k: fv[:, None, :, i, k]  # noqa: E731  [B, 1, F]
    ax, ay, bx, by, cx, cy = g(0, 0), g(0, 1), g(1, 0), g(1, 1), g(2, 0), g(2, 1)

    area = cross(bx - ax, by - ay, cx - ax, cy - ay)
    ok = area.abs() > MIN_AREA
    area = torch.where(ok, area, torch.ones_like(area))
    wa = cross(bx - px, by - py, cx - px, cy - py) / area
    wb = cross(cx - px, cy - py, ax - px, ay - py) / area
    wc = cross(ax - px, ay - py, bx - px, by - py) / area
    inside = (wa >= 0) & (wb >= 0) & (wc >= 0)

    d2 = torch.minimum(torch.minimum(seg_dist2(px, py, ax, ay, bx, by), seg_dist2(px, py, bx, by, cx, cy)),
                       seg_dist2(px, py, cx, cy, ax, ay))
    x = torch.where(inside, d2, -d2) / sigma
    keep = ok & (inside | (x >= -X_CUT))  # [B, P, F]

    S = 1 - torch.exp(-torch.where(keep, Fn.softplus(x), torch.zeros_like(x)).sum(-1))

    w = torch.stack([wa, wb, wc], -1).clamp(0, 1)
    w = w / w.sum(-1, keepdim=True)
    izv = 1 / fv[:, None, :, :, 2]  # [B, 1, F, 3]
    depth = 1 / (w * izv).sum(-1)
    z = (zfar - depth) / (zfar - znear)
    logit = torch.where(keep, -Fn.softplus(-x) + z / gamma, torch.full_like(x, -math.inf))
    logit = torch.cat([logit, torch.full_like(logit[..., :1], eps / gamma)], -1)
    wts = torch.softmax(logit, -1)
    cols = torch.cat([colors[:, None].expand(B, px.shape[1], F, 3),
                      torch.tensor(bg, device=fv.device, dtype=fv.dtype).expand(B, px.shape[1], 1, 3)], 2)
    rgb = (wts[..., None] * cols).sum(2)
    return torch.cat([rgb, S[..., None]], -1).reshape(B, H, W, 4)
