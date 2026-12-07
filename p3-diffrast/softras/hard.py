"""Hard rasterizer + analytic antialiasing (csrc/hardras.cu): gradients reach the vertices only through silhouette
edges, the way nvdiffrast's antialias op does it. Also the PyTorch references the kernels are tested against."""
import os

import torch
from torch.utils.cpp_extension import load

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc")
_ext = None


def ext():
    global _ext
    if _ext is None and os.environ.get("INGP_PREBUILT"):
        from torch.utils.cpp_extension import _get_build_directory, _import_module_from_library
        _ext = _import_module_from_library("hardras_cuda", _get_build_directory("hardras_cuda", False), True)
    if _ext is None:
        _ext = load(name="hardras_cuda", sources=[os.path.join(_SRC, "hardras.cu")],
                    extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math"], verbose=False)
    return _ext


def edge_neighbors(faces):
    """[F, 3] int64: the face across edge e (v_e -> v_{e+1}) of each face, -1 on a boundary."""
    F, V = faces.shape[0], int(faces.max()) + 1
    a, b = faces, faces.roll(-1, 1)
    key, rkey = (a * V + b).flatten(), (b * V + a).flatten()
    order = key.argsort()
    pos = torch.searchsorted(key[order], rkey).clamp(max=key.numel() - 1)
    hit = key[order][pos] == rkey
    return torch.where(hit, order[pos] // 3, -1).view(F, 3)


def front_facing(fv):
    """[B, F] bool: counter-clockwise in NDC (x right, y up), which is how an outward face seen from outside looks."""
    a, b, c = fv[..., 0, :2], fv[..., 1, :2], fv[..., 2, :2]
    return ((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])) > 0


def silhouette_bits(fv, nbr):
    """[B, F] uint8, bit e set if edge e borders a back face or no face. Only used for the visible (front) face."""
    front = front_facing(fv)
    bidx = torch.arange(fv.shape[0], device=fv.device)[:, None, None]
    across = torch.where(nbr[None] >= 0, front[bidx, nbr.clamp(min=0)[None]], torch.zeros_like(front[..., None]))
    sil = ~across  # [B, F, 3]
    return (sil[..., 0].to(torch.uint8) | sil[..., 1].to(torch.uint8) << 1 | sil[..., 2].to(torch.uint8) << 2).contiguous()


def rasterize(fv, H, W):
    """fv [B, F, 3, 3] -> id [B, H, W] int32 (-1 background), depth [B, H, W]. Not differentiable."""
    return ext().raster(fv.detach().contiguous(), H, W)


class AntialiasFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img, fv, idx, depth, sil, nbr):
        img, fv = img.contiguous(), fv.contiguous()
        ctx.save_for_backward(img, fv, idx, depth, sil, nbr)
        return ext().antialias_fwd(img, idx, depth, fv, sil, nbr)

    @staticmethod
    def backward(ctx, g):
        img, fv, idx, depth, sil, nbr = ctx.saved_tensors
        gimg, gfv = ext().antialias_bwd(img, idx, depth, fv, sil, nbr, g.contiguous())
        return gimg, gfv, None, None, None, None


def antialias(img, fv, idx, depth, sil, nbr):
    """nbr: edge_neighbors(faces) as int32."""
    return AntialiasFn.apply(img, fv, idx, depth, sil, nbr)


def render_silhouette(fv, nbr, H, W):
    """Antialiased hard silhouette [B, H, W], differentiable in fv through the silhouette edges. nbr: int32 [F, 3]."""
    idx, depth = rasterize(fv, H, W)
    img = (idx >= 0).float()[..., None]
    return antialias(img, fv, idx, depth, silhouette_bits(fv.detach(), nbr.long()), nbr)[..., 0]


# ---------------------------------------------------------------------------------------------- references

def rasterize_ref(fv, H, W):
    """Dense over pixels x faces. Same pixel centers and inside test as the kernel."""
    B, F = fv.shape[:2]
    x = (torch.arange(W, device=fv.device, dtype=fv.dtype) + 0.5) * 2 / W - 1
    y = 1 - (torch.arange(H, device=fv.device, dtype=fv.dtype) + 0.5) * 2 / H
    py, px = torch.meshgrid(y, x, indexing="ij")
    px, py = px.reshape(1, -1, 1), py.reshape(1, -1, 1)
    ax, ay, bx, by, cx, cy = (fv[:, None, :, i, j] for i in range(3) for j in range(2))
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    ok_face = (area.abs() > 1e-10) & (fv[:, None, :, :, 2] > 0).all(-1)
    area = torch.where(ok_face, area, torch.ones_like(area))
    w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
    w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
    w2 = ((ax - px) * (by - py) - (ay - py) * (bx - px)) / area
    inside = ok_face & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    iz = 1 / fv[:, None, :, :, 2]
    d = 1 / (w0 * iz[..., 0] + w1 * iz[..., 1] + w2 * iz[..., 2])
    d = torch.where(inside, d, torch.full_like(d, float("inf")))
    best, bi = d.min(-1)
    bi = torch.where(best.isinf(), -1, bi)
    return bi.view(B, H, W).int(), best.view(B, H, W)


MAX_WALK = 16


def antialias_ref(img, fv, idx, depth, sil, nbr, stats=None):
    """Same rule and face walk as the kernel, vectorized over pixel pairs; differentiable in img and fv.
    stats: optional dict, gets the number of foreground/background pairs and how many of them found an edge."""
    B, H, W, C = img.shape
    nbr = nbr.long()
    src_img = img.reshape(-1, C)
    out = src_img
    flat_id, flat_d = idx.reshape(-1).long(), depth.reshape(-1)
    n = torch.arange(B * H * W, device=img.device)
    b, y, x = n // (H * W), n // W % H, n % W
    ux = (x.to(fv.dtype) + 0.5) * 2 / W - 1
    uy = 1 - (y.to(fv.dtype) + 0.5) * 2 / H
    for horiz in (True, False):
        keep = (x + 1 < W) if horiz else (y + 1 < H)
        p = n[keep]
        q = p + (1 if horiz else W)
        ip, iq = flat_id[p], flat_id[q]
        m = ip != iq
        p, q, ip, iq = p[m], q[m], ip[m], iq[m]
        p_front = (iq < 0) | ((ip >= 0) & (flat_d[p] < flat_d[q]))
        f, o, T = torch.where(p_front, p, q), torch.where(p_front, q, p), torch.where(p_front, ip, iq)
        bb = b[f]
        ui, vi = (0, 1) if horiz else (1, 0)
        cu = ux if horiz else uy
        uf, uo, lv = cu[f], cu[o], (uy if horiz else ux)[f]
        # walk with ids only (no gradient); then recompute the crossing on the final face with autograd
        entry = torch.full_like(T, -1)
        t_prev = torch.zeros_like(uf)
        active = torch.ones_like(T, dtype=torch.bool)
        found = torch.zeros_like(active)
        edge = torch.zeros_like(T)
        with torch.no_grad():
            for _ in range(MAX_WALK):
                V = fv[bb, T]
                ts = []
                for e in range(3):
                    au, av = V[:, e, ui], V[:, e, vi]
                    bu, bv = V[:, (e + 1) % 3, ui], V[:, (e + 1) % 3, vi]
                    da, db = av - lv, bv - lv
                    ok = (da * db < 0) & (entry != e)
                    s = da / torch.where(ok, da - db, torch.ones_like(da))
                    t = (au + s * (bu - au) - uf) / (uo - uf)
                    ok = ok & (t >= t_prev) & (t <= 1)
                    ts.append(torch.where(ok, t, torch.full_like(t, 2.0)))
                tmin, be = torch.stack(ts, 1).min(1)
                active = active & (tmin <= 1)
                is_sil = ((sil[bb, T].long() >> be) & 1).bool()
                hit = active & is_sil
                found = found | hit
                edge = torch.where(hit, be, edge)
                active = active & ~is_sil
                N = nbr[T, be].clamp(min=0)
                ent = (nbr[N] == T[:, None]).long().argmax(1)
                T = torch.where(active, N, T)
                entry = torch.where(active, ent, entry)
                t_prev = torch.where(active, tmin, t_prev)
        if stats is not None:
            fgbg = (ip < 0) | (iq < 0)
            stats["fgbg_pairs"] = stats.get("fgbg_pairs", 0) + int(fgbg.sum())
            stats["fgbg_found"] = stats.get("fgbg_found", 0) + int((fgbg & found).sum())
        T, e, f, o, bb, uf, uo, lv = (z[found] for z in (T, edge, f, o, bb, uf, uo, lv))
        V = fv[bb, T]
        rows = torch.arange(len(T), device=img.device)
        a_, b_ = V[rows, e], V[rows, (e + 1) % 3]
        au, av, bu, bv = a_[:, ui], a_[:, vi], b_[:, ui], b_[:, vi]
        s = (av - lv) / (av - bv)
        t = (au + s * (bu - au) - uf) / (uo - uf)
        far = t > 0.5
        delta = torch.where(far, t - 0.5, 0.5 - t)
        tgt, src = torch.where(far, o, f), torch.where(far, f, o)
        out = out.index_add(0, tgt, delta[:, None].to(img.dtype) * (src_img[src] - src_img[tgt]))
    return out.view(B, H, W, C)
