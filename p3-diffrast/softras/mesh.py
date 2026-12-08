"""Meshes, cameras and mesh regularizers for the fitting demo."""
import math

import torch


def icosphere(subdiv, device="cuda"):
    """Unit icosphere: (verts [V, 3], faces [F, 3] int64), counter-clockwise seen from outside."""
    t = (1 + math.sqrt(5)) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
         [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    verts = [list(map(float, p)) for p in v]
    for _ in range(subdiv):
        mid, nf = {}, []

        def midpoint(i, j):
            k = (min(i, j), max(i, j))
            if k not in mid:
                verts.append([(a + b) / 2 for a, b in zip(verts[i], verts[j])])
                mid[k] = len(verts) - 1
            return mid[k]

        for a, b, c in f:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    verts = torch.tensor(verts, device=device)
    return verts / verts.norm(dim=1, keepdim=True), torch.tensor(f, device=device)


def look_at_cameras(n_views, elevation_deg=30.0, distance=2.732, device="cuda"):
    """Eyes on a ring around the origin, all looking at it. Returns eye [N, 3] and rotation rows [N, 3, 3]."""
    az = torch.arange(n_views, device=device) * (2 * math.pi / n_views)
    el = math.radians(elevation_deg)
    eye = distance * torch.stack([math.cos(el) * torch.sin(az), torch.full_like(az, math.sin(el)),
                                  math.cos(el) * torch.cos(az)], -1)
    fwd = -eye / eye.norm(dim=1, keepdim=True)
    up = torch.tensor([0.0, 1.0, 0.0], device=device).expand_as(fwd)
    right = torch.nn.functional.normalize(torch.cross(fwd, up, dim=1), dim=1)
    true_up = torch.cross(right, fwd, dim=1)
    return eye, torch.stack([right, true_up, fwd], 1)


def project(verts, eye, rot, fov_deg=30.0):
    """World verts [V, 3] -> per-view [N, V, 3]: (x_ndc, y_ndc, view depth). Perspective, y up."""
    v = torch.einsum("nij,nvj->nvi", rot, verts[None] - eye[:, None])
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    return torch.stack([f * v[..., 0] / v[..., 2], f * v[..., 1] / v[..., 2], v[..., 2]], -1)


def neighbors(faces, n_verts):
    """Uniform Laplacian as a sparse [V, V] matrix: L v = v - mean(neighbors of v)."""
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = torch.unique(torch.cat([e, e.flip(1)]), dim=0)
    deg = torch.bincount(e[:, 0], minlength=n_verts).float()
    w = -1.0 / deg[e[:, 0]]
    idx = torch.cat([e.T, torch.arange(n_verts, device=faces.device).repeat(2, 1)], 1)
    val = torch.cat([w, torch.ones(n_verts, device=faces.device)])
    return torch.sparse_coo_tensor(idx, val, (n_verts, n_verts), check_invariants=False).coalesce()


def laplacian_loss(verts, lap):
    return (torch.sparse.mm(lap, verts) ** 2).sum(1).mean()


def chamfer(a, b):
    """Symmetric mean squared nearest-neighbour distance between point sets [N, 3] and [M, 3]."""
    d = torch.cdist(a, b)
    return (d.min(1).values ** 2).mean() + (d.min(0).values ** 2).mean()


def sample_surface(verts, faces, n, generator=None):
    """n points uniformly by area on the mesh surface."""
    v = verts[faces]
    area = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1).norm(dim=1)
    fi = torch.multinomial(area, n, replacement=True, generator=generator)
    u = torch.rand(n, 2, device=verts.device, generator=generator)
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    t = v[fi]
    return t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + u[:, 1:] * (t[:, 2] - t[:, 0])


def load_obj(path, device="cuda"):
    """Triangle OBJ -> verts [V, 3], faces [F, 3] int64, face uvs [F, 3, 2] (None if the file has no vt)."""
    v, vt, f, ft = [], [], [], []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "vt":
                vt.append([float(x) for x in p[1:3]])
            elif p[0] == "f":
                c = [x.split("/") for x in p[1:]]
                assert len(c) == 3, "triangles only"
                f.append([int(x[0]) - 1 for x in c])
                if len(c[0]) > 1 and c[0][1]:
                    ft.append([int(x[1]) - 1 for x in c])
    verts = torch.tensor(v, device=device)
    faces = torch.tensor(f, device=device)
    uv = torch.tensor(vt, device=device)[torch.tensor(ft, device=device)] if ft else None
    return verts, faces, uv


def normalize(verts, radius=0.5):
    """Center the bounding box at the origin and scale the farthest vertex to `radius`."""
    v = verts - (verts.amax(0) + verts.amin(0)) / 2
    return v * (radius / v.norm(dim=1).max())


def face_colors_from_texture(uv, tex):
    """Mean texture color over 7 points per face (center, toward each corner, toward each edge midpoint).
    uv [F, 3, 2] with v up; tex [H, W, 3] float. Nearest-texel lookup."""
    w = torch.tensor([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 4, 4], [4, 1, 4], [4, 4, 1]],
                     dtype=uv.dtype, device=uv.device)
    w = w / w.sum(1, keepdim=True)
    p = torch.einsum("sk,fkc->fsc", w, uv)
    H, W = tex.shape[:2]
    col = (p[..., 0] * W).long().clamp(0, W - 1)
    row = ((1 - p[..., 1]) * H).long().clamp(0, H - 1)
    return tex[row, col].mean(1)


def subdivide(verts, faces):
    """Split each face into 4 at its edge midpoints (no smoothing), the same way icosphere() does: the children of
    face i are faces 4i..4i+3, so per-face data carries over with repeat_interleave(4)."""
    F, V = faces.shape[0], verts.shape[0]
    e = torch.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1)  # [F, 3, 2]
    key = e.min(-1).values * V + e.max(-1).values
    uniq, inv = torch.unique(key.flatten(), return_inverse=True)
    mid = V + inv.view(F, 3)  # ab, bc, ca
    a, b, c = faces.unbind(1)
    ab, bc, ca = mid.unbind(1)
    nf = torch.stack([torch.stack([a, ab, ca], 1), torch.stack([b, bc, ab], 1), torch.stack([c, ca, bc], 1),
                      torch.stack([ab, bc, ca], 1)], 1).view(-1, 3)
    i, j = uniq // V, uniq % V
    return torch.cat([verts, (verts[i] + verts[j]) / 2]), nf


def remesh(verts, faces, n_faces, iterations=10):
    """Isotropic remeshing (MeshLab's explicit remeshing: split, collapse, flip, tangential relaxation, reprojection
    onto the input surface) to equilateral-ish triangles, with the edge length chosen for about n_faces faces."""
    import pymeshlab
    v = verts[faces]
    area = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1).norm(dim=1).sum().item() / 2
    edge = math.sqrt(4 * area / (math.sqrt(3) * n_faces))
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(verts.detach().cpu().double().numpy(), faces.cpu().int().numpy()))
    ms.meshing_isotropic_explicit_remeshing(iterations=iterations, targetlen=pymeshlab.PureValue(edge))
    m = ms.current_mesh()
    return (torch.tensor(m.vertex_matrix(), dtype=verts.dtype, device=verts.device),
            torch.tensor(m.face_matrix(), dtype=torch.int64, device=verts.device))


def nearest_face(src_verts, src_faces, dst_verts, dst_faces, chunk=4096):
    """For each destination face, the source face whose centroid is nearest to its centroid."""
    a, b = src_verts[src_faces].mean(1), dst_verts[dst_faces].mean(1)
    return torch.cat([torch.cdist(b[i:i + chunk], a).argmin(1) for i in range(0, len(b), chunk)])
