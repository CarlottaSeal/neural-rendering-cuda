# Project 3 — Differentiable soft rasterizer

A soft rasterizer in the style of SoftRas (Liu et al. 2019), written as a dense PyTorch reference and as CUDA
forward and backward kernels. The demo uses it to fit mesh vertices to multi-view silhouettes, then to shading and
a per-face albedo, on generated shapes and on a real mesh (Spot, a textured cow). A second path, a hard
rasterizer with analytic antialiasing (the nvdiffrast approach to edge
gradients), is built and compared on the same fits.

A hard rasterizer has no useful gradient with respect to vertex positions, because a pixel's coverage is a step
function of where the edges are. SoftRas replaces the step with a sigmoid of the signed squared distance to the
triangle and replaces the z-buffer with a softmax over depth. That makes every pixel near an edge a smooth function
of the vertices, so a silhouette loss can move them.

## Model

For pixel p and projected face j:

```
d_j^2   squared distance from p to the triangle's boundary (closest of the three edges)
x_j     = +d_j^2 / sigma inside the triangle, -d_j^2 / sigma outside
D_j     = sigmoid(x_j)                                                   coverage
S       = 1 - prod_j (1 - D_j)  = 1 - exp(-sum_j softplus(x_j))          silhouette
z_j     depth from the barycentrics clamped to [0, 1] and renormalized, interpolated in 1/depth,
        mapped to [0, 1] by (zfar - depth) / (zfar - znear), so larger is nearer
I       = softmax over { log D_j + z_j / gamma for each face, eps / gamma for the background }
          weighting the face colors and the background color
```

Two choices keep the math stable in fp32:

- The silhouette is accumulated in log space, as a sum of softplus terms. With 5k faces and sigma = 1e-4 a direct
  product of (1 - D_j) underflows. The log form also makes the gradient division-free:
  dS/dx_j = (1 - S) D_j.
- The color softmax uses log D_j (computed as -softplus(-x_j)), not D_j inside the exponent. It runs online in
  one pass over the faces, with a running max, sum and weighted color, the way FlashAttention does.

Faces outside the triangle with D_j < 1e-4 are skipped (x_j < -log(1e4 - 1)). The skip is applied identically in
the reference and the kernels, so it is part of the definition rather than an approximation. It is also what
makes culling possible: each face's bounding box, grown by sqrt(9.21 sigma), contains every pixel the face touches.

## Kernels (`csrc/softras.cu`)

**Forward.** One thread per pixel. The block stages 256 faces at a time in shared memory, and each thread walks
them and updates its online softmax and its softplus sum. Each pixel writes rgb and S plus two numbers for the
backward: the softplus sum L (so 1 - S = exp(-L)) and the log-sum-exp of the color logits.

**Backward.** It walks the faces again and recomputes each fragment. From the saved log-sum-exp it gets the
softmax weight w_j without another pass, and it propagates two scalars, dL/dx_j and dL/dz_j, into the nine vertex
coordinates:

```
dL/dx_j = gS (1 - S) D_j + gl (1 - D_j)             gl = sum_c gI_c w_j (C_jc - I_c)
dL/dz_j = gl / gamma
x -> closest-segment point q = (1 - t) e0 + t e1: d(d^2)/d e0 = -2 (p - q)(1 - t), d/d e1 = -2 (p - q) t
z -> 1/depth interpolation -> renormalized clamp -> barycentrics -> cross products and the triangle area
```

Each contributing fragment then adds 9 vertex gradients and 3 color gradients to its face with `atomicAdd`.

Three versions are kept behind a `version` argument so each change can be measured on its own:

| version | pixels per block | faces per pixel | backward atomics |
|---|---|---|---|
| 0 | 256 consecutive pixels | every face, rejected by its box one at a time | one set per contributing fragment |
| 2 | a 16×16 tile | only faces whose box meets the tile, compacted with `__ballot_sync` + `__popc` while staging | same as 0 |
| 1 (default) | a 16×16 tile | same as 2 | summed over the warp with `__shfl_xor_sync` first when more than one lane touched the face; one lane writes |

## Correctness (`tests/test_softras.py`)

The PyTorch reference passes `gradcheck` in fp64. The kernels are compared with the reference in fp64. The error
is the max absolute difference divided by the max magnitude, and the test asserts that CUDA is within 10× of what
the same reference reaches in fp32. All three versions pass:

| case | output | torch fp32 | CUDA v0 | CUDA v2 | CUDA v1 |
|---|---|---|---|---|---|
| 40 random overlapping faces, 32×32, σ 1e-3, γ 1e-2 | image | 4.6e-6 | 2.9e-6 | 2.9e-6 | 2.9e-6 |
| | d verts | 2.6e-6 | 5.2e-6 | 4.9e-6 | 5.0e-6 |
| | d colors | 1.8e-6 | 3.5e-6 | 3.6e-6 | 3.3e-6 |
| same faces, σ 1e-4, γ 1e-4 (the fitting settings) | image | 2.2e-4 | 2.2e-4 | 2.2e-4 | 2.2e-4 |
| | d verts | 1.5e-4 | 3.0e-4 | 3.0e-4 | 3.0e-4 |
| | d colors | 2.3e-5 | 5.9e-5 | 5.8e-5 | 5.8e-5 |
| icosphere, 320 faces, 2 views, 64×64 | image | 3.5e-4 | 2.9e-4 | 2.9e-4 | 2.9e-4 |
| | d verts | 5.5e-4 | 8.3e-4 | 8.3e-4 | 8.3e-4 |
| | d colors | 1.5e-4 | 2.2e-4 | 2.2e-4 | 2.2e-4 |

The errors of about 1e-4 at σ = γ = 1e-4 are fp32 rounding, and the fp32 PyTorch reference shows them too:
1/σ = 1e4 multiplies squared distances on the order of 1e-4.

## Benchmarks

RTX 5070 Ti, CUDA event time, median of 20. The workload is an icosphere with 5120 faces seen from 24 views
(the fitting workload).

| | forward 64² | fwd + bwd 64² | forward 128² | fwd + bwd 128² |
|---|---|---|---|---|
| v0 | 1.058 ms | 2.725 ms | 2.427 ms | 6.965 ms |
| v2: tiles + culling | 0.206 ms | 0.618 ms | 0.327 ms | 1.755 ms |
| v1: + warp-reduced atomics | 0.206 ms | 0.661 ms | 0.325 ms | 1.126 ms |

For reference, the dense PyTorch implementation takes 28.9 ms for the forward alone with 1280 faces, 4 views and
64×64, against 0.038 ms for the kernel.

- Tile culling is worth 5× on the forward and 4× on fwd+bwd at 64². Under v0 each pixel still loads and tests all
  5120 boxes. In this benchmark a 16×16 tile keeps 347 faces on average at 64² (7% of them) and 128 at 128², and
  the box test runs once per face per tile instead of once per face per pixel.
- The warp reduction depends on how many lanes hit the same face. At 64² the median face covers 1.5 pixels, so
  most warps have one contributing lane, and the reduction's 12 × 5 shuffles cost more than the atomics they
  save. At 128² the median face covers 5.8 pixels, and fwd+bwd drops by 36% (1.755 → 1.126 ms). v1 is the default
  because it loses 7% at 64² and gains 36% at 128².
- Fitting time, with everything else unchanged: the noisy-sphere fit took 11.6 s with the first kernel
  (3.8 ms/iteration) and takes 7.2 s with v1 (2.4 ms/iteration).

## Demo: mesh from silhouettes (`fit_mesh.py`)

The fit optimizes a per-vertex displacement with Adam (lr 1e-3, 3000 iterations). It uses 24 training views on a
ring at 30° elevation, 64×64 silhouettes and σ = 1e-4. The loss is (1 − soft IoU) + λ · uniform Laplacian. The
evaluation renders 16 held-out views (8 at −20° and 8 at 60° elevation) at 128×128 with σ = 1e-6, thresholded at
0.5. Chamfer distance uses 20k surface samples on each mesh. The "floor" is the Chamfer of the target against
itself, which is nonzero because the two sample sets differ.

**Noisy sphere.** The target is an icosphere (2562 vertices, 5120 faces) of radius 0.5. The start is the same mesh
with N(0, 0.05²) noise on every coordinate. Vertex correspondence is known, so the vertex error can be measured.

| | held-out IoU | vertex RMSE | radial RMSE | Chamfer |
|---|---|---|---|---|
| init | 0.751 | 0.0866 | 0.0495 | 1.71e-3 |
| final, λ = 5000 | 0.991 | 0.0083 | 0.0020 | 1.09e-4 |
| final, λ = 0 | 0.969 | 0.1059 | 0.0395 | 2.28e-3 |
| floor | 1 | 0 | 0 | 1.00e-4 |

![noisy sphere: target, init, final](images/noisy_shaded.png)

*Rows: target, init, final; four of the training views, flat-shaded through the color path of the same rasterizer.*

The silhouettes alone (λ = 0) reach a held-out IoU of 0.969 but leave the mesh worse than it started: the vertex
error grows from 0.087 to 0.106. Silhouettes only constrain the vertices that end up on some view's outline. An
interior vertex can sit anywhere along its view rays, and the noise pushes faces over each other. The Laplacian
supplies the missing prior. λ is large because the IoU loss is O(1) while the Laplacian of a 2562-vertex sphere
is O(1e-5).

The remaining vertex RMSE (0.0083) is mostly tangential. The radial error is 0.0020, and the Laplacian does not
pull vertices back to their own positions along the surface, only to a smooth surface.

**Sphere to cube.** The target is the same icosphere with each vertex divided by its largest |coordinate| (a cube
of half-size 0.42). The start is the sphere.

| | held-out IoU | Chamfer |
|---|---|---|
| init | 0.741 | 8.19e-3 |
| final, λ = 500 (default) | 0.987 | 8.3e-4 |
| final, λ = 50 | 0.990 | 8.5e-4 |
| floor | 1 | 1.30e-4 |

![sphere to cube: target, init, final](images/cube_shaded.png)

The fit recovers the cube's outline (IoU 0.987) but not its flat faces. The shaded rows show ripples on them, and
the Chamfer stays 6× above the floor. There are two causes:

- A flat face of a convex object projects to the interior of the silhouette in most views, so the loss barely
  sees it.
- The uniform Laplacian pulls toward a smooth, sphere-like surface, so it rounds the corners and edges. λ = 50
  keeps sharper edges but more wrinkles; λ = 500 trades the other way. Both land at the same Chamfer.

The target mesh itself has a wavy top edge, because pushing an icosphere out to a cube puts few vertices along the
cube's edges.

Two fp32 runs of the same fit differ slightly (Chamfer 7.5e-4 and 8.3e-4 for λ = 500), because the float atomics
in the backward add in a different order on each run.

**Adding a shading loss (`--shade`).** Silhouettes cannot see a flat face, but its shading can. Each face is
colored by n · (direction to the eye) of the view rendering it. Each view therefore lights what it sees, and every
visible face's color depends on its normal. The loss adds the MSE between the rendered images and the target's
images rendered the same way. Its gradient reaches the vertices through the color path: d colors → normals →
vertices, plus d z → depth order. The silhouette term and the Laplacian stay as before.

| cube, λ = 500 | held-out IoU | Chamfer |
|---|---|---|
| silhouettes only | 0.987 | 8.1e-4 |
| + shade 1, γ 1e-4 | 0.989 | 4.4e-4 |
| + shade 100, γ 1e-4 | 0.992–0.993 (3 runs) | 2.7e-4 – 3.6e-4 |
| + shade 100, γ 1e-3 | 0.995–0.996 (3 runs) | 1.41e-4 – 1.46e-4 |
| silhouettes only, γ 1e-3 | 0.987 | 7.3e-4 |
| floor | 1 | 1.30e-4 |

![sphere to cube with the shading loss](images/cube_shade_loss.png)

With shade 100 and γ = 1e-3 the Chamfer is 1.1× the sampling floor, and the shaded rows match the target down to
its wavy top edge. The softer color softmax matters: γ = 1e-3 beats γ = 1e-4 by about 2× at the same weight, and
γ = 1e-2 gives about the same result as 1e-3 (1.44e-4, one run). γ has no effect without the shading loss, since
the silhouette does not depend on it. A weight of 1000 is too much (IoU 0.965, Chamfer 1.1e-3); the image term
then overrides the silhouette. The cube start is deterministic, so the three runs differ only in atomic order.
That spread is what separates real differences from noise in this table.

On the noisy sphere the same loss (shade 100, γ 1e-3, λ 5000) lowers the vertex RMSE from 0.0083 to 0.0052. Held-out
IoU goes from 0.991 to 0.994, and the Chamfer from 1.09e-4 to 1.07e-4. The loss costs 3.8 ms per iteration instead
of 2.4 ms, which is the color path's softmax and the per-face colors in PyTorch.

**Per-face albedo (`--albedo`).** This adds a texture of the simplest kind: one RGB albedo per face, optimized
together with the vertices. The target cube carries a 3D color checker evaluated at its face centers, with each
channel flipping along its own axis and values of 0.15 or 0.85. The image term renders albedo × (n · to-eye). The
fit starts from the gray sphere (albedo 0.5) and stores the albedo as sigmoid logits with their own Adam learning
rate (5e-2). The shading varies from view to view and the albedo does not, which is what lets the two separate.
The settings are the same as above (shade 100, γ 1e-3, λ 500).

| cube + albedo | held-out IoU | Chamfer | held-out PSNR | albedo RMSE, seen faces | median \|error\|, seen faces |
|---|---|---|---|---|---|
| init | 0.741 | 8.19e-3 | 15.5 dB | 0.350 | 0.350 |
| final, 64² | 0.995 | 1.8e-4 – 1.9e-4 | 29.3 dB | 0.185 | 0.014 |
| final, 128² | 0.996 | 1.33e-4 | 30.3 dB | 0.185 | |

![cube with per-face albedo: target, init, final](images/cube_albedo.png)

![the same fit from held-out views: target (top), final (bottom)](images/cube_albedo_heldout.png)

*Top: four training views; rows are target, init, final. Bottom: four held-out views; rows are target and final.
These are rendered with a fixed light, not the head-light used for training. The two below-the-ring views
(left) show the underside, which no training view sees.*

"Seen" means a training view lights the face: 4268 of the 5120 faces. The rest are on the underside, and their
albedo never moves from gray. That accounts for the dark bottoms in the held-out views and the gap between the
seen and all-face RMSE (0.185 vs 0.217).

The error is a tail, not a uniform blur. The median face is within 0.014 of its true albedo, but the RMSE is 0.185,
and resolution does not change it (it is the same at 128²). About half of the tail comes from faces sliding along
the surface during the fit. Scored against the checker color at each face's current position instead of at its
index's target position, the RMSE drops to 0.101. The silhouette, image and Laplacian terms are all indifferent to
tangential motion, so a face can end up in the neighboring checker square and correctly learn that square's color.
The remainder is not broken down further; faces that straddle a color boundary after sliding are a likely
contributor.

The geometry is barely affected by the extra unknowns: Chamfer is 1.8e-4 against 1.4e-4 for the gray cube. Joint
fitting costs 4.2 ms per iteration at both 64² and 128². At this size the step is bound by the PyTorch ops around
the kernels, not by rasterization.

## A real mesh: Spot (`--task spot`)

The sphere and cube targets are generated from the same icosphere, which makes them convenient to measure but not
much to look at. Spot is Keenan Crane's cow: 2930 vertices, 5856 faces, manifold and genus 0, released into the
public domain with a texture. It is a real target with a different tessellation from the mesh being fitted. That
mesh is still the 5120-face icosphere, so there is no vertex correspondence and only the image and Chamfer metrics
apply. The target's per-face albedo is the mean texture color over 7 points of each face. Spot is scaled so its
farthest vertex is at 0.6.

Training uses 48 views, rings of 24 at 0° and 45° elevation, at 128². Held-out views are the same as before (−20°
and 60°). Settings: shade 100, γ 1e-3, λ 500, 3000 iterations, and per-face albedo fitted jointly.

| Spot, from a sphere | held-out IoU | Chamfer | held-out PSNR | fit time |
|---|---|---|---|---|
| init (sphere) | 0.474 | 7.1e-2 | 15.0 dB | |
| silhouettes only | 0.988 | 1.74e-4 | | 12.3 s |
| silhouettes only, hard + AA | 0.988 | 1.16e-4 | | 8.6 s |
| silhouettes + shading + albedo | 0.991 | 6.7e-5 | 28.6 dB | 15.9 s |
| floor | 1 | 5.5e-5 | | |

![Spot from a sphere: target, init, final](images/spot.png)

*Rows: target, init, final; four training views at 0° elevation, rendered at 256² with a fixed light.*

![Spot from held-out views: target (top), final (bottom)](images/spot_heldout.png)

With the shading and albedo terms the sphere grows four legs, ears, horns and the muzzle. The Chamfer is 1.2× the
sampling floor, and the color patches land in the right places. Three things are visibly wrong:

- **The neck.** It is the largest deformation from the sphere, so its faces are stretched into long slivers, and
  their per-face colors smear (the streaks on the neck in both figures).
- **Between the legs, seen from below** (−20°, second held-out view). No training view sees this region well, and
  it is the messiest part of the result.
- **Fine color.** One color per face on 5120 faces blurs small patches; the eyes are a few faces each.

Silhouettes alone recover the outline about as well (IoU 0.988), but not what the outline does not show:

![Spot from silhouettes only: target, init, final](images/spot_silhouette_only.png)

The muzzle and the concave regions of the face stay flat, and the Chamfer is 2.6× higher than with shading. The
hard + AA path, silhouettes only, lands between the two (1.16e-4). Unlike on the cube, it does better than the soft
path here.

**Finer mesh.** A 20480-face icosphere (subdivision 5) did worse, not better:

| subdivision 5, λ | 500 | 2000 | 8000 | 32000 |
|---|---|---|---|---|
| held-out IoU | 0.958 | 0.977 | 0.984 | 0.983 |
| Chamfer | 4.8e-4 | 2.0e-4 | 1.0e-4 | 1.2e-4 |

At λ 500 the finer mesh tangles; its faces fold over each other on the neck and back. A stronger Laplacian helps,
but none of these weights reaches the 5120-face result (6.7e-5), and each fit takes 39 s. On the 5120-face mesh,
λ 200 and λ 500 with 6000 iterations both land at 6.6e-5, which is the plateau at that resolution.

**Coarse to fine (`--stages 2 --alb_smooth 0.1`).** The fix is to fit the 5120-face mesh first, then split every
face into 4 at its edge midpoints (20480 faces, the same order `icosphere` produces) and keep fitting from there.
Each child face starts with its parent's albedo, and each stage runs 3000 iterations with a fresh Adam.

The geometry improves at once: Chamfer 6.1e-5 and IoU 0.993, against 6.7e-5 / 0.991 for one stage. Scaling λ by 1,
4 or 16 at the second stage gives 6.1e-5 / 6.1e-5 / 6.3e-5, and three stages from 1280 faces give 6.4e-5. The color
got worse, though: PSNR 28.1 dB, against 28.6 dB for one stage. Each face now covers less than half a pixel of a
128² training view, so a face's albedo is barely constrained, and the result is colored speckle. Training at 256²
only brings it to 28.5 dB, at 1.7× the time.

An L1 penalty on the albedo difference across each edge fixes it. L1 keeps the boundaries of the color patches
sharp, where a squared penalty would blur them.

| Spot, shading + albedo | stages | faces | albedo smoothness | held-out IoU | Chamfer | held-out PSNR | fit time |
|---|---|---|---|---|---|---|---|
| one stage | 1 | 5120 | 0 | 0.991 | 6.7e-5 | 28.6 dB | 16 s |
| one stage | 1 | 5120 | 0.1 | 0.991 | 6.6e-5 | 29.9 dB | 17 s |
| coarse to fine | 2 | 20480 | 0 | 0.993 | 6.1e-5 | 28.1 dB | 58 s |
| coarse to fine | 2 | 20480 | 0.01 | 0.993 | 6.0e-5 | 29.5 dB | 61 s |
| coarse to fine | 2 | 20480 | **0.1** | **0.993** | **5.9e-5** | **30.5 / 30.8 dB** (2 runs) | 61 s |
| coarse to fine | 2 | 20480 | 1 | 0.993 | 6.2e-5 | 28.6 dB | 61 s |
| floor | | | | 1 | 5.5e-5 | | |

![Spot, coarse to fine with albedo smoothness: target, init, final](images/spot_c2f.png)

![the same fit from held-out views: target (top), final (bottom)](images/spot_c2f_heldout.png)

Compared with the one-stage figures above, the neck streaks are gone, the region between the legs seen from below
is clean, and the color patches have sharper edges. The Chamfer is 1.06× the sampling floor. One light streak
remains along the back in the top-down held-out view. The second stage costs about 15 ms per iteration, against 5.3 ms
at 5120 faces (from the 61 s total minus the 16–17 s of a one-stage fit); the soft rasterizer's work grows with the
face count.

**The streak on the back (`diagnose_streak.py`).** `fit_mesh.py` saves the fitted mesh (`mesh.pt`). Rendering it
from the held-out view where the streak shows separates geometry from color:

![streak diagnosis](images/spot_streak_diagnosis.png)

*Top: target, fit, fit geometry with a gray albedo. Bottom: target albedo unlit, fit albedo unlit, and each face's
sliver measure (longest edge² / area, 1 for an equilateral triangle; blue 1 to red 30).*

The streak is both. The geometry has thin creases on the back of the head and neck (top right), and the albedo
breaks the black patch on the back of the neck into fragments with a light band through it (bottom middle). Both sit
where the faces are slivers (bottom right). 1014 of the 20480 faces have a sliver measure above 10. The fit's
median is 2.4 and its 99th percentile 22.7, against 1.7 and 3.6 for Spot's own mesh. The neck is where the sphere
was stretched the most. Its faces were pulled into strips that cover almost no pixels, so the images barely
constrain their color, and the albedo smoothness pulls them toward the white around them.

The uniform Laplacian keeps the surface smooth but says nothing about triangle shape. A penalty on the variance of
the edge lengths (`--edge`) does not fix it:

| edge-length weight | 0 | 0.01 | 0.1 | 1 |
|---|---|---|---|---|
| Chamfer | 6.1e-5 | 6.2e-5 | 6.6e-5 | 1.0e-4 |
| held-out PSNR | 30.8 dB | 30.5 dB | 30.4 dB | 29.0 dB |
| faces with sliver measure > 10 | 1014 | | 1363 | 534 |

At 0.1 it does not even reduce the slivers. At 1 it halves them but costs 1.8 dB, because a cow needs short edges on
its legs and long ones on its body, and a global edge-length penalty fights the shape. The fix that matches the
cause is to change the connectivity rather than the positions.

**Remeshing between the stages (`--refine remesh`).** Instead of splitting each face in 4, the coarse fit is
remeshed isotropically to about 4× the faces. This uses MeshLab's explicit remeshing through pymeshlab (Botsch &
Kobbelt: split long edges, collapse short ones, flip toward valence 6, relax tangentially, reproject onto the input
surface; 10 rounds). The target edge length is chosen from the surface area. Each new face takes the albedo of the
old face with the nearest centroid. The result stays closed (no boundary edges) and keeps its orientation, and the
fit continues from there with everything else unchanged.

| Spot, 2 stages, albedo smoothness 0.1 | faces | Chamfer | held-out PSNR | sliver > 10 | sliver 99th pct | fit time |
|---|---|---|---|---|---|---|
| subdivide | 20480 | 5.9e-5 – 6.1e-5 | 30.5 – 30.8 dB | 1014 | 22.7 | 61 s |
| **remesh** | ~20950 | **5.8e-5** | **32.7 – 33.0 dB** (2 runs) | **137** | **7.8** | 56 s |
| Spot's own mesh | 5856 | (floor 5.5e-5) | | | 3.6 | |

![Spot, coarse to fine with remeshing: target, init, final](images/spot_remesh.png)

![the same fit from held-out views: target (top), final (bottom)](images/spot_remesh_heldout.png)

![streak diagnosis after remeshing](images/spot_remesh_diagnosis.png)

*Same panels as the diagnosis above. The sliver map is almost uniformly blue, the black patch on the back of the
neck is whole, and the light streak is gone.*

PSNR gains 2.2 dB and Chamfer reaches 1.04× the sampling floor. A few thin creases remain in the gray geometry
render, where the slivers that survive are. The remeshing runs once, on the CPU: 0.4–0.6 s for a 5120-face mesh to 20000 faces, measured
on a sphere. Remeshing
inside the second stage as well (continuous remeshing) would catch slivers that form during it, which is not done.

## Edge gradients: hard rasterizer + analytic antialiasing (`csrc/hardras.cu`, `softras/hard.py`)

This is the other way to get vertex gradients, the one nvdiffrast takes. Rasterize hard, then antialias the
silhouette edges analytically, so that the antialiased image is a continuous function of the edge positions.

- **Raster.** For each pixel, the nearest face whose triangle contains the pixel center (face id and view depth).
  It uses the same 16×16 tiles and ballot-compacted face lists as the soft kernel. It has no gradient.
- **Antialias.** For each horizontal and vertical pair of neighboring pixels with different face ids, take the
  nearer pixel's face. Find where the segment between the two centers leaves the visible surface through a
  silhouette edge: an edge whose neighboring face is back-facing or missing, which comes from mesh adjacency plus
  the view's front/back test. If the crossing is at t along the segment, the face covers t of it where the hard
  image assumes 1/2, so the pixel on the wrong side takes |t − 1/2| of the other's color. t is a function of the
  edge's two endpoints, and that is the only path from the loss to the vertices.
- **Walking across faces.** The first version checked only the edges of the face under the nearer pixel. On the
  test sphere it blended 0% of the outline pixels: faces near a silhouette are thin slivers, often under a pixel
  wide, so the segment leaves the first face through an interior edge. The kernel therefore walks: if the exit edge
  is not a silhouette edge, it steps into the face across it (front-facing, by definition) and continues, up to 16
  faces. Measured on the 5120-face sphere, as the share of foreground/background pixel pairs that find their edge:

  | faces walked, at most | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | 64² | 3.8% | 19.6% | 41.1% | 97.5% | 100% |
  | 128² | 0% | 6.9% | 49.5% | 100% | 100% |

  64 steps finds the same pairs as 16.

**Correctness (`tests/test_hardras.py`).**

- Raster: the face ids equal a dense fp64 PyTorch rasterizer on 100% of pixels (random overlapping faces, and the
  sphere), and depth agrees to 8e-7 relative.
- Antialias: the image, image gradient and vertex gradient match an fp64 PyTorch reference of the same rule and
  walk to within 4e-5 relative (random overlapping faces) and 9e-7 relative (sphere).
- The reference passes `gradcheck` in fp64 with the ids held fixed. Between id changes the antialiased image is
  smooth in the vertices, so this checks the crossing and blend derivatives.

**Speed** (5120 faces, 24 views, silhouette only):

| | raster alone | fwd | fwd + bwd |
|---|---|---|---|
| hard + AA, 64² | 0.109 ms | 0.442 ms | 0.594 ms |
| soft, 64² | | 0.219 ms | 0.659 ms |
| hard + AA, 128² | 0.262 ms | 0.501 ms | 0.638 ms |
| soft, 128² | | 0.328 ms | 1.140 ms |

The hard forward is slower than the soft one. The raster kernel is only a quarter of it; the rest is the
silhouette flags (a few small PyTorch ops per call), the image conversion and the antialias kernel, not broken down
further. The backward is cheap because only pixel pairs on an edge do any work. In the fit, both paths cost
2.4–2.8 ms per iteration, which is mostly the PyTorch around them.

**Fitting with edge gradients (`--raster hard`).** Same tasks, loss and evaluation as the soft path. The training
target is rendered with the hard path too.

| | held-out IoU | vertex RMSE | radial RMSE | Chamfer |
|---|---|---|---|---|
| noisy sphere, soft, 64² | 0.991 | 0.0083 | 0.0020 | 1.09e-4 |
| noisy sphere, hard + AA, 64² | 0.992 | 0.0080 | 0.0028 | 1.16e-4 |
| noisy sphere, hard + AA, 128² | 0.994 | 0.0077 | | 1.08e-4 |
| cube, soft, 64² (λ 500) | 0.987 | | | 8.1e-4 |
| cube, hard + AA, 64² (λ 500) | 0.980 | | | 2.0e-3 |
| cube, soft, 128² | 0.989 | | | 5.1e-4 |
| cube, hard + AA, 128² | 0.984 | | | 1.5e-3 |

On the noisy sphere the two are equivalent. On the cube the hard path ends about 3× worse in Chamfer at both
resolutions, with lumpier faces and dented corners:

![sphere to cube with edge gradients: target, init, final](images/cube_hard.png)

It is not a tuning or convergence issue as far as tried. λ 50 / 500 / 5000 gave 2.2e-3 / 2.0e-3 / 2.3e-3, 6000
iterations gave 2.0e-3, and lr 3e-3 gave 1.8e-3.

**Why: the gradient is unstable, not too narrow.** σ sets how soft the soft rasterizer is. As σ → 0 it becomes a hard
rasterizer, so sweeping σ on the cube (silhouettes only, λ 500) puts the hard path on a curve:

| | σ 1e-6 | 3e-6 | 1e-5 | 3e-5 | **1e-4** | 3e-4 | 1e-3 | hard + AA |
|---|---|---|---|---|---|---|---|---|
| cube Chamfer | 2.5e-3 | 2.5e-3 | 2.3e-3 | 1.4e-3 | **7.2e-4** | 1.1e-3 | 1.4e-3 | 2.0e-3 |
| gradient participation, start | 1907 | | 1227 | 1015 | 1583 | 1557 | 1757 | 1161 |
| gradient stability, start | 0.03 | | 0.35 | 0.68 | 0.86 | 0.87 | 0.91 | 0.64 |
| gradient stability, near the end | 0.62 | | 0.81 | 0.84 | 0.92 | 0.93 | 0.93 | 0.71 |

(`diagnose_support.py`.) Participation is (Σ|g_v|)² / Σ|g_v|², the number of the 2562 vertices the gradient is
effectively spread over. Stability is the cosine between the gradient at the current vertices and at the vertices
moved by a random 0.1 pixel, averaged over 8 draws. It is measured at the start (the sphere) and near the end (the
cube plus 0.005 noise).

My first guess, that the hard path reaches too few vertices, does not hold. Its participation (1161) is inside the
soft range (1015–1907), and σ 1e-6 spreads its gradient the widest of all while fitting the worst.

Stability does track the small-σ side. Moving the vertices by a tenth of a pixel turns the σ 1e-6 gradient almost
orthogonal (cosine 0.03), because which faces fall inside the cutoff and which pixel pairs blend changes
discontinuously. Adam is then following noise. The hard path's stability (0.64 / 0.71) sits between σ 1e-5 and 3e-5,
and so does its Chamfer.

The large-σ side is a different effect. The gradient is stable there, but a blurred silhouette weakens the image
term against the Laplacian. Lowering λ to 50 recovers part of it (σ 1e-3: 1.4e-3 → 1.0e-3; σ 3e-4: 1.1e-3 →
8.2e-4), and lowering it further to 5 wrinkles the faces (1.6e-3). Neither reaches σ 1e-4 (7.2e-4), so a blurred
silhouette also places the corners less precisely; that part is not isolated. σ 1e-4 is the balance point between a
noisy gradient and a blurred objective.

**It does not explain Spot.** On Spot (silhouettes only, 128²) the hard path wins: 1.16e-4 and 9.9e-5 in two runs,
against the soft path's best of 1.8e-4 at σ 1e-4 (σ 1e-5 / 3e-5 / 3e-4 / 1e-3 give 4.4e-4 / 4.9e-4 / 2.3e-4 / 4.2e-4).
My first guess there, that σ 1e-4 is too blurry at 128², is refuted: smaller σ is worse. A plausible reading is
that Spot's thin legs and horns reward an exact outline more than a smooth gradient, while the cube has no thin parts
and rewards stability. That has not been tested.

## Reproduce

From the repo root, in a VS x64 prompt (`scripts\p2_run.bat` sets one up; the extension builds on first use):

```powershell
scripts\p2_run.bat p3-diffrast\tests\test_softras.py
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task noisy --out outputs\p3\noisy
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task cube  --out outputs\p3\cube
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task noisy --lap 0 --out outputs\p3\noisy_lap0
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task cube --shade 100 --gamma 1e-3 --out outputs\p3\cube_shade
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task cube --shade 100 --gamma 1e-3 --albedo --out outputs\p3\cube_albedo
# Spot: https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/spot.zip, unzipped so that
# data\spot\spot_triangulated.obj and data\spot\spot_texture.png exist
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task spot --shade 100 --gamma 1e-3 --albedo --elev 0,45 --size 128 --fig 256 --out outputs\p3\spot
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task spot --elev 0,45 --size 128 --fig 256 --out outputs\p3\spot_sil
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task spot --stages 2 --alb_smooth 0.1 --shade 100 --gamma 1e-3 --albedo --elev 0,45 --size 128 --fig 256 --out outputs\p3\spot_c2f
scripts\p2_run.bat p3-diffrast\diagnose_streak.py     # after the spot_c2f fit above
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task spot --stages 2 --refine remesh --alb_smooth 0.1 --shade 100 --gamma 1e-3 --albedo --elev 0,45 --size 128 --fig 256 --out outputs\p3\spot_remesh
scripts\p2_run.bat p3-diffrast\tests\test_hardras.py
scripts\p2_run.bat p3-diffrast\diagnose_support.py
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task cube --sigma 1e-6 --out outputs\p3\cube_sigma1e-6   # and the other sigmas
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task noisy --raster hard --out outputs\p3\noisy_hard
scripts\p2_run.bat p3-diffrast\fit_mesh.py --task cube  --raster hard --out outputs\p3\cube_hard
```

Each fit writes `result.json` (metrics, loss log, timing), `silhouettes.png` and `shaded.png` into its directory,
plus `heldout.png` with `--albedo`.

## Lessons

- **The log-space silhouette was decided by the gradient.** The direct product of (1 − D_j) underflows, and its
  gradient needs a division by (1 − D_j). In log space the forward is a sum and the gradient is (1 − S) D_j.
- **Keep the backward's local arrays in registers.** The first tiled rewrite indexed the 12-float gradient array
  by the closest edge, a runtime value. nvcc moved the array to local memory, and v0's fwd+bwd went from 2.7 ms to
  17.4 ms because the array was zeroed through local memory once per pixel-face pair. Writing the segment
  gradient as three per-vertex weights with compile-time indices brought it back.
- **Culling at the tile level is where the time was.** The per-pixel box test in v0 was already cheap per face.
  But 5120 faces × 4096 pixels × 24 views is 500M tests, and most of them fail. Testing once per tile and
  compacting the survivors removes most of that work.
- **Warp-level reduction is not free.** It only pays when several lanes of a warp hit the same face, which depends
  on how many pixels a face covers. Measuring at two resolutions showed both sides.
- **Silhouettes need a prior.** The λ = 0 ablation fits the outlines better than the init but puts the vertices
  further from the truth. Held-out views and a vertex metric showed this; training IoU alone would not have.
- **A test that blends almost nothing passes trivially.** The first antialias kernel matched its reference
  exactly, because both found almost no edges: 0.1% of pixels blended on a sphere that filled the frame. Asserting
  that something is blended, then counting how many outline pairs find their edge, exposed the sub-pixel faces and
  led to the walk.
- **More unknowns need more constraint, not just more resolution.** Subdividing fixed the geometry, but per-face
  color on sub-pixel faces turned into speckle. Doubling the training resolution barely helped; a cheap prior (L1
  across edges) gained 2.4 dB.
- **Measure the mechanism, not just the outcome.** "The hard gradient reaches fewer vertices" sounded right and was
  wrong: participation did not track the results. A 0.1-pixel perturbation test showed what did, how stable the
  gradient direction is. A σ sweep on Spot then refuted the next guess, that σ 1e-4 is too blurry at 128².
- **Fix the cause, not the symptom.** The streak came from bad connectivity, not bad positions. A loss term on the
  positions (edge-length variance) traded fit for triangle shape. Changing the connectivity once (remeshing) fixed
  the shape and gained 2.2 dB.
- **A per-index metric can blame the wrong thing.** The albedo RMSE looked like a fitting failure, but the images
  matched. Scoring each face at its current position showed that half of it was faces sliding, not wrong colors.
- **What the loss cannot see, the regularizer decides.** On the cube, tuning λ only traded wrinkles for rounded
  corners, at the same Chamfer. A loss term that sees the flat faces (shading) cut the Chamfer by more than 5×.

## Not done

- Edge gradients for interior color edges. The hard path antialiases silhouette edges only, so it is used for
  silhouette fitting, not for the shading or albedo fits
- Why the hard path beats the soft path on Spot (the gradient-stability analysis explains the cube, not Spot)
- Remeshing during a stage (continuous remeshing). The mesh is remeshed once between stages; slivers that form
  inside a stage stay
- UV-mapped textures and PBR materials. The texture here is one albedo per face, under Lambert shading
- Keeping faces from sliding tangentially (for example, a term tying each vertex to its own normal direction), which
  is what the per-face albedo error is mostly made of
- Why γ = 1e-3 fits better than 1e-4 with the shading loss. It is measured, but no mechanism has been checked
