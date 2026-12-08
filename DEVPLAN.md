# Development plan

Neural rendering GPU kernel engineering, three projects over 10–12 weeks.
Stack: C++17, CUDA 13.2, PyTorch 2.14 (cu130), Windows 11 + MSVC 2022, RTX 5070 Ti (sm_120, 16 GB).

> The original plan said CUDA 11.8+. Blackwell (sm_120) needs CUDA ≥ 12.8, and the local nvcc is
> 13.2, so PyTorch here is the cu130 build. That keeps the extension builds on the same major version as torch.

## Project 1 — 3D Gaussian Splatting (weeks 1–4) · `p1-3dgs/`

Pipeline: preprocess (EWA projection to 2D) → tile binning (16×16) → CUB radix sort by (tile, depth)
→ per-tile front-to-back alpha blending (one block per tile) → backward.

| Phase | Work | Status |
|---|---|---|
| 1.1 | Build the official rasterizer on Windows/sm_120 and train a baseline on T&T train/truck and DB playroom/drjohnson | done: train 22.16 dB; truck 25.44, playroom 30.35, drjohnson 29.47 dB (upstream test PSNR) |
| 1.2 | Nsight Compute profile of `preprocessCUDA`, `renderCUDA`, `renderCUDA` backward, `duplicateWithKeys`; annotated source notes | done: nsys per-kernel breakdown (`kernel_breakdown.py`), ncu on `renderCUDA` fwd/bwd, tile-load histogram (`tile_load.py`); findings in the P1 README |
| 1.3 | 2–3 optimizations | done (4): smem feature cache, warp-reduced grad atomics, separate SH dc/rest (no `torch.cat`), heaviest-first tile order. Rejected: FP16 (pipes not saturated). Not done: splitting the heaviest tiles |
| 1.4 | Benchmark: PSNR within 0.1 dB of baseline; report FPS, it/s, peak memory | train scene: all4 fwd 259 FPS, fwd+bwd 1.07× over all3; all3 end-to-end training 1.72× (3 seeds/build), test PSNR −0.03 dB (within noise). all4 vs upstream, 1 seed: truck 1.60×, playroom 2.19×, drjohnson 1.99×, test PSNR within 0.07 dB |

## Project 2 — Instant-NGP from scratch (weeks 5–9) · `p2-ingp/`

- Status: **done**, all three targets met (summary, measurements and lessons in `p2-ingp/README.md`). Lego 35.13 dB
  with 30k iterations in 203 s (fp32 default, 21.6× the reference per step) or 35.03 dB in 174 s with the opt-in fp16
  MLP (25.1×); every kernel within 0.6–1.8× of tiny-cuda-nn by GPU kernel time. Log: PyTorch reference done (Lego 35.04 dB, 6.7 it/s steady state, tests + gradcheck); CUDA hash encoding v0
  and CUDA march v0 (bitwise equal to the reference) done: Lego 35.00 dB, 30k iterations in 596 s (50.4 it/s),
  so the < 20 min target is met. Hash encoding v1 (coalesced, paired loads, vector atomics): 35.06 dB in 440 s
  (68.1 it/s). Fused no-grad density MLP + Adam(fused=True): 35.04 dB in 340 s (88.2 it/s). Fused training
  MLP (fp32 SIMT, fwd/bwd/weight grads): 35.13 dB in 256 s (117.0 it/s). Next: cut the MLP's activation
  traffic, then WMMA and compositing kernels. TF32 WMMA version done: the MLP is 12 % faster (fwd+bwd 2.20 → 1.93 ms) but
  the step is not (bandwidth-bound, and the GeForce TF32 rate is about the fp32 rate), 35.10 dB; fp32 stays the default.
  Fused prune and compositing fwd/bwd (one thread per ray; removed about 1 ms of launch-bound idle GPU time per step):
  35.13 dB in 203 s (147.8 it/s). tiny-cuda-nn comparison (GPU kernel time): hash grid and MLPs within 0.6–1.8× of
  tcnn; the one large gap is the MLP fwd/bwd kernels (1.51 ms vs tcnn's fp16 0.45 ms). fp16 WMMA MLP with per-tile
  power-of-two gradient scaling (`--mlp_version 2`): fwd/bwd 1.51 → 0.72 ms, step 6.90 → 5.92 ms, Lego 35.03 / 35.01 dB
  in 174 / 176 s (seeds 0/1), 0.07–0.10 dB under fp32 on both seeds; fp32 stays the default. Open items: fusing the hash
  forward into the prune pass; finding where fp16 loses its 0.1 dB
- Multi-resolution hash encoding, forward and backward (backward uses atomicAdd)
- Fused MLP with Tensor Core WMMA, 64-wide layers
- Volume rendering, forward and backward
- Validation: compare against PyTorch references (tol ~1e-5) and run `gradcheck`
- Targets: Lego PSNR > 34 dB, 30k iters < 20 min, kernels within 2–3× of tiny-cuda-nn

## Project 3 — Differentiable rasterizer (weeks 10–11) · `p3-diffrast/`

- Status: **done** (details in `p3-diffrast/README.md`). The PyTorch reference passes gradcheck in fp64, and the
  CUDA fwd/bwd match fp64 within fp32 rounding. v1 (16×16 tile culling with ballot compaction, plus warp-reduced
  atomics) does 5120 faces × 24 views fwd+bwd in 0.66 ms at 64² and 1.13 ms at 128² (v0: 2.73 / 6.97 ms). Noisy-sphere
  fit: held-out IoU 0.751 → 0.991, vertex RMSE 0.087 → 0.008, 7.2 s; without the Laplacian the mesh ends worse than it
  started. Sphere → cube: IoU 0.987, but the flat faces stay rippled (silhouettes do not see them). Adding a head-lit
  shading loss through the color path (shade 100, γ 1e-3) brings the cube to IoU 0.996 and Chamfer 1.1× the sampling
  floor (from 6.2×). Per-face albedo fitted jointly with the shape (3D color checker target, from a gray sphere):
  held-out PSNR 15.5 → 29.3 dB, median per-face albedo error 0.014; about half the RMSE tail is faces sliding
  tangentially. Edge gradients (hard raster + analytic silhouette antialiasing with a face walk across sub-pixel
  faces) match an fp64 reference; equivalent to SoftRas on the noisy sphere, about 3× worse Chamfer on the cube.
  Real mesh: Spot (5856-face textured cow) fitted from a sphere with shading + per-face albedo, held-out IoU 0.991,
  Chamfer 1.2× the sampling floor, PSNR 28.6 dB. Coarse to fine (5120 → 20480 faces) + L1 albedo smoothness across
  edges: IoU 0.993, Chamfer 1.06× the floor, PSNR 30.5–30.8 dB, 61 s; fitting 20480 faces directly tangles.
  Diagnosed: the hard path loses on the cube because its gradient direction is unstable under sub-pixel moves
  (σ sweep + perturbation test; it does not explain Spot, where hard wins); the streak on Spot's back is sliver
  faces on the stretched neck; an edge-length penalty does not fix it, isotropic remeshing between the stages does
  (slivers 1014 → 137, PSNR 30.8 → 33.0 dB, Chamfer 1.04× the floor). UV textures and
  PBR were not done
- Soft rasterization (sigmoid coverage + softmax depth weighting), forward and backward in CUDA
- Demo: recover a sphere mesh from noisy vertices using multi-view silhouettes/images plus a Laplacian regularizer
- Optional: nvdiffrast-style edge gradients, texture optimization, PBR

## Week 12 — write-ups

Each project gets a README covering motivation, design, measured benchmarks, and lessons learned.
