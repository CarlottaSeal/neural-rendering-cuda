# neural-rendering-cuda

GPU kernel engineering for neural rendering, done as three projects. See [DEVPLAN.md](DEVPLAN.md) for the schedule.

| 1. 3DGS, optimized rasterizer | 2. Instant-NGP, fused CUDA | 3. Differentiable rasterizer |
|---|---|---|
| <img src="p1-3dgs/images/truck.jpg" height="180"> | <img src="p2-ingp/images/lego.jpg" height="180"> | <img src="p3-diffrast/images/spot_hero.png" height="180"> |
| T&T truck, held-out view, trained 1.60× faster with all 4 optimizations | Lego, held-out view, 35.13 dB after 203 s of training | Sphere → fitted Spot (shape + per-face color) from 24 rendered views; target on the right |

| Project | Directory | Status |
|---|---|---|
| 1. 3D Gaussian Splatting: study and optimize the official CUDA rasterizer | [`p1-3dgs/`](p1-3dgs/README.md) | baseline reproduced; 4 profile-driven optimizations: 1.72× end-to-end training on T&T train with the first 3 (3 seeds), test PSNR within 0.03 dB; heaviest-first tile order adds another 7%; with all 4, truck / playroom / drjohnson train 1.60× / 2.19× / 1.99× faster (1 seed), test PSNR within 0.07 dB |
| 2. Instant-NGP from scratch: hash encoding, fused WMMA MLP, volume rendering | [`p2-ingp/`](p2-ingp/README.md) | done. CUDA hash encoding (v1), ray marching (bitwise equal to the PyTorch reference), fused training MLP and fused volume rendering: Lego 35.13 dB at 30k iterations in 203 s, 21.6× the reference per step; with the fp16 MLP, 35.03 dB in 174 s (25.1×); kernels within 0.6–1.8× of tiny-cuda-nn |
| 3. Differentiable soft rasterizer for mesh fitting | [`p3-diffrast/`](p3-diffrast/README.md) | done. SoftRas-style forward and backward in CUDA, matching an fp64 reference to fp32 rounding; 16×16 tile culling and warp-reduced atomics: 5120 faces × 24 views fwd+bwd in 0.66 ms at 64² (4.1× the first kernel) and 1.13 ms at 128² (6.2×). Noisy sphere recovered from silhouettes + Laplacian: held-out IoU 0.751 → 0.991, Chamfer at 1.09× the sampling floor, 7.2 s; sphere → cube with an added shading loss through the color path: Chamfer 6.2× → 1.1× the floor; per-face albedo fitted jointly with the shape, held-out PSNR 15.5 → 29.3 dB; nvdiffrast-style edge gradients (hard raster + analytic silhouette antialiasing) built and compared: equal on the noisy sphere, 3× worse Chamfer on the cube. Real mesh: the textured Spot cow recovered from a sphere (shape + per-face color), coarse to fine with remeshing to ~21k faces: held-out IoU 0.993, Chamfer 1.04× the floor, PSNR 32.7–33.0 dB |

## Environment

Windows 11, Visual Studio 2022, CUDA 13.2, RTX 5070 Ti (sm_120, 16 GB), Python 3.12 via `uv`.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe ninja plyfile tqdm opencv-python joblib numpy wheel pymeshlab
git submodule update --init          # glm for p1-3dgs/rasterizer
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git third_party/gaussian-splatting
git -C third_party/gaussian-splatting checkout 54c035f
git -C third_party/gaussian-splatting apply ../../patches/gaussian-splatting-train.patch
scripts\build_3dgs_ext.bat
# data: https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip -> data/
# optional, for p3-diffrast --task spot: https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/spot.zip -> data/spot/
# optional, for p2-ingp/tests/bench_tcnn.py:
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git third_party/tiny-cuda-nn
git -C third_party/tiny-cuda-nn checkout 3daa6e5
git -C third_party/tiny-cuda-nn apply ../../patches/tiny-cuda-nn-setup.patch
# then, in a VS x64 prompt with TCNN_CUDA_ARCHITECTURES=120 and CL=/Zc:preprocessor:
uv pip install --python .venv\Scripts\python.exe --no-build-isolation third_party\tiny-cuda-nn\bindings\torch
```

`third_party/`, `data/`, `outputs/` and `.venv/` are not tracked. The one local change to upstream
`train.py` is kept in [`patches/`](patches/): it lets the separate-SH build skip `torch.cat`. The tiny-cuda-nn
patch compiles the torch binding's C++ with C++20 (torch 2.14's headers need it) and `/bigobj`; its `.cu` files
stay on C++17, which they need.
