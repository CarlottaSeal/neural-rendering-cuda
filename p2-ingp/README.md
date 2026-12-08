# Project 2 — Instant-NGP from scratch

An Instant-NGP NeRF trainer written twice: first in plain PyTorch as the reference, then with every hot path
replaced by a CUDA kernel. The kernels cover the multiresolution hash encoding, ray marching against the
occupancy grid, the fused density + color MLP (fp32 SIMT, TF32 and fp16 tensor cores) and volume rendering.
Each kernel was first checked against the reference (bitwise where the math allows, otherwise against fp64),
and each optimization came from a profile of the training step.

<img src="images/lego.jpg" width="300">

*Lego, test view 0, from the fused CUDA trainer after 30k iterations (203 s; 35.13 dB over the 200 test views).*

## Pipeline (one training step)

```
sample rays                  ~48k rays from random train pixels, random background color
march          (march.cu)    uniform steps of dt inside the AABB, kept if the 128^3 occupancy cell is set
                             one thread per ray: count -> scan -> write packed (ray, t); 1.1 M samples
prune          (composite.cu, mlp.cu, hash_encoding.cu)
                             no-grad sigma on every sample, cut each ray once T < 1e-4; 265k samples left
field          (hash_encoding.cu, mlp_train.cu)
                             16-level hash grid -> density MLP -> sigma + 15 features
                             SH4(dir) + features -> color MLP -> rgb; activations saved for the backward
composite      (composite.cu)  one thread per ray: color = sum T_i alpha_i c_i, acc = sum T_i alpha_i
loss + backward              MSE; composite bwd -> MLP bwd + mlp_wgrad -> hash bwd (atomics into the table)
Adam                         torch fused Adam, 16.8 M parameters
every 16 steps               occupancy grid update: sigma at a jittered point in every cell, running max
```

## Results

Lego (NeRF-synthetic), 30k iterations, seed 0, test PSNR over all 200 test images. The per-step times are
steady-state wall times from `profile_step.py` (48.9k rays, 1.10 M marched, 262k kept samples) on an idle GPU.

| version | test PSNR | train time | it/s | ms/step | × reference |
|---|---|---|---|---|---|
| PyTorch reference | 35.04 dB | 4226 s | 7.1 | 148.5 | 1.0 |
| + CUDA hash encoding v0 + CUDA march | 35.00 dB | 596 s | 50.4 | 20.3 | 7.3 |
| + hash encoding v1 (coalesced writes, paired loads) | 35.06 dB | 440 s | 68.1 | 14.5 | 10.3 |
| + fused no-grad density MLP, fused Adam | 35.04 dB | 340 s | 88.2 | 11.5 | 12.9 |
| + fused training MLP (fp32 SIMT) | 35.13 dB | 256 s | 117.0 | 8.7 | 17.0 |
| + fused prune and compositing | 35.13 dB | 203 s | 147.8 | 6.9 | 21.6 |
| + fp16 tensor-core MLP (opt-in) | 35.03 dB | 174 s | 172.3 | 5.9 | 25.1 |

- Targets from the plan: Lego > 34 dB, 30k iterations in under 20 minutes, kernels within 2–3× of tiny-cuda-nn.
  The final default run takes 3.4 minutes. Every kernel measured against tcnn is within 0.6–1.8× of it.
- The reference run had a game open, so its 4226 s is slow. The ×-column uses the clean 148.5 ms/step.
- One seed per row. The CUDA backward accumulates with float atomics, so no run is bitwise reproducible. The
  fp32 rows sit between 35.00 and 35.13 dB. The fp16 MLP was also run with a second seed, where it was
  0.07 dB under fp32 (0.10 dB for seed 0). So it stays opt-in.
- Peak memory drops from 7786 MiB (reference) to 5494 MiB (fp32 default) and 3545 MiB (fp16 MLP).

Where the time goes now (nsys, fp16 MLP, 5.33 ms of GPU kernels per step): prune-pass hash forward 0.92 ms,
hash backward 0.74, fused Adam 0.61, `mlp_wgrad` 0.50, `mlp_bwd` 0.49, march 0.71 (two passes), `mlp_fwd`
0.23. GPU idle between kernels is about 0.6 ms per step.

## Layout

| Path | Contents |
|---|---|
| `ingp/encoding.py` | hash encoding (PyTorch reference, `backend="cuda"` switches to the kernel), SH degree-4 direction encoding |
| `ingp/model.py` | NGP field: hash grid → 1×64 density MLP → σ (trunc-exp) + 15 features; SH(dir) + features → 2×64 color MLP |
| `ingp/render.py` | 128³ occupancy grid, packed ray marching (dt = √3·3/1024), packed volume rendering with fp64 cumsum |
| `ingp/data.py` | NeRF-synthetic loader; images stay on the GPU as uint8 |
| `csrc/hash_encoding.cu` | CUDA hash encoding. v0: one thread per (point, level), level-major grid, scalar `atomicAdd`. v1 (default): level-fastest threads, paired x-corner loads, vector atomics |
| `csrc/march.cu` | CUDA ray marching v0: one thread per ray, count → scan → write packed samples; same rounding as the reference |
| `csrc/mlp.cu` | fused no-grad density MLP for the prune pass and the occupancy update: sigma only, weights in `__constant__` memory |
| `csrc/mlp_train.cu` | fused training MLP (density + color, fwd/bwd/weight grads): fp32 SIMT (default), TF32 WMMA, fp16 WMMA |
| `tests/test_mlp_train.py` | fused training MLP vs autograd (both against fp64), TF32 and fp16 versions vs fp64 emulations of their rounding, timing |
| `csrc/composite.cu` | per-ray sample ranges, transmittance pruning and compositing fwd/bwd, one thread per ray |
| `tests/test_composite.py` | fused prune vs the reference (same cut on every ray), compositing vs fp64 autograd, timing |
| `tests/bench_tcnn.py` | GPU kernel time against tiny-cuda-nn for the hash grid and the MLPs (torch.profiler sums) |
| `csrc/bindings.cpp` | pybind module for the kernels |
| `tests/test_march.py` | CUDA march vs reference (bitwise), plus timing |
| `tests/test_mlp.py` | fused density MLP vs the density net: sigma error, prune decisions, timing |
| `train_ref.py` | training loop: Adam 1e-2 (eps 1e-15), 100-step warm-up, ×0.33 at 50/75/90 %, about 2^18 samples per step, random background |
| `tests/test_ref.py` | reference vs naive loops + gradcheck |
| `tests/test_cuda.py` | CUDA kernel vs reference, plus timing |
| `profile_step.py` | steady-state step breakdown from a trained checkpoint: plain wall time, synced per-phase wall time, NVTX phases for nsys |

Data: `data/nerf_synthetic/lego` (100 train, 200 test, 800×800).

## Reproduce

```bat
:: correctness and kernel timings
scripts\p2_run.bat p2-ingp\tests\test_ref.py
scripts\p2_run.bat p2-ingp\tests\test_cuda.py
scripts\p2_run.bat p2-ingp\tests\test_march.py
scripts\p2_run.bat p2-ingp\tests\test_mlp.py
scripts\p2_run.bat p2-ingp\tests\test_mlp_train.py
scripts\p2_run.bat p2-ingp\tests\test_composite.py
scripts\p2_run.bat p2-ingp\tests\bench_tcnn.py      :: needs tiny-cuda-nn, see the top-level README

:: reference, then the default CUDA configuration (add --mlp_version 2 for the fp16 MLP)
scripts\p2_run.bat p2-ingp\train_ref.py --out outputs\p2\ref_lego
scripts\p2_run.bat p2-ingp\train_ref.py --out outputs\p2\cuda_lego --encoding cuda --march cuda --fused_mlp --fused_adam --fused_train_mlp --fused_composite

:: step breakdown from a checkpoint: wall time, then GPU time per phase
scripts\p2_run.bat p2-ingp\profile_step.py --ckpt outputs\p2\cuda_lego\field.pt --backend cuda --march cuda --fused_mlp --fused_adam --fused_train_mlp --fused_composite
scripts\p2_nsys.bat outputs\prof\p2 p2-ingp\profile_step.py --nvtx_only --ckpt outputs\p2\cuda_lego\field.pt --backend cuda --march cuda --fused_mlp --fused_adam --fused_train_mlp --fused_composite
.venv\Scripts\python.exe p1-3dgs\kernel_breakdown.py outputs\prof\p2.nsys-rep
```

## Development log

In the order the work was done. Each entry starts from the profile that motivated it.

**Reference correctness** (`tests/test_ref.py`):

- The hash encoding matches a per-point, per-corner naive loop to within 3.3e-16 (fp64; the run covers both dense and hashed levels).
- Packed compositing matches a per-ray `cumprod` loop to within 2.4e-7, including a ray with no samples.
- gradcheck passes for both.

**PyTorch reference on Lego**, 30k iterations, seed 0:

| test PSNR (200 images) | train time | it/s | peak memory |
|---|---|---|---|
| 35.04 dB | 4226 s | 7.1 | 7786 MiB |

The timing is not clean. A game (Wingspan) was open during the run; its GPU use was about 2 % at idle.
The ray batch grows to about 47k rays per step once the occupancy grid is about 3.6 % full. The dense
march cost grows with it: iterations 500–1000 took 56 s, while later 5k-iteration blocks took 630–720 s.

**CUDA hash encoding v0 vs reference**: 2^18 points, 16 levels, F = 2, T = 2^19, median of 20 runs.

| implementation | fwd | fwd+bwd |
|---|---|---|
| PyTorch reference | 11.996 ms | 34.876 ms |
| CUDA v0 | 0.546 ms | 2.768 ms |

The forward pass agrees to 3.0e-7 (absolute). The backward pass agrees to 5.1e-7 (relative to max |grad|).

**Step breakdown** (`profile_step.py`, Lego checkpoint, idle GPU, 48 steps). The step runs in steady state: 48.9k rays,
1.10 M marched candidates and 262k samples after the transmittance cut, which matches the end of training. GPU time per
phase comes from nsys (`scripts\p2_nsys.bat`, then `p1-3dgs\kernel_breakdown.py`).

| encoding | wall ms/step | it/s | GPU kernel ms/step |
|---|---|---|---|
| PyTorch reference | 148.5 | 6.7 | 131.9 |
| CUDA v0 | 43.6 | 22.9 | 36.0 |

The clean reference rate is 6.7 it/s at steady state. The 7.1 it/s from training is a whole-run average, and it
includes the early steps, which use fewer rays.

| phase (GPU ms/step) | PyTorch encoding | CUDA encoding |
|---|---|---|
| march | 18.8 | 18.7 |
| prune (no-grad density on all marched candidates) | 67.0 | 7.3 |
| backward | 26.2 | 5.3 |
| optimizer | 1.6 | 1.6 |
| density + color MLP | 1.5 | 1.5 |
| occupancy grid update (amortized, every 16 steps) | 7.0 | 0.8 |
| compositing + loss | 0.1 | 0.1 |

With the CUDA encoding, the march is 52 % of GPU time (226 launches per step). It lays out every step across the
AABB, which is 27.5 M candidates per step (562 per ray on average), and keeps the 3.5 % that land in occupied cells.
It also runs in 4 chunks of 2^23, each with `.item()` syncs. The two MLPs take 1.5 ms together, so a fused MLP can
save at most that much. In the prune phase, 5.0 ms of the 7.3 ms is the hash forward on 1.1 M points.

**CUDA ray marching v0** (`tests/test_march.py`). Pass 1 counts the samples that land in occupied cells for each
ray. A cumsum gives the offsets, and its last element is the only host sync. Pass 2 repeats the steps and writes
packed (ray, t). Each float op uses an explicit rounding intrinsic (`__fmul_rn`, `__fadd_rn`, …) in the
reference's order, and the scalar division by dt is a multiply by the reciprocal, as torch does it. The jitter
comes from the same RNG call. So the output is compared with `torch.equal`, not a tolerance:

- random 30 % occupancy, 4096 rays (axis-parallel, starting inside the box, missing it), with and without jitter: equal
- Lego rays (48,872) against the trained grid (3.5 % occupied), 1.12 M samples: equal

| march, 48,872 rays | ms |
|---|---|
| PyTorch reference | 21.937 |
| CUDA v0 | 0.837 (26.2×) |

The full step with CUDA encoding and CUDA march takes 20.3 ms (49.2 it/s). The march phase is now 0.9 ms, and
the largest phases are prune (7.8 ms) and backward (6.1 ms).

**Lego, 30k iterations, seed 0, CUDA encoding + CUDA march** (same settings as the reference run):

| run | test PSNR (200 images) | train time | it/s | peak memory |
|---|---|---|---|---|
| PyTorch reference | 35.04 dB | 4226 s | 7.1 | 7786 MiB |
| CUDA encoding + march | 35.00 dB | 596 s | 50.4 | 4449 MiB |

This is one seed per run. The CUDA backward accumulates with float atomics, so runs are not bitwise
reproducible; the 0.04 dB gap is within the seed-to-seed spread seen in P1. The quick test PSNR (every 20th
image) at 5k / 10k / 20k / 30k is 34.05 / 34.57 / 35.40 / 35.50 dB, against 34.24 / 34.65 / 35.44 / 35.54 for
the reference. The train time ratio (7.1×) compares against the reference run, which had a game open. The
clean steady-state ratio is 148.5 / 20.3 = 7.3× per step. The 30k-in-under-20-minutes target is met (9.9 min).
The memory peak drops because the march no longer materialises every candidate.

**CUDA hash encoding v1** (`tests/test_cuda.py`). With the CUDA march in place, nsys put the encoding at about
8 of the step's 17.8 GPU ms. Most of it, 4.9 ms, was the prune-pass forward on 1.1 M points. v0 maps
`blockIdx.y` to the level. So a warp holds 32 points of one level, and each thread writes its 8 output bytes
128 bytes away from its neighbour's. v1 makes the level the fastest index: a warp is 2 points × 16 levels,
reads each point's x as a broadcast, and writes 256 contiguous bytes. The two corners that differ only in x
are loaded as one `float4` when their indices are an aligned pair. That holds for dense levels with an even
index and for hashed levels with even cx, because the x prime is 1. The backward uses `float4`/`float2`
`atomicAdd` (sm_90+) for those pairs. The corners are accumulated in v0's order. Forward error against the
reference is 3.0e-7 for both versions, and backward error is 3.9e-7 for v1 (5.6e-7 for v0).

| hash encoding | random 262k, fwd | random 262k, fwd+bwd | Lego marched 1.12 M, fwd | Lego marched 1.12 M, fwd+bwd |
|---|---|---|---|---|
| v0 | 0.561 ms | 2.744 ms | 5.039 ms | 13.749 ms |
| v1 | 0.449 ms | 2.444 ms | 0.901 ms | 4.536 ms |

The gain is small on random points, which are bound by the scattered table gathers. It is 5.6× on the real
prune input. Those points are coherent along rays, and the uncoalesced output writes were what limited v0
there. With v1, the full step takes 14.5 ms (68.8 it/s): prune drops from 7.8 to 3.7 ms and backward from
6.1 to 5.0 ms.

**Lego, 30k iterations, seed 0** (all runs with the same settings):

| run | test PSNR (200 images) | train time | it/s | peak memory |
|---|---|---|---|---|
| PyTorch reference | 35.04 dB | 4226 s | 7.1 | 7786 MiB |
| CUDA encoding v0 + march | 35.00 dB | 596 s | 50.4 | 4449 MiB |
| CUDA encoding v1 + march | 35.06 dB | 440 s | 68.1 | 4449 MiB |

The quick test PSNR for v1 at 5k / 10k / 20k / 30k is 34.21 / 34.69 / 35.38 / 35.48 dB.

**Fused no-grad density MLP and fused Adam.** With hash v1 the GPU time is 12.0 ms per step, and nsys
attributes about 6.3 ms of it to the two MLPs: the GEMMs, the ReLU write-backs (`clamp`/`threshold`) and
cuBLAS's `Kernel2`. The prune pass and the occupancy update need only sigma and no gradient, but the
reference runs the whole 32→64→16 net and writes a [1.1 M, 64] hidden tensor. `csrc/mlp.cu` computes
sigma = exp(relu(enc·W1ᵀ)·W2[0]) with one thread per point. The weights sit in `__constant__` memory, copied
device to device on the compute stream before each launch. All threads read the same weight, so the constant
cache broadcasts it, and the unrolled FFMAs take it as an operand. On the 1.12 M Lego prune points the max
relative sigma error is 9.1e-7. One of the 1.12 M keep/drop decisions differs (265,164 kept against
265,163). The density MLP goes from 1.828 ms to 0.218 ms.

The optimizer is the other large item: 1.9 ms for 16.8 M parameters with the default foreach Adam.
`torch.optim.Adam(fused=True)` is PyTorch's own fused kernel, not one written here.

| step (CUDA march + hash v1) | wall ms/step | it/s | prune | optimizer |
|---|---|---|---|---|
| baseline | 14.48 | 69.1 | 3.72 | 1.88 |
| + fused density MLP (`--fused_mlp`) | 12.57 | 79.6 | 2.06 | 1.86 |
| + `Adam(fused=True)` (`--fused_adam`) | 11.47 | 87.1 | 2.01 | 0.75 |

Lego 30k with both: 35.04 dB in 340 s (88.2 it/s). The quick test PSNR at 5k / 10k / 20k / 30k is 34.24 /
34.74 / 35.39 / 35.53 dB.

**Fused training MLP** (`csrc/mlp_train.cu`, `--fused_train_mlp`). It replaces the density net, the
feature/SH concat, the color net and the sigmoid, forward and backward, with three fp32 SIMT kernels.

- `mlp_fwd` runs one thread per point. All five weight matrices (37.9 KB) sit in shared memory, and every
  thread reads the same weight at the same time, so each read is a broadcast. SH is computed in the kernel.
  For the backward, it saves each layer's input (240 floats per point).
- `mlp_bwd` also runs one thread per point. It goes back through the layers with the ReLU masks, writes
  d(enc), and writes each layer's output gradient (212 floats per point).
- `mlp_wgrad` computes dW = Σ Gᵀ X for all five layers in one launch (`blockIdx.y` = layer). Each block
  takes 2048 points, stages 32-point tiles in shared memory, accumulates a 4×4 register tile per thread,
  and adds it to dW with one atomic per element per block.

`tests/test_mlp_train.py` runs 262k Lego points from the trained field with random directions and upstream
gradients. It compares both the fp32 autograd path and the fused kernels against fp64. The error is the max
error over the max |fp64 value|:

| | sigma | rgb | d enc | dWd1 | dWd2 | dWc1 | dWc2 | dWc3 |
|---|---|---|---|---|---|---|---|---|
| torch fp32 | 4.5e-7 | 8.4e-7 | 8.0e-7 | 5.9e-7 | 3.2e-7 | 6.4e-4 | 1.9e-3 | 8.1e-7 |
| fused | 6.3e-7 | 8.4e-7 | 1.2e-6 | 1.7e-6 | 6.4e-7 | 6.4e-4 | 1.9e-3 | 1.2e-6 |

The dWc1 and dWc2 errors are the same for both paths. They come from hidden units whose pre-activation is
so close to 0 that fp32 and fp64 put it on different sides of the ReLU. On those 262k points, fwd+bwd goes
from 4.94 ms to 2.19 ms (2.3×), and the no-grad forward from 1.71 to 0.45 ms. The three kernels take 0.57
(fwd), 0.96 (bwd) and 0.67 ms (wgrad). Each of them moves about 250–500 MB of saved activations and
gradients, so they are bound by memory bandwidth, not by math.

| step (CUDA march + hash v1, fused density, fused Adam) | wall ms/step | it/s | field fwd | backward |
|---|---|---|---|---|
| torch MLPs | 11.52 | 86.8 | 2.04 | 4.96 |
| fused training MLP | 8.71 | 114.8 | 0.71 | 3.38 |

Lego 30k: 35.13 dB in 256 s (117.0 it/s). The peak memory goes from 4449 to 5494 MiB. That is the saved
[N, 240] activations plus the [N, 212] gradient buffer, along with what the early large-batch steps keep alive.

**TF32 tensor cores (`--mlp_version 1`, measured, not the default).** nsys put the three MLP kernels at 2.18 ms
of the step's 6.93 GPU ms, so `mlp_train.cu` got a WMMA version of the forward and the backward
(`tc::mlp_fwd` / `tc::mlp_bwd`; `mlp_wgrad` is shared).

- Each warp takes a 16-point tile and computes every layer in place in its own 16×68 shared-memory buffer.
  The weights sit in shared memory as row-major [out][in + 4]. The forward reads them as col-major B, for
  X·Wᵀ; the backward reads the same arrays as row-major B, for G·W.
- The blocks are persistent (8 warps each), so each block loads the weights once.
- The ReLU masks come from the saved activations, loaded as accumulator fragments, so their element layout
  matches the gradient fragments.
- MMA operands are rounded to TF32, and every sum is fp32.

Checking it against fp64 is not enough, because TF32 keeps only 10 mantissa bits. The color net's inputs include
density features of magnitude up to ~10³, and its pre-activations cancel, so ReLU decisions flip. The relative
L2 error against fp64 is 2.5e-4 for rgb, about 2e-3 for d(enc) and dWd1, and 1–2e-2 for dWc1 and dWc2. The test
therefore also runs an fp64 emulation that rounds to TF32 at the same points as the kernels. The kernels match
it to 1e-5–1e-4 (6e-4 for dWc1), which is 20–300× closer than to plain fp64. On 16,005 points (a partial last
tile) they match to about 2e-5.

| 262k points | torch | fp32 SIMT | TF32 WMMA |
|---|---|---|---|
| no-grad forward | 1.76 ms | 0.46 ms | 0.32 ms |
| fwd + bwd | 5.19 ms | 2.20 ms | 1.93 ms |

The whole step does not get faster: 8.95 ms with SIMT against 8.90 ms with WMMA, which is within run-to-run
noise. Two limits explain why:

- The no-grad forward does 80 16×16×8 MMAs per 16 points, 10.7 GFLOP for 262k points, in 0.32 ms. That is
  33 TFLOPS. On GeForce parts the TF32 tensor rate is about the fp32 SIMT rate, so this is not much
  headroom over SIMT.
- With activations saved, the forward, the backward and `mlp_wgrad` each move 250–500 MB at 620–670 GB/s,
  about 70 % of the 896 GB/s peak. Faster math does not shorten them.

A variant that reads the weights from a padded global copy instead of shared memory (more blocks per SM) was
no faster, so it was dropped. Lego 30k with TF32 trains normally: 35.10 dB in 270 s (111.2 it/s), against 35.13 dB
in 256 s for fp32 SIMT (one seed each).

**Fused prune and compositing** (`csrc/composite.cu`, `--fused_composite`). With the fused MLP, the step is
8.42 ms of wall time but only 6.75 ms of GPU kernels. Laying the nsys kernels out on the timeline put most of
the idle GPU time inside two phases: 0.73 ms in the backward (49 launches per step) and 0.57 ms in compositing
(32 launches). `transmittance` and `composite` are chains of small torch ops (fp64 cumsum, `bincount`, `exp`,
`index_add`), and their autograd backward is another chain. Each kernel runs for a few µs, so the GPU waits on
the CPU to launch the next one. The prune pass calls `transmittance` too, and `bincount` and the boolean
indexing behind it cost host syncs.

The samples are packed by ray, so one thread per ray can walk its own samples in order:

- `ray_ranges` turns the sorted `ray_idx` into each ray's [begin, end), one thread per sample at the boundaries.
- Prune. T never grows along a ray, so the samples with T > 10⁻⁴ are a prefix of each ray. One kernel counts
  that prefix (optical depth in fp64, as the reference does, stopping at the cut), a cumsum gives the new
  offsets, and a second kernel copies the prefixes and writes the new ranges. The output size is the one host sync.
- Compositing forward: w = T·(1 − e^(−σΔt)), accumulated into color and acc.
- Compositing backward, from the forward's totals with a running prefix:
  ∂color/∂x_i = T_{i+1}·c_i − Σ_{k>i} w_k c_k and ∂acc/∂x_i = T_{i+1} − Σ_{k>i} w_k, with x_i = σ_i Δt.

`tests/test_composite.py`: on 48,872 Lego rays (1.12 M marched samples, 264,638 kept) and on a synthetic batch
with empty rays, the fused prune makes the same cut as the reference on every ray, so the outputs are
`torch.equal`. Compositing against fp64 autograd (max error over max |fp64 value|):

| | color | acc | d sigma | d rgb |
|---|---|---|---|---|
| torch fp32 | 4.0e-7 | 5.4e-7 | 1.5e-7 | 7.9e-8 |
| fused | 7.5e-7 | 1.5e-6 | 6.1e-7 | 3.4e-7 |

| Lego batch | torch | fused |
|---|---|---|
| prune, after the density query | 0.627 ms | 0.127 ms |
| composite fwd + bwd | 1.073 ms | 0.125 ms |

| step (CUDA march + hash v1, fused MLPs, fused Adam) | wall ms/step | it/s | GPU kernel ms/step | launches: prune / composite / backward |
|---|---|---|---|---|
| torch prune + composite | 8.42 | 118.7 | 6.75 | 45 / 32 / 49 |
| fused prune + composite | 6.87 | 145.5 | 6.27 | 19 / 6 / 12 |

The GPU kernel time drops by 0.48 ms and the idle time by about 1 ms, from 1.67 to 0.60 ms per step.
Lego 30k: 35.13 dB in 203 s (147.8 it/s), against 35.13 dB in 256 s without it (one seed each). The
largest kernels are now `mlp_bwd` (0.95 ms), the prune-pass hash forward (0.93 ms), `hash_bwd` (0.75 ms),
`mlp_wgrad` (0.64 ms), fused Adam (0.61 ms) and `mlp_fwd` (0.56 ms).

**Comparison with tiny-cuda-nn** (`tests/bench_tcnn.py`, tcnn 2.0 at 3daa6e5 through its torch binding). Same
configuration: hash grid with 16 levels, F = 2, T = 2^19, base resolution 16, finest 2048; FullyFusedMLP with
64 neurons for the density net (32 → 64 → 16) and the color net (31 → 64 → 64 → 3). tcnn runs in its default
precision: fp16 activations, encoding output and network weights. The times are summed GPU kernel durations from
torch.profiler, so neither side's launch overhead counts.

| kernel ms | ours | tcnn |
|---|---|---|
| hash fwd, random 262k | 0.427 | 0.530 |
| hash fwd+bwd, random 262k | 2.424 | 2.031 |
| hash fwd, Lego 1.12 M | 0.885 | 1.185 |
| hash fwd+bwd, Lego 1.12 M | 4.609 | 7.731 |
| MLPs no-grad fwd, 262k | 0.523 | 0.289 |
| MLPs fwd+bwd, 262k | 2.243 | 1.821 |

- Every row is within 0.6–1.8× of tcnn, inside the 2–3× target. Where ours is faster, part of the gap is the
  binding, not tcnn's kernels. tcnn computes in its own layout, and to hand torch a row-major [N, 32] tensor it runs
  `transpose_encoded_position` (0.34 ms on Lego) after the forward and `transpose_gradients` (1.45 ms) before
  the backward.
- Kernel against kernel, on the Lego points: tcnn's `kernel_grid` forward takes 0.80 ms against 0.94 ms for
  hash v1. Its `kernel_grid_backward` takes 4.25 ms against 3.38 ms for v1.
- The MLP's tcnn ops cover the two networks only. Ours also include SH, exp and sigmoid. tcnn's fused forward and
  backward kernels take 0.45 ms (0.17 + 0.28), against 1.51 ms for `mlp_fwd` + `mlp_bwd`. Its weight gradients
  are cutlass GEMMs at 0.77 ms, against 0.64 ms for `mlp_wgrad`. The fwd/bwd pair is the one large gap. tcnn
  keeps the activations in fp16 and does the math on fp16 tensor cores, which is what the fp16 version below adds.

**fp16 tensor cores (`--mlp_version 2`).** The tiling is the TF32 version's: one warp per 16-point tile, persistent
blocks, weights in shared memory. What changes:

- The MMAs are m16n16k16 with fp16 operands and fp32 accumulation. The weights sit in shared memory as fp16.
- Each layer's fp32 result goes to a per-warp fp32 tile. The lanes apply ReLU and round it to fp16 once, writing both
  the next layer's operand tile and the saved copy. So the saved activations are exactly the values the next MMA
  used, and the act tensor is fp16: 448 instead of 960 bytes per point.
- `hd` is no longer saved. The backward needs it only for TruncExp, and exp(min(hd0, 15)) = min(sigma, e^15), so
  it reads `sigma` instead.
- The gradients are below fp16's range: d rgb is about 1e-7 to 1e-9 after the mean over the batch and the
  compositing weights. A global loss scale has to be chosen ahead of time and needs an overflow check. Here,
  every gradient tile (16 points × one layer) is scaled by its own power of two, which puts the tile's max in
  [2^11, 2^12) before rounding. A warp max-reduction finds the max, so there is no host sync and no retry. The
  exponent per tile and layer is saved (5 ints per 16 points). `mlp_wgrad` reads the fp16 G and X and undoes the
  scale while it stages them, and d(enc) is unscaled before it is written in fp32. Scaling by a power of two is
  exact, so the only error is the 11-bit rounding.

`tests/test_mlp_train.py` checks it the same way as the TF32 version. An fp64 emulation rounds to fp16 where the
kernels do, and keeps 11 significant bits for the gradients. On 262k Lego points the kernels match the emulation
to 9e-6–4e-5 (3.7e-4 for dWc1, the ReLU-flip case). Against plain fp64 the error is the same as TF32's,
2.5e-4 for rgb to 2e-2 for dWc1, since both keep 10 mantissa bits. On 16,005 points (a partial last tile) they
match the emulation to 5e-6–2.4e-4.

The old test drew different Lego points on every run: `lego_points` jitters the occupancy grid before it seeds
the RNG. dWc1 hangs on ReLU decisions near 0 and dWd2 on exp(hd0) of the densest points, so their emulation
errors moved between runs. TF32 dWc1 was seen anywhere from 6e-4 to 1.6e-3, which sometimes broke the 1e-3
bound. The test now seeds first. It requires each version to sit at least 5× closer to its emulation than to
fp64; the worst case is 8× (TF32 dWc3).

| 262k points | torch | fp32 SIMT | TF32 WMMA | fp16 WMMA |
|---|---|---|---|---|
| no-grad forward | 1.76 ms | 0.45 ms | 0.32 ms | 0.11 ms |
| fwd + bwd (incl. `mlp_wgrad`) | 4.89 ms | 2.19 ms | 1.94 ms | 1.28 ms |

In the training step (nsys), `mlp_fwd` goes from 0.56 to 0.23 ms, `mlp_bwd` from 0.95 to 0.49 ms and `mlp_wgrad`
from 0.64 to 0.50 ms. The fwd/bwd pair is now 0.72 ms, against tcnn's 0.45 ms. GPU kernel time per step drops
from 6.27 to 5.33 ms.

| step (all fused kernels, fused Adam) | wall ms/step | it/s | peak memory (profile) |
|---|---|---|---|
| fp32 SIMT MLP | 6.90 | 144.9 | 1088 MiB |
| fp16 WMMA MLP | 5.92 | 168.8 | 856 MiB |

| Lego 30k | seed 0 | seed 1 |
|---|---|---|
| fp32 SIMT | 35.13 dB, 203 s | 35.08 dB, 206 s |
| fp16 WMMA | 35.03 dB, 174 s | 35.01 dB, 176 s |

fp16 costs 0.07–0.10 dB on both seeds, so the drop is real, not seed noise. It is inside the 0.1 dB budget used
for P1, and fp32 stays the default. Candidates for where the bits go: the encoding is rounded to fp16 as the
MLP input (the hash table starts at ±1e-4, near fp16's smallest normal), and the 15 density features are rounded
on their way into the color net. Neither was isolated.

## History

- The first 30k run ran out of memory at iteration ~2500. `march` materialised [rays × 1024] candidates,
  and the batch had grown to 41k rays. Candidates are now generated packed (only inside each ray's AABB
  interval) and in chunks of at most 2^23.

## Notes / lessons

- Benchmark on the real input distribution. Hash encoding v1 is 1.2× faster than v0 on random points and 5.6× on
  the marched Lego points. The coherent points made v0's scattered output writes the bottleneck, and random
  points hide that.
- Faster math does not help a memory-bound kernel. TF32 WMMA made the MLP kernels 12 % faster and the step not at
  all. The kernels were moving saved activations at 70 % of peak bandwidth, and on GeForce parts the TF32 rate is
  about the fp32 rate. Halving the bytes (fp16 storage) was what helped.
- Summing kernel times misses idle GPU time. After the fused MLP, the step was 8.4 ms of wall time and 6.75 ms of
  kernels. The difference was launch-bound gaps between dozens of tiny torch ops in compositing and its
  autograd backward. Only the timeline shows that, so compare wall time against the kernel sum first.
- Exact parity is possible when the reference's float order is copied. The CUDA march writes every op with an
  explicit rounding intrinsic in the reference's order, so its output is `torch.equal` to the PyTorch march. The
  fused prune makes the same cut as the reference on every ray.
- A reduced-precision kernel should be compared against an fp64 emulation of its own rounding, not only against
  fp64. TF32 and fp16 are about 1e-2 from fp64 on the sensitive gradients, but within 1e-5–4e-4 of their
  emulations, and that is what shows the kernel is right.
- Seed the test inputs. `lego_points` drew different points on every run, so a precision test that depends on a
  few ReLU decisions near 0 passed or failed by chance.
- Check precision changes on more than one seed. The fp16 MLP's 0.1 dB drop looked like seed noise on one run.
  A second seed showed it again.
- Comparing against a library through its Python binding measures the binding too. tcnn's torch binding
  transposes its encoding in and out of its own layout, which cost 1.8 ms of the 7.7 ms hash fwd+bwd. The fair
  comparison is kernel to kernel.
- Building tiny-cuda-nn against torch 2.14 needs C++20 for the binding's host code and C++17 for tcnn's `.cu`
  files, plus `/bigobj`.

## Open items

1. Fuse the hash forward into the prune pass so the [1.1 M, 32] encoding is never written (0.92 ms per step now).
2. Find where the fp16 MLP loses its 0.1 dB: keep the encoding input or the density features in fp32 and retrain.
