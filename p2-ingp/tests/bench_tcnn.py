"""GPU kernel time against tiny-cuda-nn on the same configuration: hash grid and the density + color MLPs.

Times are summed CUDA kernel durations from torch.profiler, so the Python/launch overhead of either side is not
counted. tcnn runs in its default precision (fp16 activations, encodings and network weights), so the MLP rows
compare our fp32 SIMT kernels against fp16 tensor cores.

  scripts\\p2_run.bat p2-ingp\\tests\\bench_tcnn.py
"""
import collections
import math
import os
import sys

import tinycudann as tcnn
import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ingp.cuda_ext import FusedMLPFn  # noqa: E402
from ingp.model import NGPField  # noqa: E402
from test_cuda import lego_points  # noqa: E402


def kernel_ms(fn, reps=10, warmup=5, top=0):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    per = collections.Counter()
    for e in p.events():
        if e.device_type.name == "CUDA":
            per[e.name] += e.device_time / reps / 1000
    for name, ms in per.most_common(top):
        print(f"      {ms:7.3f}  {name[:90]}")
    return sum(per.values())


def main():
    aabb = torch.tensor([-1.5] * 3 + [1.5] * 3, device="cuda")
    field = NGPField(aabb).cuda()
    field.encoding.backend = "cuda"
    xl, _ = lego_points()
    xl = xl.contiguous()
    torch.manual_seed(0)
    b = math.exp((math.log(2048) - math.log(16)) / 15)
    t_enc = tcnn.Encoding(3, {"otype": "HashGrid", "n_levels": 16, "n_features_per_level": 2, "log2_hashmap_size": 19,
                              "base_resolution": 16, "per_level_scale": b})
    top = int(os.environ.get("TOP", "0"))

    print("hash grid, kernel ms              ours    tcnn")
    for name, x in [("random 262k", torch.rand(1 << 18, 3, device="cuda")), (f"lego {xl.shape[0] / 1e6:.2f} M", xl)]:
        g = torch.randn(x.shape[0], 32, device="cuda")
        g16 = g.half()
        with torch.no_grad():
            f = [kernel_ms(lambda: field.encoding(x), top=top), kernel_ms(lambda: t_enc(x), top=top)]
        fb = [kernel_ms(lambda: field.encoding(x).backward(g), top=top), kernel_ms(lambda: t_enc(x).backward(g16), top=top)]
        print(f"{name:14s} fwd             {f[0]:7.3f} {f[1]:7.3f}")
        print(f"{name:14s} fwd+bwd         {fb[0]:7.3f} {fb[1]:7.3f}")

    N = 1 << 18
    xs = xl[torch.randperm(xl.shape[0], device="cuda")[:N]].contiguous()
    with torch.no_grad():
        enc = field.encoding(xs).contiguous()
    d = torch.nn.functional.normalize(torch.randn(N, 3, device="cuda"), dim=-1)
    ws = [w.detach().requires_grad_() for w in field.weights()]
    gs, gr = torch.randn(N, device="cuda") * 1e-3, torch.randn(N, 3, device="cuda") * 1e-3

    mlp = lambda n_in, n_out, hidden: tcnn.Network(n_in, n_out, {  # noqa: E731
        "otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None", "n_neurons": 64, "n_hidden_layers": hidden})
    t_dens, t_col = mlp(32, 16, 1), mlp(31, 3, 2)
    e32 = enc.detach().requires_grad_()
    e16 = enc.detach().half().requires_grad_()
    c16 = torch.randn(N, 31, device="cuda", dtype=torch.float16).requires_grad_()  # stands in for [features, SH]
    gd16, gc16 = torch.randn(N, 16, device="cuda").half(), torch.randn(N, 3, device="cuda").half()

    with torch.no_grad():
        f = [kernel_ms(lambda: FusedMLPFn.apply(e32, d, 0, *ws), top=top), kernel_ms(lambda: (t_dens(e16), t_col(c16)), top=top)]
    fb = [kernel_ms(lambda: torch.autograd.backward(FusedMLPFn.apply(e32, d, 0, *ws), [gs, gr]), top=top),
          kernel_ms(lambda: torch.autograd.backward([t_dens(e16), t_col(c16)], [gd16, gc16]), top=top)]
    print(f"density + color MLP, {N} pts      ours    tcnn (the two networks only; ours includes SH, exp, sigmoid)")
    print(f"no-grad fwd                    {f[0]:7.3f} {f[1]:7.3f}")
    print(f"fwd+bwd                        {fb[0]:7.3f} {fb[1]:7.3f}")


if __name__ == "__main__":
    main()
