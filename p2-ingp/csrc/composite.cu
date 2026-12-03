// Packed volume rendering: per-ray sample ranges, transmittance pruning, compositing forward and backward.
// One thread per ray walks that ray's samples in order, which replaces the reference's global fp64 cumsum,
// bincount and index_add chain (about 30 small kernels each way and two host syncs from bincount).
//
// rng [R, 2] int32 holds each ray's [begin, end) into the packed sample arrays; an empty ray has begin == end.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlock = 128;

__global__ void ranges_kernel(const int64_t* __restrict__ ray, int N, int* __restrict__ rng) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const int r = (int)ray[i];
  if (i == 0 || ray[i - 1] != r) rng[2 * r] = i;
  if (i == N - 1 || ray[i + 1] != r) rng[2 * r + 1] = i + 1;
}

// T_i > thresh is a prefix of each ray, since T never grows along it. Optical depth in fp64 like the reference.
__global__ void count_kept_kernel(const float* __restrict__ sigma, const int* __restrict__ rng, int R, double dt,
                                  double max_tau, int* __restrict__ kept) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  const int b = rng[2 * r], e = rng[2 * r + 1];
  double tau = 0.0;
  int i = b;
  for (; i < e && tau < max_tau; ++i) tau += (double)sigma[i] * dt;
  kept[r] = i - b;
}

__global__ void compact_kernel(const int64_t* __restrict__ ray, const float* __restrict__ t, const int* __restrict__ rng,
                               const int* __restrict__ kept, const int* __restrict__ ends, int R,
                               int64_t* __restrict__ out_ray, float* __restrict__ out_t, int* __restrict__ out_rng) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  const int n = kept[r], src = rng[2 * r], dst = ends[r] - n;
  for (int k = 0; k < n; ++k) {
    out_ray[dst + k] = ray[src + k];
    out_t[dst + k] = t[src + k];
  }
  out_rng[2 * r] = dst;
  out_rng[2 * r + 1] = dst + n;
}

__global__ void composite_fwd_kernel(const float* __restrict__ sigma, const float* __restrict__ rgb, const int* __restrict__ rng,
                                     int R, float dt, float* __restrict__ color, float* __restrict__ acc) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  const int b = rng[2 * r], e = rng[2 * r + 1];
  float T = 1.f, cr = 0.f, cg = 0.f, cb = 0.f, a = 0.f;
  for (int i = b; i < e; ++i) {
    const float x = sigma[i] * dt;
    const float w = T * -expm1f(-x);
    cr += w * rgb[3 * i];
    cg += w * rgb[3 * i + 1];
    cb += w * rgb[3 * i + 2];
    a += w;
    T *= expf(-x);
  }
  color[3 * r] = cr;
  color[3 * r + 1] = cg;
  color[3 * r + 2] = cb;
  acc[r] = a;
}

// With w_i = T_i - T_{i+1} and x_i = sigma_i dt:
//   d color / d x_i = T_{i+1} c_i - sum_{k>i} w_k c_k,   d acc / d x_i = T_{i+1} - sum_{k>i} w_k
// The suffix sums come from the forward's totals minus the running prefix.
__global__ void composite_bwd_kernel(const float* __restrict__ g_color, const float* __restrict__ g_acc,
                                     const float* __restrict__ sigma, const float* __restrict__ rgb, const int* __restrict__ rng,
                                     const float* __restrict__ color, const float* __restrict__ acc, int R, float dt,
                                     float* __restrict__ g_sigma, float* __restrict__ g_rgb) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  const int b = rng[2 * r], e = rng[2 * r + 1];
  const float gr = g_color[3 * r], gg = g_color[3 * r + 1], gb = g_color[3 * r + 2], ga = g_acc[r];
  float rr = color[3 * r], rg = color[3 * r + 1], rb = color[3 * r + 2], ra = acc[r];  // what is left after sample i
  float T = 1.f;
  for (int i = b; i < e; ++i) {
    const float x = sigma[i] * dt;
    const float w = T * -expm1f(-x);
    const float c0 = rgb[3 * i], c1 = rgb[3 * i + 1], c2 = rgb[3 * i + 2];
    T *= expf(-x);
    rr -= w * c0;
    rg -= w * c1;
    rb -= w * c2;
    ra -= w;
    g_rgb[3 * i] = gr * w;
    g_rgb[3 * i + 1] = gg * w;
    g_rgb[3 * i + 2] = gb * w;
    g_sigma[i] = dt * (gr * (T * c0 - rr) + gg * (T * c1 - rg) + gb * (T * c2 - rb) + ga * (T - ra));
  }
}

void check(const torch::Tensor& x, torch::ScalarType st, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == st, name, " has the wrong type or layout");
}

int blocks(int n) { return (n + kBlock - 1) / kBlock; }

}  // namespace

torch::Tensor ray_ranges(torch::Tensor ray, int64_t R) {
  check(ray, torch::kInt64, "ray");
  auto rng = torch::zeros({R, 2}, ray.options().dtype(torch::kInt32));
  const int N = ray.numel();
  if (N) {
    ranges_kernel<<<blocks(N), kBlock, 0, c10::cuda::getCurrentCUDAStream()>>>(ray.data_ptr<int64_t>(), N, rng.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return rng;
}

std::vector<torch::Tensor> prune_samples(torch::Tensor sigma, torch::Tensor ray, torch::Tensor t, torch::Tensor rng,
                                         double dt, double thresh) {
  check(sigma, torch::kFloat32, "sigma");
  check(ray, torch::kInt64, "ray");
  check(t, torch::kFloat32, "t");
  check(rng, torch::kInt32, "rng");
  const int R = rng.size(0);
  auto s = c10::cuda::getCurrentCUDAStream();
  auto kept = torch::empty({R}, rng.options());
  count_kept_kernel<<<blocks(R), kBlock, 0, s>>>(sigma.data_ptr<float>(), rng.data_ptr<int>(), R, dt, -std::log(thresh),
                                                 kept.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto ends = torch::cumsum(kept, 0, torch::kInt32);
  const int total = ends[R - 1].item<int>();  // the one host sync: the output size
  auto out_ray = torch::empty({total}, ray.options());
  auto out_t = torch::empty({total}, t.options());
  auto out_rng = torch::empty({R, 2}, rng.options());
  compact_kernel<<<blocks(R), kBlock, 0, s>>>(ray.data_ptr<int64_t>(), t.data_ptr<float>(), rng.data_ptr<int>(),
                                              kept.data_ptr<int>(), ends.data_ptr<int>(), R, out_ray.data_ptr<int64_t>(),
                                              out_t.data_ptr<float>(), out_rng.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_ray, out_t, out_rng};
}

std::vector<torch::Tensor> composite_fwd(torch::Tensor sigma, torch::Tensor rgb, torch::Tensor rng, double dt) {
  check(sigma, torch::kFloat32, "sigma");
  check(rgb, torch::kFloat32, "rgb");
  check(rng, torch::kInt32, "rng");
  const int R = rng.size(0);
  auto color = torch::empty({R, 3}, rgb.options());
  auto acc = torch::empty({R}, rgb.options());
  composite_fwd_kernel<<<blocks(R), kBlock, 0, c10::cuda::getCurrentCUDAStream()>>>(
      sigma.data_ptr<float>(), rgb.data_ptr<float>(), rng.data_ptr<int>(), R, (float)dt, color.data_ptr<float>(), acc.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {color, acc};
}

std::vector<torch::Tensor> composite_bwd(torch::Tensor g_color, torch::Tensor g_acc, torch::Tensor sigma, torch::Tensor rgb,
                                         torch::Tensor rng, torch::Tensor color, torch::Tensor acc, double dt) {
  for (auto* x : {&g_color, &g_acc, &sigma, &rgb, &color, &acc}) check(*x, torch::kFloat32, "composite_bwd input");
  check(rng, torch::kInt32, "rng");
  const int R = rng.size(0);
  auto g_sigma = torch::empty_like(sigma);
  auto g_rgb = torch::empty_like(rgb);
  composite_bwd_kernel<<<blocks(R), kBlock, 0, c10::cuda::getCurrentCUDAStream()>>>(
      g_color.data_ptr<float>(), g_acc.data_ptr<float>(), sigma.data_ptr<float>(), rgb.data_ptr<float>(), rng.data_ptr<int>(),
      color.data_ptr<float>(), acc.data_ptr<float>(), R, (float)dt, g_sigma.data_ptr<float>(), g_rgb.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {g_sigma, g_rgb};
}
