// Hard rasterizer + analytic antialiasing with edge gradients (the nvdiffrast approach).
//   raster: per pixel, the nearest face whose triangle contains the pixel center (id, view depth). No gradients.
//   antialias: for each horizontal and vertical pair of neighboring pixels with different ids, find the silhouette
//     edge of the nearer face that crosses the segment between the two centers, at parameter t from the nearer
//     pixel. The face covers t of the segment where a hard image assumes 1/2, so the pixel on the wrong side takes
//     |t - 1/2| of the other pixel's color. t depends on the edge's two endpoints, which is where the vertex
//     gradient comes from.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

namespace {

constexpr int kBlock = 256, kTile = 16;

struct Tri {
  float ax, ay, bx, by, cx, cy, inv_area, iz[3];
  int fi;
};

__device__ __forceinline__ float cross(float ax, float ay, float bx, float by) { return ax * by - ay * bx; }

__global__ void __launch_bounds__(kBlock) raster_kernel(const float* __restrict__ fv, int F, int H, int W,
                                                        int* __restrict__ id, float* __restrict__ depth) {
  __shared__ Tri st[kBlock];
  __shared__ int warp_n[kBlock / 32];
  const int b = blockIdx.y, tiles_x = (W + kTile - 1) / kTile;
  const int tx = blockIdx.x % tiles_x, ty = blockIdx.x / tiles_x;
  const int x = tx * kTile + threadIdx.x % kTile, y = ty * kTile + threadIdx.x / kTile;
  const float px = 2.f * (x + 0.5f) / W - 1.f, py = 1.f - 2.f * (y + 0.5f) / H;
  const float rx0 = 2.f * (tx * kTile + 0.5f) / W - 1.f, rx1 = 2.f * (min(W, (tx + 1) * kTile) - 0.5f) / W - 1.f;
  const float ry1 = 1.f - 2.f * (ty * kTile + 0.5f) / H, ry0 = 1.f - 2.f * (min(H, (ty + 1) * kTile) - 0.5f) / H;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  float best = INFINITY;
  int bi = -1;
  for (int f0 = 0; f0 < F; f0 += kBlock) {
    __syncthreads();
    const int f = f0 + threadIdx.x;
    Tri t;
    bool keep = false;
    if (f < F) {
      const float* v = fv + ((size_t)b * F + f) * 9;
      t.ax = v[0]; t.ay = v[1]; t.bx = v[3]; t.by = v[4]; t.cx = v[6]; t.cy = v[7];
      const float area = cross(t.bx - t.ax, t.by - t.ay, t.cx - t.ax, t.cy - t.ay);
      if (fabsf(area) > 1e-10f && v[2] > 0.f && v[5] > 0.f && v[8] > 0.f) {
        t.inv_area = 1.f / area;
        t.iz[0] = 1.f / v[2]; t.iz[1] = 1.f / v[5]; t.iz[2] = 1.f / v[8];
        t.fi = f;
        keep = !(fmaxf(t.ax, fmaxf(t.bx, t.cx)) < rx0 || fminf(t.ax, fminf(t.bx, t.cx)) > rx1 ||
                 fmaxf(t.ay, fmaxf(t.by, t.cy)) < ry0 || fminf(t.ay, fminf(t.by, t.cy)) > ry1);
      }
    }
    const unsigned bal = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) warp_n[warp] = __popc(bal);
    __syncthreads();
    int base = 0, n = 0;
#pragma unroll
    for (int w = 0; w < kBlock / 32; ++w) {
      base += w < warp ? warp_n[w] : 0;
      n += warp_n[w];
    }
    if (keep) st[base + __popc(bal & ((1u << lane) - 1))] = t;
    __syncthreads();
    if (x >= W || y >= H) continue;
    for (int k = 0; k < n; ++k) {
      const Tri& r = st[k];
      const float w0 = cross(r.bx - px, r.by - py, r.cx - px, r.cy - py) * r.inv_area;
      const float w1 = cross(r.cx - px, r.cy - py, r.ax - px, r.ay - py) * r.inv_area;
      const float w2 = cross(r.ax - px, r.ay - py, r.bx - px, r.by - py) * r.inv_area;
      if (w0 < 0.f || w1 < 0.f || w2 < 0.f) continue;
      const float d = 1.f / (w0 * r.iz[0] + w1 * r.iz[1] + w2 * r.iz[2]);
      if (d < best) {
        best = d;
        bi = r.fi;
      }
    }
  }
  if (x >= W || y >= H) return;
  const size_t o = ((size_t)b * H + y) * W + x;
  id[o] = bi;
  depth[o] = best;
}

// One crossing found for a pixel pair.
struct Cross {
  int face, e0, e1;  // nearer face and the edge's vertex indices
  float t, s;        // t along the pixel segment from the nearer pixel, s along the edge from e0
  float du;          // segment length along u (uo - uf), signed
  float lv;          // the segment's fixed coordinate (y for a horizontal pair, x for a vertical one)
  bool horiz;
  size_t tgt, src;   // pixel that is blended, and the pixel whose color it takes
  float delta;       // blend weight
  float sign;        // d delta / d t
};

constexpr int kMaxWalk = 16;

// Pixel pair (p, q), q to the right of or below p. Returns false if nothing is blended.
// Faces near the silhouette are often smaller than a pixel, so the segment from the nearer pixel can leave its face
// through an interior edge. Then it walks into the face across that edge and continues, until it leaves through a
// silhouette edge (found), reaches the far pixel inside a face, or takes kMaxWalk steps.
__device__ bool find_cross(const float* fv, const uint8_t* sil, const int* nbr, const int* id, const float* depth,
                           int b, int F, int H, int W, int x, int y, bool horiz, Cross& c) {
  const int qx = horiz ? x + 1 : x, qy = horiz ? y : y + 1;
  const size_t p = ((size_t)b * H + y) * W + x, q = ((size_t)b * H + qy) * W + qx;
  const int ip = id[p], iq = id[q];
  if (ip == iq) return false;
  const bool p_front = iq < 0 || (ip >= 0 && depth[p] < depth[q]);
  const size_t f = p_front ? p : q, o = p_front ? q : p;
  int T = p_front ? ip : iq;
  // u runs along the pair, v is fixed
  const float uf = horiz ? 2.f * ((p_front ? x : qx) + 0.5f) / W - 1.f : 1.f - 2.f * ((p_front ? y : qy) + 0.5f) / H;
  const float uo = horiz ? 2.f * ((p_front ? qx : x) + 0.5f) / W - 1.f : 1.f - 2.f * ((p_front ? qy : y) + 0.5f) / H;
  const float lv = horiz ? 1.f - 2.f * (y + 0.5f) / H : 2.f * (x + 0.5f) / W - 1.f;
  int entry = -1;
  float t_prev = 0.f;
  for (int step = 0; step < kMaxWalk; ++step) {
    const float* v = fv + ((size_t)b * F + T) * 9;
    float best = 2.f, bs = 0.f;
    int be = -1;
#pragma unroll
    for (int e = 0; e < 3; ++e) {  // the exit edge: the nearest crossing past where the segment entered
      if (e == entry) continue;
      const int a = e, bb = (e + 1) % 3;
      const float au = horiz ? v[a * 3] : v[a * 3 + 1], av = horiz ? v[a * 3 + 1] : v[a * 3];
      const float bu = horiz ? v[bb * 3] : v[bb * 3 + 1], bv = horiz ? v[bb * 3 + 1] : v[bb * 3];
      const float da = av - lv, db = bv - lv;
      if (!(da * db < 0.f)) continue;
      const float s = da / (da - db);
      const float t = (au + s * (bu - au) - uf) / (uo - uf);
      if (t < t_prev || t > 1.f || t >= best) continue;
      best = t; bs = s; be = e;
    }
    if (be < 0) return false;  // the far pixel lies inside this face
    if (sil[(size_t)b * F + T] >> be & 1u) {
      c.e0 = be; c.e1 = (be + 1) % 3; c.s = bs; c.t = best;
      break;
    }
    const int N = nbr[T * 3 + be];
    entry = -1;
#pragma unroll
    for (int e = 0; e < 3; ++e)
      if (nbr[N * 3 + e] == T) entry = e;
    T = N;
    t_prev = best;
    if (step == kMaxWalk - 1) return false;
  }
  const float best = c.t;
  c.face = T; c.du = uo - uf; c.lv = lv; c.horiz = horiz;
  if (best > 0.5f) {  // the face reaches past the midpoint: the far pixel is partly covered
    c.tgt = o; c.src = f; c.delta = best - 0.5f; c.sign = 1.f;
  } else {            // the face stops short of the midpoint: the near pixel is partly uncovered
    c.tgt = f; c.src = o; c.delta = 0.5f - best; c.sign = -1.f;
  }
  return true;
}

__global__ void aa_fwd_kernel(const float* __restrict__ img, const int* __restrict__ id, const float* __restrict__ depth,
                              const float* __restrict__ fv, const uint8_t* __restrict__ sil, const int* __restrict__ nbr, int B, int F, int H, int W,
                              int C, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * H * W) return;
  const int b = i / (H * W), y = i / W % H, x = i % W;
  for (int k = 0; k < 2; ++k) {
    const bool horiz = k == 0;
    if (horiz ? x + 1 >= W : y + 1 >= H) continue;
    Cross c;
    if (!find_cross(fv, sil, nbr, id, depth, b, F, H, W, x, y, horiz, c)) continue;
    for (int ch = 0; ch < C; ++ch)
      atomicAdd(out + c.tgt * C + ch, c.delta * (img[c.src * C + ch] - img[c.tgt * C + ch]));
  }
}

__global__ void aa_bwd_kernel(const float* __restrict__ img, const int* __restrict__ id, const float* __restrict__ depth,
                              const float* __restrict__ fv, const uint8_t* __restrict__ sil, const int* __restrict__ nbr, const float* __restrict__ gout,
                              int B, int F, int H, int W, int C, float* __restrict__ gimg, float* __restrict__ gfv) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * H * W) return;
  const int b = i / (H * W), y = i / W % H, x = i % W;
  for (int k = 0; k < 2; ++k) {
    const bool horiz = k == 0;
    if (horiz ? x + 1 >= W : y + 1 >= H) continue;
    Cross c;
    if (!find_cross(fv, sil, nbr, id, depth, b, F, H, W, x, y, horiz, c)) continue;
    float gd = 0.f;
    for (int ch = 0; ch < C; ++ch) {
      const float g = gout[c.tgt * C + ch];
      gd += g * (img[c.src * C + ch] - img[c.tgt * C + ch]);
      atomicAdd(gimg + c.src * C + ch, c.delta * g);
      atomicAdd(gimg + c.tgt * C + ch, -c.delta * g);
    }
    // t = (uc - uf) / du, uc = au + s (bu - au), s = (lv - av) / (bv - av)
    const float gu = gd * c.sign / c.du;
    const float* v = fv + ((size_t)b * F + c.face) * 9;
    const int ui = c.horiz ? 0 : 1, vi = c.horiz ? 1 : 0;
    const float au = v[c.e0 * 3 + ui], av = v[c.e0 * 3 + vi], bu = v[c.e1 * 3 + ui], bv = v[c.e1 * 3 + vi];
    const float inv = 1.f / ((bv - av) * (bv - av));
    float* g = gfv + ((size_t)b * F + c.face) * 9;
    atomicAdd(g + c.e0 * 3 + ui, gu * (1.f - c.s));
    atomicAdd(g + c.e1 * 3 + ui, gu * c.s);
    atomicAdd(g + c.e0 * 3 + vi, gu * (bu - au) * (c.lv - bv) * inv);
    atomicAdd(g + c.e1 * 3 + vi, -gu * (bu - au) * (c.lv - av) * inv);
  }
}

void check(const torch::Tensor& t, c10::ScalarType ty, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == ty, name, ": wrong device, layout or dtype");
}

}  // namespace

// fv [B, F, 3, 3] (x_ndc, y_ndc, view depth) -> id [B, H, W] int32 (-1: background), depth [B, H, W]
std::vector<torch::Tensor> raster(torch::Tensor fv, int64_t H, int64_t W) {
  check(fv, torch::kFloat32, "fv");
  const int B = fv.size(0), F = fv.size(1);
  auto id = torch::empty({B, H, W}, fv.options().dtype(torch::kInt32));
  auto depth = torch::empty({B, H, W}, fv.options());
  const dim3 grid(((W + kTile - 1) / kTile) * ((H + kTile - 1) / kTile), B);
  raster_kernel<<<grid, kBlock, 0, c10::cuda::getCurrentCUDAStream()>>>(fv.data_ptr<float>(), F, H, W,
                                                                         id.data_ptr<int>(), depth.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {id, depth};
}

// img [B, H, W, C]; sil [B, F] uint8, bit e set if edge e (v_e -> v_{e+1}) of the face is a silhouette edge;
// nbr [F, 3] int32, the face across each edge
torch::Tensor antialias_fwd(torch::Tensor img, torch::Tensor id, torch::Tensor depth, torch::Tensor fv, torch::Tensor sil,
                            torch::Tensor nbr) {
  check(img, torch::kFloat32, "img");
  check(id, torch::kInt32, "id");
  check(depth, torch::kFloat32, "depth");
  check(fv, torch::kFloat32, "fv");
  check(sil, torch::kUInt8, "sil");
  check(nbr, torch::kInt32, "nbr");
  const int B = img.size(0), H = img.size(1), W = img.size(2), C = img.size(3), F = fv.size(1);
  auto out = img.clone();
  const int n = B * H * W;
  aa_fwd_kernel<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      img.data_ptr<float>(), id.data_ptr<int>(), depth.data_ptr<float>(), fv.data_ptr<float>(), sil.data_ptr<uint8_t>(), nbr.data_ptr<int>(),
      B, F, H, W, C, out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<torch::Tensor> antialias_bwd(torch::Tensor img, torch::Tensor id, torch::Tensor depth, torch::Tensor fv,
                                         torch::Tensor sil, torch::Tensor nbr, torch::Tensor gout) {
  check(gout, torch::kFloat32, "gout");
  const int B = img.size(0), H = img.size(1), W = img.size(2), C = img.size(3), F = fv.size(1);
  auto gimg = gout.clone();
  auto gfv = torch::zeros_like(fv);
  const int n = B * H * W;
  aa_bwd_kernel<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      img.data_ptr<float>(), id.data_ptr<int>(), depth.data_ptr<float>(), fv.data_ptr<float>(), sil.data_ptr<uint8_t>(), nbr.data_ptr<int>(),
      gout.data_ptr<float>(), B, F, H, W, C, gimg.data_ptr<float>(), gfv.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gimg, gfv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("raster", &raster);
  m.def("antialias_fwd", &antialias_fwd);
  m.def("antialias_bwd", &antialias_bwd);
}
