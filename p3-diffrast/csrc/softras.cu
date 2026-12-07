// Soft rasterizer, forward and backward. Same math as softras/reference.py.
// One thread per pixel walks the faces; the block stages faces in shared memory 256 at a time, and each face's
// bounding box, grown by the cutoff radius sqrt(X_CUT * sigma), rejects pixels it cannot reach. The color softmax
// is computed online in one pass (running max, sum, weighted color). The backward walks the faces again,
// recomputes each fragment, and adds its gradient to the face with atomics.
//   version 0: a block is 256 consecutive pixels and tests every face.
//   version 1: a block is a 16x16 pixel tile. Staging keeps only the faces whose box meets the tile (ballot + popc
//              compaction), so the inner loop sees a short list. The backward sums each face's gradient over the
//              warp with shuffles before the atomics when more than one lane touched it.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

namespace {

constexpr int kBlock = 256, kTile = 16;
constexpr float X_CUT = 9.21024036697585f;  // log(1e4 - 1)
constexpr float MIN_AREA = 1e-10f;

struct Params {
  int B, F, H, W;
  float sigma, inv_sigma, inv_gamma, bg_logit, znear, zfar, margin;
  float bg[3];
};

struct Face {
  float ax, ay, bx, by, cx, cy;
  float iz[3];  // 1 / depth per vertex
  float col[3];
  float x0, x1, y0, y1;  // bounding box grown by the cutoff radius; empty for degenerate faces
  int fi;                // face index within the view
};

__device__ __forceinline__ float cross(float ax, float ay, float bx, float by) { return ax * by - ay * bx; }

__device__ __forceinline__ float softplus(float x) { return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))); }

__device__ __forceinline__ float sigmoid(float x) {
  const float e = expf(-fabsf(x));
  return x >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
}

__device__ void load_face(Face& f, const float* fv, const float* col, const Params& p) {
  f.ax = fv[0]; f.ay = fv[1]; f.iz[0] = 1.f / fv[2];
  f.bx = fv[3]; f.by = fv[4]; f.iz[1] = 1.f / fv[5];
  f.cx = fv[6]; f.cy = fv[7]; f.iz[2] = 1.f / fv[8];
  f.col[0] = col[0]; f.col[1] = col[1]; f.col[2] = col[2];
  const float area = cross(f.bx - f.ax, f.by - f.ay, f.cx - f.ax, f.cy - f.ay);
  if (fabsf(area) > MIN_AREA) {
    f.x0 = fminf(f.ax, fminf(f.bx, f.cx)) - p.margin;
    f.x1 = fmaxf(f.ax, fmaxf(f.bx, f.cx)) + p.margin;
    f.y0 = fminf(f.ay, fminf(f.by, f.cy)) - p.margin;
    f.y1 = fmaxf(f.ay, fmaxf(f.by, f.cy)) + p.margin;
  } else {
    f.x0 = 1.f; f.x1 = -1.f; f.y0 = 1.f; f.y1 = -1.f;
  }
}

struct Frag {
  float x;       // signed d^2 / sigma
  bool inside;
  int edge;      // closest edge: 0 ab, 1 bc, 2 ca
  float t;       // clamped segment parameter of the closest point
  float area, w[3], ws, wn[3], zinv, z;
};

__device__ __forceinline__ void seg(float px, float py, float ax, float ay, float bx, float by, int e, Frag& o, float& best) {
  const float ex = bx - ax, ey = by - ay;
  const float t = fminf(fmaxf(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey), 0.f), 1.f);
  const float qx = ax + t * ex - px, qy = ay + t * ey - py;
  const float d2 = qx * qx + qy * qy;
  if (d2 < best) {
    best = d2;
    o.edge = e;
    o.t = t;
  }
}

// false if the face does not contribute to this pixel
__device__ __forceinline__ bool fragment(const Face& f, float px, float py, const Params& p, Frag& o) {
  if (px < f.x0 || px > f.x1 || py < f.y0 || py > f.y1) return false;
  o.area = cross(f.bx - f.ax, f.by - f.ay, f.cx - f.ax, f.cy - f.ay);
  o.w[0] = cross(f.bx - px, f.by - py, f.cx - px, f.cy - py) / o.area;
  o.w[1] = cross(f.cx - px, f.cy - py, f.ax - px, f.ay - py) / o.area;
  o.w[2] = cross(f.ax - px, f.ay - py, f.bx - px, f.by - py) / o.area;
  o.inside = o.w[0] >= 0.f && o.w[1] >= 0.f && o.w[2] >= 0.f;
  float d2 = INFINITY;
  seg(px, py, f.ax, f.ay, f.bx, f.by, 0, o, d2);
  seg(px, py, f.bx, f.by, f.cx, f.cy, 1, o, d2);
  seg(px, py, f.cx, f.cy, f.ax, f.ay, 2, o, d2);
  o.x = (o.inside ? d2 : -d2) * p.inv_sigma;
  if (!o.inside && o.x < -X_CUT) return false;
  // depth from barycentrics clamped to [0, 1] and renormalized, linear in 1 / depth
  o.ws = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) o.ws += fminf(fmaxf(o.w[i], 0.f), 1.f);
  o.zinv = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    o.wn[i] = fminf(fmaxf(o.w[i], 0.f), 1.f) / o.ws;
    o.zinv += o.wn[i] * f.iz[i];
  }
  o.z = (p.zfar - 1.f / o.zinv) / (p.zfar - p.znear);
  return true;
}

// d(fragment) -> g[0..8] = d (ax ay za bx by zb cx cy zc), given d x and d z
__device__ __forceinline__ void frag_grad(const Face& f, const Frag& q, float px, float py, float gx, float gz,
                                          const Params& p, float* g) {
  const float vx[3] = {f.ax, f.bx, f.cx}, vy[3] = {f.ay, f.by, f.cy};
  {  // x = +-d2 / sigma, d2 = |p - q|^2, q = (1 - t) e0 + t e1
    // weight of each vertex in q, written without runtime indexing so g stays in registers
    float c[3], qx = 0.f, qy = 0.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      c[i] = i == q.edge ? 1.f - q.t : i == (q.edge + 1) % 3 ? q.t : 0.f;
      qx += c[i] * vx[i];
      qy += c[i] * vy[i];
    }
    const float gd = gx * (q.inside ? p.inv_sigma : -p.inv_sigma) * -2.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      g[i * 3] += gd * (px - qx) * c[i];
      g[i * 3 + 1] += gd * (py - qy) * c[i];
    }
  }
  // z = (zfar - 1 / zinv) / (zfar - znear), zinv = sum wn_i iz_i, wn = clamp(w) / sum clamp(w), w = num / area
  const float gzinv = gz / ((p.zfar - p.znear) * q.zinv * q.zinv);
  float gwn[3], dot = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    gwn[i] = gzinv * f.iz[i];
    g[i * 3 + 2] += -gzinv * q.wn[i] * f.iz[i] * f.iz[i];
    dot += gwn[i] * q.wn[i];
  }
  float gn[3], gA = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float gw = (q.w[i] >= 0.f && q.w[i] <= 1.f) ? (gwn[i] - dot) / q.ws : 0.f;
    gn[i] = gw / q.area;
    gA -= gw * q.w[i] / q.area;
  }
  const float ax = f.ax, ay = f.ay, bx = f.bx, by = f.by, cx = f.cx, cy = f.cy;
  g[0] += -gn[1] * (cy - py) + gn[2] * (by - py) + gA * (by - cy);
  g[1] += gn[1] * (cx - px) - gn[2] * (bx - px) + gA * (cx - bx);
  g[3] += gn[0] * (cy - py) - gn[2] * (ay - py) + gA * (cy - ay);
  g[4] += -gn[0] * (cx - px) + gn[2] * (ax - px) + gA * (ax - cx);
  g[6] += -gn[0] * (by - py) + gn[1] * (ay - py) + gA * (ay - by);
  g[7] += gn[0] * (bx - px) - gn[1] * (ax - px) + gA * (bx - ax);
}

struct Pixel {
  int idx;  // y * W + x, or -1 outside the image
  float px, py;
  float rx0, rx1, ry0, ry1;  // the block's pixel-center rectangle (TILED only)
};

template <bool TILED>
__device__ __forceinline__ Pixel pixel_of(const Params& p) {
  Pixel q;
  int x, y;
  if (TILED) {
    const int tiles_x = (p.W + kTile - 1) / kTile;
    const int tx = blockIdx.x % tiles_x, ty = blockIdx.x / tiles_x;
    x = tx * kTile + threadIdx.x % kTile;
    y = ty * kTile + threadIdx.x / kTile;
    q.rx0 = 2.f * (tx * kTile + 0.5f) / p.W - 1.f;
    q.rx1 = 2.f * (min(p.W, (tx + 1) * kTile) - 0.5f) / p.W - 1.f;
    q.ry1 = 1.f - 2.f * (ty * kTile + 0.5f) / p.H;
    q.ry0 = 1.f - 2.f * (min(p.H, (ty + 1) * kTile) - 0.5f) / p.H;
  } else {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x = i % p.W;
    y = i / p.W;
  }
  q.idx = (x < p.W && y < p.H) ? y * p.W + x : -1;
  q.px = 2.f * (x + 0.5f) / p.W - 1.f;
  q.py = 1.f - 2.f * (y + 0.5f) / p.H;
  return q;
}

// Stage faces [f0, f0 + 256) of view b into sf; TILED keeps only those whose box meets the block's rectangle.
// Returns how many were staged. Call between two __syncthreads.
template <bool TILED>
__device__ __forceinline__ int stage(Face* sf, int* warp_n, const float* fv, const float* col, int b, int f0,
                                     const Params& p, const Pixel& q) {
  const int f = f0 + threadIdx.x;
  if (!TILED) {
    if (f < p.F) {
      load_face(sf[threadIdx.x], fv + ((size_t)b * p.F + f) * 9, col + ((size_t)b * p.F + f) * 3, p);
      sf[threadIdx.x].fi = f;
    }
    __syncthreads();
    return min(kBlock, p.F - f0);
  }
  Face fc;
  bool keep = false;
  if (f < p.F) {
    load_face(fc, fv + ((size_t)b * p.F + f) * 9, col + ((size_t)b * p.F + f) * 3, p);
    fc.fi = f;
    keep = !(fc.x1 < q.rx0 || fc.x0 > q.rx1 || fc.y1 < q.ry0 || fc.y0 > q.ry1);
  }
  const unsigned bal = __ballot_sync(0xffffffffu, keep);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  if (lane == 0) warp_n[warp] = __popc(bal);
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kBlock / 32; ++w) {
    base += w < warp ? warp_n[w] : 0;
    total += warp_n[w];
  }
  if (keep) sf[base + __popc(bal & ((1u << lane) - 1))] = fc;
  __syncthreads();
  return total;
}

template <bool TILED>
__global__ void __launch_bounds__(kBlock) fwd_kernel(const float* __restrict__ fv, const float* __restrict__ col, Params p,
                                                     float* __restrict__ out, float* __restrict__ aux) {
  __shared__ Face sf[kBlock];
  __shared__ int warp_n[kBlock / 32];
  const int b = blockIdx.y, P = p.H * p.W;
  const Pixel q = pixel_of<TILED>(p);
  float L = 0.f, m = p.bg_logit, s = 1.f, acc[3] = {p.bg[0], p.bg[1], p.bg[2]};
  for (int f0 = 0; f0 < p.F; f0 += kBlock) {
    __syncthreads();
    const int n = stage<TILED>(sf, warp_n, fv, col, b, f0, p, q);
    if (q.idx < 0) continue;
    for (int k = 0; k < n; ++k) {
      const Face& f = sf[k];
      Frag r;
      if (!fragment(f, q.px, q.py, p, r)) continue;
      L += softplus(r.x);
      const float l = -softplus(-r.x) + r.z * p.inv_gamma;
      if (l > m) {
        const float sc = expf(m - l);
        s = s * sc + 1.f;
#pragma unroll
        for (int c = 0; c < 3; ++c) acc[c] = acc[c] * sc + f.col[c];
        m = l;
      } else {
        const float e = expf(l - m);
        s += e;
#pragma unroll
        for (int c = 0; c < 3; ++c) acc[c] += e * f.col[c];
      }
    }
  }
  if (q.idx < 0) return;
  const size_t o = (size_t)b * P + q.idx;
  out[o * 4] = acc[0] / s;
  out[o * 4 + 1] = acc[1] / s;
  out[o * 4 + 2] = acc[2] / s;
  out[o * 4 + 3] = -expm1f(-L);
  aux[o * 2] = L;
  aux[o * 2 + 1] = m + logf(s);
}

template <bool TILED, bool REDUCE>
__global__ void __launch_bounds__(kBlock) bwd_kernel(const float* __restrict__ fv, const float* __restrict__ col, Params p,
                                                     const float* __restrict__ out, const float* __restrict__ aux,
                                                     const float* __restrict__ gout, float* __restrict__ gfv,
                                                     float* __restrict__ gcol) {
  __shared__ Face sf[kBlock];
  __shared__ int warp_n[kBlock / 32];
  const int b = blockIdx.y, P = p.H * p.W;
  const Pixel q = pixel_of<TILED>(p);
  float I[3] = {}, gI[3] = {}, gS = 0.f, T = 0.f, lse = 0.f;
  if (q.idx >= 0) {
    const size_t o = (size_t)b * P + q.idx;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      I[c] = out[o * 4 + c];
      gI[c] = gout[o * 4 + c];
    }
    gS = gout[o * 4 + 3];
    T = expf(-aux[o * 2]);  // 1 - S
    lse = aux[o * 2 + 1];
  }
  const int lane = threadIdx.x % 32;
  for (int f0 = 0; f0 < p.F; f0 += kBlock) {
    __syncthreads();
    const int n = stage<TILED>(sf, warp_n, fv, col, b, f0, p, q);
    if (!REDUCE && q.idx < 0) continue;
    for (int k = 0; k < n; ++k) {
      const Face& f = sf[k];
      Frag r;
      const bool on = q.idx >= 0 && fragment(f, q.px, q.py, p, r);
      float g[12] = {};
      if (on) {
        const float D = sigmoid(r.x);
        const float w = expf(-softplus(-r.x) + r.z * p.inv_gamma - lse);
        float gl = 0.f;
#pragma unroll
        for (int c = 0; c < 3; ++c) gl += gI[c] * w * (f.col[c] - I[c]);
        // dS/dx = (1 - S) D; dlogD/dx = 1 - D; dl/dz = 1 / gamma
        frag_grad(f, r, q.px, q.py, gS * T * D + gl * (1.f - D), gl * p.inv_gamma, p, g);
#pragma unroll
        for (int c = 0; c < 3; ++c) g[9 + c] = gI[c] * w;
      }
      const size_t fi = (size_t)b * p.F + f.fi;
      bool write = on;
      if (REDUCE) {
        const unsigned bal = __ballot_sync(0xffffffffu, on);
        if (!bal) continue;
        if (__popc(bal) > 1) {
#pragma unroll
          for (int i = 0; i < 12; ++i)
#pragma unroll
            for (int o = 16; o; o >>= 1) g[i] += __shfl_xor_sync(0xffffffffu, g[i], o);
          write = lane == __ffs(bal) - 1;
        }
      }
      if (!write) continue;
#pragma unroll
      for (int i = 0; i < 9; ++i) atomicAdd(gfv + fi * 9 + i, g[i]);
#pragma unroll
      for (int c = 0; c < 3; ++c) atomicAdd(gcol + fi * 3 + c, g[9 + c]);
    }
  }
}

Params params(const torch::Tensor& fv, int64_t H, int64_t W, double sigma, double gamma, double eps, double znear,
              double zfar, const std::vector<double>& bg) {
  TORCH_CHECK(bg.size() == 3, "bg must have 3 values");
  Params p;
  p.B = fv.size(0);
  p.F = fv.size(1);
  p.H = H;
  p.W = W;
  p.sigma = sigma;
  p.inv_sigma = 1.0 / sigma;
  p.inv_gamma = 1.0 / gamma;
  p.bg_logit = eps / gamma;
  p.znear = znear;
  p.zfar = zfar;
  p.margin = std::sqrt(X_CUT * sigma) * 1.001f;
  for (int c = 0; c < 3; ++c) p.bg[c] = bg[c];
  return p;
}

dim3 grid_of(const Params& p, int version) {
  if (version == 0) return dim3((p.H * p.W + kBlock - 1) / kBlock, p.B);
  return dim3(((p.W + kTile - 1) / kTile) * ((p.H + kTile - 1) / kTile), p.B);
}

void check(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat32, name, " must be contiguous float32 CUDA");
}

}  // namespace

// fv [B, F, 3, 3], col [B, F, 3] -> out [B, H, W, 4] (rgb, silhouette), aux [B, H, W, 2] (sum softplus, logsumexp)
std::vector<torch::Tensor> softras_fwd(torch::Tensor fv, torch::Tensor col, int64_t H, int64_t W, double sigma, double gamma,
                                       double eps, double znear, double zfar, std::vector<double> bg, int64_t version) {
  check(fv, "fv");
  check(col, "col");
  const Params p = params(fv, H, W, sigma, gamma, eps, znear, zfar, bg);
  auto out = torch::empty({p.B, H, W, 4}, fv.options());
  auto aux = torch::empty({p.B, H, W, 2}, fv.options());
  auto s = c10::cuda::getCurrentCUDAStream();
  if (version == 0)
    fwd_kernel<false><<<grid_of(p, 0), kBlock, 0, s>>>(fv.data_ptr<float>(), col.data_ptr<float>(), p, out.data_ptr<float>(),
                                                     aux.data_ptr<float>());
  else
    fwd_kernel<true><<<grid_of(p, 1), kBlock, 0, s>>>(fv.data_ptr<float>(), col.data_ptr<float>(), p, out.data_ptr<float>(),
                                                    aux.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, aux};
}

// version 0: v0; 1: tiles + warp-reduced atomics; 2: tiles, plain atomics (to measure the two separately)
std::vector<torch::Tensor> softras_bwd(torch::Tensor fv, torch::Tensor col, torch::Tensor out, torch::Tensor aux,
                                       torch::Tensor gout, double sigma, double gamma, double eps, double znear, double zfar,
                                       std::vector<double> bg, int64_t version) {
  for (auto* t : {&fv, &col, &out, &aux, &gout}) check(*t, "softras_bwd input");
  const Params p = params(fv, out.size(1), out.size(2), sigma, gamma, eps, znear, zfar, bg);
  auto gfv = torch::zeros_like(fv);
  auto gcol = torch::zeros_like(col);
  auto s = c10::cuda::getCurrentCUDAStream();
  const float *F = fv.data_ptr<float>(), *C = col.data_ptr<float>(), *O = out.data_ptr<float>(), *A = aux.data_ptr<float>(),
              *G = gout.data_ptr<float>();
  if (version == 0)
    bwd_kernel<false, false><<<grid_of(p, 0), kBlock, 0, s>>>(F, C, p, O, A, G, gfv.data_ptr<float>(), gcol.data_ptr<float>());
  else if (version == 1)
    bwd_kernel<true, true><<<grid_of(p, 1), kBlock, 0, s>>>(F, C, p, O, A, G, gfv.data_ptr<float>(), gcol.data_ptr<float>());
  else
    bwd_kernel<true, false><<<grid_of(p, 1), kBlock, 0, s>>>(F, C, p, O, A, G, gfv.data_ptr<float>(), gcol.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gfv, gcol};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softras_fwd", &softras_fwd);
  m.def("softras_bwd", &softras_bwd);
}
