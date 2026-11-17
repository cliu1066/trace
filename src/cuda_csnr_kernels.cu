// CUDA backend for ModifiedCSNR::contrastMap (the part that is ~97% of the metric's time).
//
// Per call:
//   1. upload the window (float, [0,1])
//   2. for each scale: separable Gaussian -> local mean (+ kEps + lumFloor)
//   3. one kernel: for every pixel, 4 orientations x all scales of the quantised Gabor kernels
//      (direct 2-D correlation out of shared memory), |response| / local mean, running max
//   4. download the contrast map
// Border handling is BORDER_REFLECT (fedcba|abcdefgh|hgfedcba), like the CPU path.
#include <algorithm>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "cuda_csnr_gpu.hpp"

#define TRACE_CUDA_CHECK(call)                                                                   \
  do {                                                                                           \
    const cudaError_t e_ = (call);                                                               \
    if (e_ != cudaSuccess)                                                                       \
      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " (" #call \
                               ") at " __FILE__ ":" + std::to_string(__LINE__));                 \
  } while (0)

namespace trace {
namespace gpu {
namespace {

constexpr int kMaxScales = 4;
constexpr int kMaxTaps = 4096;  // float4 entries in constant memory (64 KB)
constexpr int BX = 32, BY = 8;  // output tile per thread block of the SGW kernel

__constant__ float4 c_taps[kMaxTaps];

__device__ __forceinline__ int reflect(int i, int n) {
  if (n == 1) return 0;
  while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i;
  return i;
}

struct SgwArgs {
  const float* in;
  float* out;
  const float* mean[kMaxScales];
  int W, H, nScales, maxR;
  int radius[kMaxScales];
  int tapOffset[kMaxScales];
};

__global__ void sgwContrastKernel(SgwArgs a) {
  extern __shared__ float tile[];
  const int R = a.maxR, tw = BX + 2 * R, th = BY + 2 * R;
  const int x0 = blockIdx.x * BX, y0 = blockIdx.y * BY;

  // cooperative load of the input tile + halo (reflected at the window border)
  for (int i = threadIdx.y * BX + threadIdx.x; i < tw * th; i += BX * BY) {
    const int ty = i / tw, tx = i - ty * tw;
    const int gx = reflect(x0 + tx - R, a.W), gy = reflect(y0 + ty - R, a.H);
    tile[i] = a.in[static_cast<size_t>(gy) * a.W + gx];
  }
  __syncthreads();

  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= a.W || y >= a.H) return;

  float best = 0.f;
  for (int s = 0; s < a.nScales; ++s) {
    const int r = a.radius[s], n = 2 * r + 1, off = a.tapOffset[s];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;  // the 4 orientations
    for (int dy = 0; dy < n; ++dy) {
      const float* row = tile + (threadIdx.y + R - r + dy) * tw + (threadIdx.x + R - r);
      const int kb = off + dy * n;
      for (int dx = 0; dx < n; ++dx) {
        const float v = row[dx];
        const float4 k = c_taps[kb + dx];
        a0 = fmaf(k.x, v, a0);
        a1 = fmaf(k.y, v, a1);
        a2 = fmaf(k.z, v, a2);
        a3 = fmaf(k.w, v, a3);
      }
    }
    const float m = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    best = fmaxf(best, m / a.mean[s][static_cast<size_t>(y) * a.W + x]);
  }
  a.out[static_cast<size_t>(y) * a.W + x] = best;
}

// Separable Gaussian, horizontal pass.
__global__ void blurRows(const float* in, float* out, const float* g, int r, int W, int H) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const float* row = in + static_cast<size_t>(y) * W;
  float acc = 0.f;
  for (int t = -r; t <= r; ++t) acc += g[t + r] * row[reflect(x + t, W)];
  out[static_cast<size_t>(y) * W + x] = acc;
}

// Vertical pass; also adds the local-mean offset (kEps + lumFloor).
__global__ void blurColsOffset(const float* in, float* out, const float* g, int r, int W, int H, float offset) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float acc = 0.f;
  for (int t = -r; t <= r; ++t) acc += g[t + r] * in[static_cast<size_t>(reflect(y + t, H)) * W + x];
  out[static_cast<size_t>(y) * W + x] = acc + offset;
}

const void* g_tapsOwner = nullptr;  // which SgwGpu currently owns the constant-memory taps

}  // namespace

struct SgwGpu::Impl {
  int nScales = 0, maxR = 0;
  std::vector<int> radius, gaussRadius, tapOffset, gaussOffset;
  std::vector<float4> packed;
  float meanOffset = 0;

  float* dGauss = nullptr;
  float *dIn = nullptr, *dOut = nullptr, *dTmp = nullptr;
  float* dMean[kMaxScales] = {nullptr, nullptr, nullptr, nullptr};
  size_t capacity = 0;  // pixels

  void freeImages() {
    cudaFree(dIn);
    cudaFree(dOut);
    cudaFree(dTmp);
    for (float*& m : dMean) {
      cudaFree(m);
      m = nullptr;
    }
    dIn = dOut = dTmp = nullptr;
    capacity = 0;
  }

  void ensure(size_t pixels) {
    if (pixels <= capacity) return;
    freeImages();
    const size_t bytes = pixels * sizeof(float);
    TRACE_CUDA_CHECK(cudaMalloc(&dIn, bytes));
    TRACE_CUDA_CHECK(cudaMalloc(&dOut, bytes));
    TRACE_CUDA_CHECK(cudaMalloc(&dTmp, bytes));
    for (int s = 0; s < nScales; ++s) TRACE_CUDA_CHECK(cudaMalloc(&dMean[s], bytes));
    capacity = pixels;
  }
};

SgwGpu::SgwGpu(std::vector<int> radius, std::vector<std::vector<float>> taps4, std::vector<int> gaussRadius,
               std::vector<std::vector<float>> gauss, float meanOffset)
    : p_(new Impl) {
  Impl& s = *p_;
  s.nScales = static_cast<int>(radius.size());
  if (s.nScales < 1 || s.nScales > kMaxScales || taps4.size() != radius.size() ||
      gaussRadius.size() != radius.size() || gauss.size() != radius.size())
    throw std::invalid_argument("SgwGpu: bad tables");
  TRACE_CUDA_CHECK(cudaFree(0));  // create the CUDA context now, not inside the first timed call

  int total = 0;
  std::vector<float> allGauss;
  for (int i = 0; i < s.nScales; ++i) {
    const int n = 2 * radius[static_cast<size_t>(i)] + 1;
    if (taps4[static_cast<size_t>(i)].size() != static_cast<size_t>(n) * n * 4 ||
        gauss[static_cast<size_t>(i)].size() != static_cast<size_t>(2 * gaussRadius[static_cast<size_t>(i)] + 1))
      throw std::invalid_argument("SgwGpu: table size mismatch");
    s.tapOffset.push_back(total);
    total += n * n;
    s.maxR = std::max(s.maxR, radius[static_cast<size_t>(i)]);
    for (size_t t = 0; t < static_cast<size_t>(n) * n; ++t) {
      const float* q = &taps4[static_cast<size_t>(i)][t * 4];
      s.packed.push_back(make_float4(q[0], q[1], q[2], q[3]));
    }
    s.gaussOffset.push_back(static_cast<int>(allGauss.size()));
    allGauss.insert(allGauss.end(), gauss[static_cast<size_t>(i)].begin(), gauss[static_cast<size_t>(i)].end());
  }
  if (total > kMaxTaps) throw std::invalid_argument("SgwGpu: kernels too large for constant memory");
  const size_t smem = static_cast<size_t>(BX + 2 * s.maxR) * (BY + 2 * s.maxR) * sizeof(float);
  if (smem > 48 * 1024) throw std::invalid_argument("SgwGpu: kernel radius too large for shared memory");
  s.radius = std::move(radius);
  s.gaussRadius = std::move(gaussRadius);
  s.meanOffset = meanOffset;

  TRACE_CUDA_CHECK(cudaMalloc(&s.dGauss, allGauss.size() * sizeof(float)));
  TRACE_CUDA_CHECK(cudaMemcpy(s.dGauss, allGauss.data(), allGauss.size() * sizeof(float), cudaMemcpyHostToDevice));
}

SgwGpu::~SgwGpu() {
  if (!p_) return;
  if (g_tapsOwner == this) g_tapsOwner = nullptr;
  p_->freeImages();
  cudaFree(p_->dGauss);
}

bool SgwGpu::available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void SgwGpu::contrast(const float* in, int W, int H, float* out) {
  Impl& s = *p_;
  if (W < 1 || H < 1) throw std::invalid_argument("SgwGpu: empty window");
  const size_t px = static_cast<size_t>(W) * H, bytes = px * sizeof(float);
  s.ensure(px);
  if (g_tapsOwner != this) {  // constant memory is one global table: (re)load it if another instance used it
    TRACE_CUDA_CHECK(cudaMemcpyToSymbol(c_taps, s.packed.data(), s.packed.size() * sizeof(float4)));
    g_tapsOwner = this;
  }
  TRACE_CUDA_CHECK(cudaMemcpy(s.dIn, in, bytes, cudaMemcpyHostToDevice));

  const dim3 blk2(16, 16), grd2((W + 15) / 16, (H + 15) / 16);
  for (int sc = 0; sc < s.nScales; ++sc) {
    const float* g = s.dGauss + s.gaussOffset[static_cast<size_t>(sc)];
    const int gr = s.gaussRadius[static_cast<size_t>(sc)];
    blurRows<<<grd2, blk2>>>(s.dIn, s.dTmp, g, gr, W, H);
    blurColsOffset<<<grd2, blk2>>>(s.dTmp, s.dMean[sc], g, gr, W, H, s.meanOffset);
  }

  SgwArgs a{};
  a.in = s.dIn;
  a.out = s.dOut;
  a.W = W;
  a.H = H;
  a.nScales = s.nScales;
  a.maxR = s.maxR;
  for (int sc = 0; sc < s.nScales; ++sc) {
    a.mean[sc] = s.dMean[sc];
    a.radius[sc] = s.radius[static_cast<size_t>(sc)];
    a.tapOffset[sc] = s.tapOffset[static_cast<size_t>(sc)];
  }
  const dim3 blk(BX, BY), grd((W + BX - 1) / BX, (H + BY - 1) / BY);
  const size_t smem = static_cast<size_t>(BX + 2 * s.maxR) * (BY + 2 * s.maxR) * sizeof(float);
  sgwContrastKernel<<<grd, blk, smem>>>(a);
  TRACE_CUDA_CHECK(cudaGetLastError());
  TRACE_CUDA_CHECK(cudaMemcpy(out, s.dOut, bytes, cudaMemcpyDeviceToHost));  // also waits for the kernels
}

}  // namespace gpu
}  // namespace trace
