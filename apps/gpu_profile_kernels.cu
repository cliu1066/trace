// CUDA half of gpu_profile. It includes the production kernels, so what is timed here is exactly
// what ModifiedCSNRCuda runs. This file therefore also defines SgwGpu: do not link trace_cuda
// into the same program.
#include "../src/cuda_csnr_kernels.cu"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "gpu_profile.hpp"

namespace trace {
namespace gpu {
namespace {

__global__ void emptyKernel() {}

// The comparison with a run-time value keeps the load; `sink` is never written in practice.
__global__ void readKernel(const uint32_t* in, size_t n, uint32_t never, uint32_t* sink) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && in[i] == never) *sink = static_cast<uint32_t>(i);
}

__global__ void writeKernel(uint32_t* out, size_t n, uint32_t value) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = value;
}

// sgwContrastKernel with the filter loop removed. Keep the load in step with that kernel.
__global__ void sgwLoadOnlyKernel(SgwArgs a) {
  extern __shared__ float tile[];
  const int R = a.maxR, tw = BX + 2 * R, th = BY + 2 * R;
  const int x0 = blockIdx.x * BX, y0 = blockIdx.y * BY;
  for (int i = threadIdx.y * BX + threadIdx.x; i < tw * th; i += BX * BY) {
    const int ty = i / tw, tx = i - ty * tw;
    const int gx = reflect(x0 + tx - R, a.W), gy = reflect(y0 + ty - R, a.H);
    tile[i] = a.in[static_cast<size_t>(gy) * a.W + gx];
  }
  __syncthreads();

  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= a.W || y >= a.H) return;
  const size_t p = static_cast<size_t>(y) * a.W + x;
  const float v = tile[(threadIdx.y + R) * tw + threadIdx.x + R];
  float best = 0.f;
  for (int s = 0; s < a.nScales; ++s) best = fmaxf(best, v / a.mean[s][p]);
  a.out[p] = best;
}

}  // namespace
}  // namespace gpu

namespace prof {

using clk = std::chrono::steady_clock;
static double msSince(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

const char* memName(Mem m) {
  switch (m) {
    case Mem::Pageable: return "pageable+copy";
    case Mem::Pinned: return "pinned+copy";
    case Mem::Mapped: return "mapped";
    case Mem::Managed: return "managed";
  }
  return "?";
}

// ---- Buffer --------------------------------------------------------------- //
Buffer::Buffer(Mem kind, size_t bytes) : kind_(kind), bytes_(bytes) {
  try {
    switch (kind_) {
      case Mem::Pageable:
        if (posix_memalign(&host_, 4096, bytes_) != 0) throw std::runtime_error("out of host memory");
        TRACE_CUDA_CHECK(cudaMalloc(&dev_, bytes_));
        break;
      case Mem::Pinned:
        TRACE_CUDA_CHECK(cudaHostAlloc(&host_, bytes_, cudaHostAllocDefault));
        TRACE_CUDA_CHECK(cudaMalloc(&dev_, bytes_));
        break;
      case Mem::Mapped:
        TRACE_CUDA_CHECK(cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped));
        TRACE_CUDA_CHECK(cudaHostGetDevicePointer(&dev_, host_, 0));
        break;
      case Mem::Managed:
        TRACE_CUDA_CHECK(cudaMallocManaged(&host_, bytes_));
        dev_ = host_;
        break;
    }
    std::memset(host_, 0, bytes_);  // touch every page now, not inside a timed section
    if (copies()) TRACE_CUDA_CHECK(cudaMemset(dev_, 0, bytes_));
    TRACE_CUDA_CHECK(cudaDeviceSynchronize());
  } catch (...) {
    release();
    throw;
  }
}

void Buffer::release() {
  cudaDeviceSynchronize();
  switch (kind_) {
    case Mem::Pageable:
      std::free(host_);
      cudaFree(dev_);
      break;
    case Mem::Pinned:
      if (host_) cudaFreeHost(host_);
      cudaFree(dev_);
      break;
    case Mem::Mapped:
      if (host_) cudaFreeHost(host_);
      break;
    case Mem::Managed:
      cudaFree(host_);
      break;
  }
  host_ = dev_ = nullptr;
}

Buffer::~Buffer() { release(); }

// ---- Profiler ------------------------------------------------------------- //
struct Profiler::Impl {
  std::vector<int> radius, gaussRadius, tapOffset, gaussOffset;
  std::vector<float4> packed;
  int maxR = 0;
  float meanOffset = 0;

  cudaEvent_t ev[3] = {nullptr, nullptr, nullptr};
  uint32_t* sink = nullptr;
  float *dGauss = nullptr, *dTmp = nullptr;
  float* dMean[gpu::kMaxScales] = {};
  size_t capacity = 0;

  void freeImages() {
    cudaFree(dTmp);
    dTmp = nullptr;
    for (float*& m : dMean) {
      cudaFree(m);
      m = nullptr;
    }
    capacity = 0;
  }

  ~Impl() {
    cudaDeviceSynchronize();
    if (gpu::g_tapsOwner == this) gpu::g_tapsOwner = nullptr;
    freeImages();
    cudaFree(dGauss);
    cudaFree(sink);
    for (cudaEvent_t e : ev)
      if (e) cudaEventDestroy(e);
  }

  double between(int a, int b) const {
    float ms = 0;
    TRACE_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[a], ev[b]));
    return ms;
  }

  // Times one launch: GPU time from events, wall time until the GPU is idle.
  template <class Launch>
  KernelTime timeKernel(Launch launch) {
    TRACE_CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = clk::now();
    TRACE_CUDA_CHECK(cudaEventRecord(ev[0]));
    launch();
    TRACE_CUDA_CHECK(cudaGetLastError());
    TRACE_CUDA_CHECK(cudaEventRecord(ev[1]));
    TRACE_CUDA_CHECK(cudaDeviceSynchronize());
    const double wall = msSince(t0);
    return {between(0, 1), wall};
  }
};

namespace {

constexpr unsigned kLinearBlock = 256;
unsigned linearBlocks(size_t words) { return static_cast<unsigned>((words + kLinearBlock - 1) / kLinearBlock); }

template <class ImplT>
gpu::SgwArgs makeArgs(const ImplT& s, const Buffer& in, const Buffer& out, int W, int H) {
  gpu::SgwArgs a{};
  a.in = static_cast<const float*>(in.dev());
  a.out = static_cast<float*>(out.dev());
  a.W = W;
  a.H = H;
  a.nScales = static_cast<int>(s.radius.size());
  a.maxR = s.maxR;
  for (size_t i = 0; i < s.radius.size(); ++i) {
    a.mean[i] = s.dMean[i];
    a.radius[i] = s.radius[i];
    a.tapOffset[i] = s.tapOffset[i];
  }
  return a;
}

}  // namespace

Profiler::Profiler(std::vector<int> radius, const std::vector<std::vector<float>>& taps4, std::vector<int> gaussRadius,
                   const std::vector<std::vector<float>>& gauss, float meanOffset)
    : p_(new Impl) {
  Impl& s = *p_;
  if (radius.empty() || radius.size() > static_cast<size_t>(gpu::kMaxScales) || taps4.size() != radius.size() ||
      gauss.size() != radius.size() || gaussRadius.size() != radius.size())
    throw std::invalid_argument("Profiler: bad tables");
  std::vector<float> allGauss;
  for (size_t i = 0; i < radius.size(); ++i) {
    s.tapOffset.push_back(static_cast<int>(s.packed.size()));
    for (size_t t = 0; t + 3 < taps4[i].size(); t += 4)
      s.packed.push_back(make_float4(taps4[i][t], taps4[i][t + 1], taps4[i][t + 2], taps4[i][t + 3]));
    s.gaussOffset.push_back(static_cast<int>(allGauss.size()));
    allGauss.insert(allGauss.end(), gauss[i].begin(), gauss[i].end());
    s.maxR = std::max(s.maxR, radius[i]);
  }
  if (s.packed.size() > static_cast<size_t>(gpu::kMaxTaps)) throw std::invalid_argument("Profiler: too many taps");
  s.radius = std::move(radius);
  s.gaussRadius = std::move(gaussRadius);
  s.meanOffset = meanOffset;

  for (cudaEvent_t& e : s.ev) TRACE_CUDA_CHECK(cudaEventCreate(&e));
  TRACE_CUDA_CHECK(cudaMalloc(&s.sink, sizeof(uint32_t)));
  const size_t bytes = allGauss.size() * sizeof(float);
  TRACE_CUDA_CHECK(cudaMalloc(&s.dGauss, bytes));
  TRACE_CUDA_CHECK(cudaMemcpy(s.dGauss, allGauss.data(), bytes, cudaMemcpyHostToDevice));
}

Profiler::~Profiler() = default;

bool Profiler::available() { return gpu::SgwGpu::available(); }

DeviceInfo Profiler::info() {
  int dev = 0;
  TRACE_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  TRACE_CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  DeviceInfo d;
  d.name = p.name;
  TRACE_CUDA_CHECK(cudaRuntimeGetVersion(&d.cudaVersion));
  d.integrated = p.integrated != 0;
  d.canMapHost = p.canMapHostMemory != 0;
  d.managed = p.managedMemory != 0;
  d.concurrentManaged = p.concurrentManagedAccess != 0;
  return d;
}

// cudaMemcpy from pageable memory may return before the last DMA has finished, hence the sync.
void Profiler::upload(const Buffer& b) {
  if (!b.copies()) return;
  TRACE_CUDA_CHECK(cudaMemcpy(b.dev(), b.host(), b.bytes(), cudaMemcpyHostToDevice));
  TRACE_CUDA_CHECK(cudaDeviceSynchronize());
}

void Profiler::download(const Buffer& b) {
  if (!b.copies()) return;
  TRACE_CUDA_CHECK(cudaMemcpy(b.host(), b.dev(), b.bytes(), cudaMemcpyDeviceToHost));
  TRACE_CUDA_CHECK(cudaDeviceSynchronize());
}

KernelTime Profiler::empty() {
  return p_->timeKernel([] { gpu::emptyKernel<<<1, 1>>>(); });
}

KernelTime Profiler::read(const Buffer& b) {
  const size_t n = b.bytes() / sizeof(uint32_t);
  const uint32_t* in = static_cast<const uint32_t*>(b.dev());
  uint32_t* sink = p_->sink;
  return p_->timeKernel([=] { gpu::readKernel<<<linearBlocks(n), kLinearBlock>>>(in, n, 0xDEADBEEFu, sink); });
}

KernelTime Profiler::write(const Buffer& b) {
  const size_t n = b.bytes() / sizeof(uint32_t);
  uint32_t* out = static_cast<uint32_t*>(b.dev());
  return p_->timeKernel([=] { gpu::writeKernel<<<linearBlocks(n), kLinearBlock>>>(out, n, 1u); });
}

void Profiler::prepare(int W, int H) {
  Impl& s = *p_;
  const size_t px = static_cast<size_t>(W) * H;
  if (px > s.capacity) {
    s.freeImages();
    TRACE_CUDA_CHECK(cudaMalloc(&s.dTmp, px * sizeof(float)));
    for (size_t i = 0; i < s.radius.size(); ++i) TRACE_CUDA_CHECK(cudaMalloc(&s.dMean[i], px * sizeof(float)));
    s.capacity = px;
  }
  if (gpu::g_tapsOwner != &s) {  // shared with SgwGpu, which reloads its own taps when needed
    TRACE_CUDA_CHECK(cudaMemcpyToSymbol(gpu::c_taps, s.packed.data(), s.packed.size() * sizeof(float4)));
    gpu::g_tapsOwner = &s;
  }
  TRACE_CUDA_CHECK(cudaDeviceSynchronize());
}

ContrastTime Profiler::contrast(const Buffer& in, const Buffer& out, int W, int H) {
  Impl& s = *p_;
  const size_t px = static_cast<size_t>(W) * H;
  if (px > s.capacity || gpu::g_tapsOwner != &s) throw std::logic_error("Profiler: call prepare() first");
  if (in.bytes() < px * sizeof(float) || out.bytes() < px * sizeof(float))
    throw std::invalid_argument("Profiler: buffer too small");
  TRACE_CUDA_CHECK(cudaDeviceSynchronize());

  // Same launches as SgwGpu::contrast, with events between them.
  const auto t0 = clk::now();
  TRACE_CUDA_CHECK(cudaEventRecord(s.ev[0]));
  const float* src = static_cast<const float*>(in.dev());
  const dim3 blk2(16, 16), grd2((W + 15) / 16, (H + 15) / 16);
  for (size_t i = 0; i < s.radius.size(); ++i) {
    const float* g = s.dGauss + s.gaussOffset[i];
    gpu::blurRows<<<grd2, blk2>>>(src, s.dTmp, g, s.gaussRadius[i], W, H);
    gpu::blurColsOffset<<<grd2, blk2>>>(s.dTmp, s.dMean[i], g, s.gaussRadius[i], W, H, s.meanOffset);
  }
  TRACE_CUDA_CHECK(cudaEventRecord(s.ev[1]));

  const gpu::SgwArgs a = makeArgs(s, in, out, W, H);
  const dim3 blk(gpu::BX, gpu::BY), grd((W + gpu::BX - 1) / gpu::BX, (H + gpu::BY - 1) / gpu::BY);
  const size_t smem = static_cast<size_t>(gpu::BX + 2 * s.maxR) * (gpu::BY + 2 * s.maxR) * sizeof(float);
  gpu::sgwContrastKernel<<<grd, blk, smem>>>(a);
  TRACE_CUDA_CHECK(cudaGetLastError());
  TRACE_CUDA_CHECK(cudaEventRecord(s.ev[2]));
  TRACE_CUDA_CHECK(cudaDeviceSynchronize());
  const double wall = msSince(t0);
  return {s.between(0, 1), s.between(1, 2), wall};
}

double Profiler::sgwLoadOnly(const Buffer& in, const Buffer& out, int W, int H) {
  Impl& s = *p_;
  if (static_cast<size_t>(W) * H > s.capacity) throw std::logic_error("Profiler: call prepare() first");
  const gpu::SgwArgs a = makeArgs(s, in, out, W, H);
  const dim3 blk(gpu::BX, gpu::BY), grd((W + gpu::BX - 1) / gpu::BX, (H + gpu::BY - 1) / gpu::BY);
  const size_t smem = static_cast<size_t>(gpu::BX + 2 * s.maxR) * (gpu::BY + 2 * s.maxR) * sizeof(float);
  return s.timeKernel([&] { gpu::sgwLoadOnlyKernel<<<grd, blk, smem>>>(a); }).gpuMs;
}

}  // namespace prof
}  // namespace trace
