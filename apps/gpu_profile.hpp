#pragma once
// Plain C++ interface between gpu_profile.cpp (host code, OpenCV) and gpu_profile_kernels.cu
// (CUDA). No CUDA or OpenCV types here, like cuda_csnr_gpu.hpp.
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace trace {
namespace prof {

// How a frame is shared between the CPU and the GPU.
enum class Mem {
  Pageable,  // malloc + separate device buffer, cudaMemcpy both ways (what SgwGpu::contrast does)
  Pinned,    // cudaHostAlloc + separate device buffer, cudaMemcpy both ways
  Mapped,    // cudaHostAllocMapped: the GPU uses the CPU's buffer directly, no copy ("zero-copy")
  Managed    // cudaMallocManaged: one pointer for both, the driver keeps caches coherent
};
constexpr Mem kAllMem[] = {Mem::Pageable, Mem::Pinned, Mem::Mapped, Mem::Managed};
const char* memName(Mem m);

struct DeviceInfo {
  std::string name;
  int cudaVersion = 0;  // runtime, e.g. 12060
  bool integrated = false, canMapHost = false, managed = false, concurrentManaged = false;
};

// A buffer the CPU writes/reads at host() and kernels use at dev(). For Pageable and Pinned these
// are two allocations (copies() is true); for Mapped and Managed they are the same memory.
class Buffer {
 public:
  Buffer(Mem kind, size_t bytes);
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* host() const { return host_; }
  void* dev() const { return dev_; }
  size_t bytes() const { return bytes_; }
  bool copies() const { return kind_ == Mem::Pageable || kind_ == Mem::Pinned; }

 private:
  void release();
  Mem kind_;
  size_t bytes_;
  void *host_ = nullptr, *dev_ = nullptr;
};

// gpuMs : time on the GPU itself (CUDA events around the kernel).
// wallMs: CPU time from the launch until the GPU is idle again. wallMs - gpuMs is the launch and
//         synchronisation overhead (including cache maintenance for managed memory).
struct KernelTime {
  double gpuMs = 0, wallMs = 0;
};

struct ContrastTime {
  double blurMs = 0, sgwMs = 0;  // GPU time: local-mean blurs, Gabor kernel
  double wallMs = 0;             // launch of the first kernel until the GPU is idle
};

class Profiler {
 public:
  // Tables as produced by buildSgwTables() (the same ones SgwGpu gets).
  Profiler(std::vector<int> radius, const std::vector<std::vector<float>>& taps4, std::vector<int> gaussRadius,
           const std::vector<std::vector<float>>& gauss, float meanOffset);
  ~Profiler();
  Profiler(const Profiler&) = delete;
  Profiler& operator=(const Profiler&) = delete;

  static bool available();
  static DeviceInfo info();

  // Blocking copies between the two halves of a Buffer; they return once the data has arrived.
  // No-ops when the buffer does not need copies.
  void upload(const Buffer& b);
  void download(const Buffer& b);

  // ---- memory access, one 32-bit word per thread ----
  KernelTime read(const Buffer& b);   // every word is loaded, nothing is stored
  KernelTime write(const Buffer& b);  // every word is stored
  KernelTime empty();                 // a kernel that does nothing: pure launch + sync cost

  // ---- the production contrast-map kernels (included from src/cuda_csnr_kernels.cu) ----
  // Call once per window size before timing: allocates scratch memory and loads the filter taps.
  void prepare(int width, int height);
  // in/out: width * height floats. The blurred means stay in device memory, as in production.
  ContrastTime contrast(const Buffer& in, const Buffer& out, int width, int height);
  // The Gabor kernel without its filter maths: same loads into shared memory, same reads of the
  // means, same store. Needs a contrast() call before it (uses its means). Returns GPU time.
  // Its time is the memory-access part; contrast().sgwMs minus it estimates the compute part.
  double sgwLoadOnly(const Buffer& in, const Buffer& out, int width, int height);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace prof
}  // namespace trace
