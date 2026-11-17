#pragma once
// Plain C++ interface to the CUDA contrast-map kernels (no CUDA or OpenCV types), so the rest
// of the project never needs nvcc-compatible headers.
#include <memory>
#include <vector>

namespace trace {
namespace gpu {

class SgwGpu {
 public:
  // Tables as produced by buildSgwTables() (see sgw_tables.hpp).
  SgwGpu(std::vector<int> radius, std::vector<std::vector<float>> taps4, std::vector<int> gaussRadius,
         std::vector<std::vector<float>> gauss, float meanOffset);
  ~SgwGpu();
  SgwGpu(const SgwGpu&) = delete;
  SgwGpu& operator=(const SgwGpu&) = delete;

  // in/out: width*height floats, row-major, contiguous (host memory). Synchronous.
  // out = max over scales and orientations of |SGW response| / local mean.
  void contrast(const float* in, int width, int height, float* out);

  static bool available();  // at least one CUDA device

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace gpu
}  // namespace trace
