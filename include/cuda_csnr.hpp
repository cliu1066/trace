#pragma once
// ModifiedCSNR with the contrast map computed on the GPU (CUDA). Everything else (region
// masks, top-quantile edge statistics, score curve) is inherited from ModifiedCSNR, so the
// value and score keep exactly the same meaning; only the 8 Gabor filters and the local
// means move to the GPU. Build with -DTRACE_CUDA=ON (default when nvcc is found).
//
//   trace::ModifiedCSNRCuda metric;        // throws std::runtime_error if CUDA fails
//   auto r = metric.compute(frame, box);   // same call as ModifiedCSNR
#include <memory>

#include "visibility.hpp"

namespace trace {

namespace gpu {
class SgwGpu;
}

class ModifiedCSNRCuda : public ModifiedCSNR {
 public:
  explicit ModifiedCSNRCuda(SgwParams p = {}, RegionParams r = {});
  ~ModifiedCSNRCuda() override;

  cv::Mat contrastMap(const cv::Mat& grayF) const override;

  static bool available();  // a CUDA device is present

 private:
  std::unique_ptr<gpu::SgwGpu> gpu_;
};

}  // namespace trace
