#include "cuda_csnr.hpp"

#include <stdexcept>

#include "cuda_csnr_gpu.hpp"
#include "sgw_tables.hpp"

namespace trace {

ModifiedCSNRCuda::ModifiedCSNRCuda(SgwParams p, RegionParams r) : ModifiedCSNR(std::move(p), r) {
  // The GPU kernel filters every scale at full resolution with the 2-D taps. quantize and
  // maxBoxShort work as on the CPU, and `separable` gives identical results (it is ignored here).
  // `pyramid` would silently be ignored, so it is refused.
  if (p_.pyramid) throw std::invalid_argument("ModifiedCSNRCuda: pyramid option is CPU-only");
  std::vector<cv::Mat> kernels;
  std::vector<double> sds;
  for (const Kernel& k : bank_) {
    kernels.push_back(k.k);
    sds.push_back(k.sd);
  }
  const SgwTables t = buildSgwTables(kernels, sds, p_.orientations, p_.lumFloor);
  gpu_ = std::make_unique<gpu::SgwGpu>(t.radius, t.taps, t.gaussRadius, t.gauss, t.meanOffset);
}

ModifiedCSNRCuda::~ModifiedCSNRCuda() = default;

bool ModifiedCSNRCuda::available() { return gpu::SgwGpu::available(); }

cv::Mat ModifiedCSNRCuda::contrastMap(const cv::Mat& grayF) const {
  CV_Assert(grayF.type() == CV_32FC1);
  const cv::Mat in = grayF.isContinuous() ? grayF : grayF.clone();
  cv::Mat out(in.size(), CV_32F);
  gpu_->contrast(in.ptr<float>(), in.cols, in.rows, out.ptr<float>());
  return out;
}

}  // namespace trace
