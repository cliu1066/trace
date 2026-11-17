#pragma once
// Host-side lookup tables for the GPU contrast map. No CUDA in here, so the maths can be
// checked on the CPU. Everything is derived from the CPU ModifiedCSNR kernel bank so both
// backends use the same filters.
//
// Per scale s (one Gabor envelope size, `orientations` = 4 kernels):
//   radius[s]       kernel radius r; each kernel is (2r+1) x (2r+1)
//   taps[s]         (2r+1)^2 entries, 4 floats each: the 4 orientations of one tap together
//                   (index = ((ty * n) + tx) * 4 + orientation), so the GPU reads one float4
//   gaussRadius[s]  radius of the Gaussian that gives the local mean (sigma = 2 * envelope s.d.)
//   gauss[s]        2 * gaussRadius + 1 normalised weights (cv::getGaussianKernel, same size
//                   rule as cv::GaussianBlur on a float image: round(8 sigma + 1) | 1)
//   meanOffset      kEps + lumFloor, added to every local mean before dividing
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "common.hpp"

namespace trace {

struct SgwTables {
  int nScales = 0;
  std::vector<int> radius;
  std::vector<std::vector<float>> taps;
  std::vector<int> gaussRadius;
  std::vector<std::vector<float>> gauss;
  float meanOffset = 0;
};

// kernels: nScales * 4 CV_32F square kernels, grouped by scale (orientation-minor, as in
// ModifiedCSNR::bank_). sds: the envelope s.d. of each of those kernels.
inline SgwTables buildSgwTables(const std::vector<cv::Mat>& kernels, const std::vector<double>& sds,
                                int orientations, double lumFloor) {
  if (orientations != 4) throw std::invalid_argument("GPU contrast map needs exactly 4 orientations");
  if (kernels.empty() || kernels.size() % 4 != 0 || sds.size() != kernels.size())
    throw std::invalid_argument("bad SGW kernel bank");
  SgwTables t;
  t.nScales = static_cast<int>(kernels.size() / 4);
  for (int s = 0; s < t.nScales; ++s) {
    const cv::Mat& k0 = kernels[static_cast<size_t>(s) * 4];
    const int n = k0.rows;
    if (n != k0.cols || n % 2 == 0) throw std::invalid_argument("SGW kernel must be odd and square");
    for (int o = 0; o < 4; ++o) {
      const cv::Mat& k = kernels[static_cast<size_t>(s) * 4 + static_cast<size_t>(o)];
      if (k.type() != CV_32F || k.rows != n || k.cols != n) throw std::invalid_argument("SGW kernel mismatch");
    }
    std::vector<float> taps(static_cast<size_t>(n) * n * 4);
    for (int ty = 0; ty < n; ++ty)
      for (int tx = 0; tx < n; ++tx)
        for (int o = 0; o < 4; ++o)
          taps[(static_cast<size_t>(ty) * n + tx) * 4 + o] =
              kernels[static_cast<size_t>(s) * 4 + static_cast<size_t>(o)].at<float>(ty, tx);
    t.radius.push_back(n / 2);
    t.taps.push_back(std::move(taps));

    const double sigma = 2.0 * sds[static_cast<size_t>(s) * 4];
    const int ks = cvRound(sigma * 8 + 1) | 1;  // cv::GaussianBlur, float image, ksize = 0
    const cv::Mat g = cv::getGaussianKernel(ks, sigma, CV_32F);
    t.gaussRadius.push_back(ks / 2);
    t.gauss.emplace_back(g.begin<float>(), g.end<float>());
  }
  t.meanOffset = static_cast<float>(kEps + lumFloor);
  return t;
}

}  // namespace trace
