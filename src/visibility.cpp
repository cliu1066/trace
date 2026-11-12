#include "visibility.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>

namespace trace {

// ------------------------------------------------------------------------- //
VisResult VisibilityMetric::compute(const cv::Mat& frame, const cv::Rect& box) const {
  Regions r = makeRegions(frame.size(), box, regions_, padding());
  cv::Mat roi = toGrayF(frame(r.roi));  // convert only the pixels we need
  VisResult res = evaluate(roi, r);
  res.score = toScore(res.value);
  return res;
}

// ---- simple luminance metrics ------------------------------------------- //
VisResult WeberContrast::evaluate(const cv::Mat& roi, const Regions& r) const {
  VisResult res;
  res.targetStat = cv::mean(roi, r.target)[0];
  res.backgroundStat = cv::mean(roi, r.background)[0];
  res.value = std::abs(res.targetStat - res.backgroundStat) / (res.backgroundStat + kEps);
  return res;
}

VisResult MichelsonContrast::evaluate(const cv::Mat& roi, const Regions& r) const {
  VisResult res;
  res.targetStat = cv::mean(roi, r.target)[0];
  res.backgroundStat = cv::mean(roi, r.background)[0];
  res.value = std::abs(res.targetStat - res.backgroundStat) /
              (res.targetStat + res.backgroundStat + kEps);
  return res;
}

VisResult RmsContrast::evaluate(const cv::Mat& roi, const Regions& r) const {
  VisResult res;
  res.backgroundStat = cv::mean(roi, r.background)[0];
  cv::Mat d = roi - res.backgroundStat;
  cv::Mat d2 = d.mul(d);
  res.targetStat = std::sqrt(cv::mean(d2, r.target)[0]);  // RMS deviation from mean_B
  res.value = res.targetStat / (res.backgroundStat + kEps);
  return res;
}

// ---- modified CSNR ------------------------------------------------------- //
namespace {

// Quantized odd (imaginary) Gabor kernel, scaled so an ideal unit step gives 1.
cv::Mat sgwKernel(double omega, double theta, double sigma, int levels, double& sdOut) {
  const double sd = sigma / omega;
  const int r = static_cast<int>(std::ceil(3 * sd));
  const int n = 2 * r + 1;
  cv::Mat g(n, n, CV_64F), u(n, n, CV_64F);
  double gmax = 0;
  for (int y = -r; y <= r; ++y)
    for (int x = -r; x <= r; ++x) {
      double uu = x * std::cos(theta) + y * std::sin(theta);
      double v = std::exp(-(omega * omega) * (x * x + y * y) / (2 * sigma * sigma)) *
                 std::sin(omega * uu);
      g.at<double>(y + r, x + r) = v;
      u.at<double>(y + r, x + r) = uu;
      gmax = std::max(gmax, std::abs(v));
    }
  double resp = 0;
  for (int i = 0; i < n * n; ++i) {
    double q = std::nearbyint(levels * g.at<double>(i) / gmax);
    g.at<double>(i) = q;
    double uu = u.at<double>(i);
    resp += q * (std::abs(uu) < 1e-9 ? 0.5 : (uu > 0 ? 1.0 : 0.0));
  }
  cv::Mat k;
  g.convertTo(k, CV_32F, 1.0 / resp);
  sdOut = sd;
  return k;
}

// Mean of the largest q-fraction of the masked values.
double tailMean(const cv::Mat& values, const cv::Mat& mask, double q) {
  std::vector<float> v;
  v.reserve(static_cast<size_t>(cv::countNonZero(mask)));
  for (int y = 0; y < values.rows; ++y) {
    const float* pv = values.ptr<float>(y);
    const uchar* pm = mask.ptr<uchar>(y);
    for (int x = 0; x < values.cols; ++x)
      if (pm[x]) v.push_back(pv[x]);
  }
  if (v.empty()) return 0.0;
  size_t n = std::max<size_t>(1, static_cast<size_t>(std::lround(q * v.size())));
  auto first = v.end() - static_cast<std::ptrdiff_t>(n);
  std::nth_element(v.begin(), first, v.end());
  double s = 0;
  for (auto it = first; it != v.end(); ++it) s += *it;
  return s / static_cast<double>(n);
}

}  // namespace

ModifiedCSNR::ModifiedCSNR(SgwParams p, RegionParams r) : VisibilityMetric(r), p_(std::move(p)) {
  for (double w : p_.omegas)
    for (int k = 0; k < p_.orientations; ++k) {
      Kernel ker;
      ker.k = sgwKernel(w, k * kPi / p_.orientations, p_.sigma, p_.levels, ker.sd);
      radius_ = std::max(radius_, ker.k.rows / 2);
      bank_.push_back(ker);
    }
}

cv::Mat ModifiedCSNR::contrastMap(const cv::Mat& grayF) const {
  cv::Mat out = cv::Mat::zeros(grayF.size(), CV_32F), resp, local;
  std::map<double, cv::Mat> means;  // local mean per envelope size
  for (const auto& ker : bank_) {
    auto it = means.find(ker.sd);
    if (it == means.end()) {
      cv::Mat m;
      cv::GaussianBlur(grayF, m, cv::Size(0, 0), 2 * ker.sd, 0, cv::BORDER_REFLECT);
      m += kEps + p_.lumFloor;
      it = means.emplace(ker.sd, m).first;
    }
    cv::filter2D(grayF, resp, CV_32F, ker.k, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
    cv::divide(cv::abs(resp), it->second, local);
    cv::max(out, local, out);
  }
  return out;
}

VisResult ModifiedCSNR::evaluate(const cv::Mat& roi, const Regions& r) const {
  cv::Mat c = contrastMap(roi);
  VisResult res;
  res.targetStat = tailMean(c, r.target, p_.q);
  res.backgroundStat = tailMean(c, r.background, p_.q);
  cv::Scalar mean, sd;
  cv::meanStdDev(c, mean, sd, r.background);
  res.backgroundSpread = sd[0];
  res.value = (res.targetStat - res.backgroundStat) /
              std::sqrt(sd[0] * sd[0] + p_.cObs * p_.cObs + kEps * kEps);
  return res;
}

double ModifiedCSNR::toScore(double v) const {
  return 100.0 / (1.0 + std::exp(-(v - p_.d0) / p_.slope));
}

}  // namespace trace
