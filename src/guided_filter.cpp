#include <cmath>
#include <sstream>

#include "common.hpp"
#include "enhance.hpp"

namespace trace {

namespace {
cv::Mat boxMean(const cv::Mat& x, int r) {
  cv::Mat m;
  cv::boxFilter(x, m, CV_32F, cv::Size(2 * r + 1, 2 * r + 1), cv::Point(-1, -1), true,
                cv::BORDER_REFLECT);
  return m;
}
}  // namespace

cv::Mat guidedFilterSelf(const cv::Mat& I, GuidedMode mode, int r, double lambda) {
  CV_Assert(I.type() == CV_32FC1);
  if (lambda <= 0) {
    double s = noiseSigma(I);
    lambda = std::max(9.0 * s * s, 1e-5);
  }
  const double eps = 1e-6;  // (0.001 * dynamic range)^2, range = 1

  // 3x3 statistics drive the edge-aware weight Gamma(p)
  cv::Mat m1 = boxMean(I, 1);
  cv::Mat var1 = cv::max(boxMean(I.mul(I), 1) - m1.mul(m1), 0.0);
  // r x r statistics drive the filter itself
  cv::Mat mu = boxMean(I, r);
  cv::Mat var = cv::max(boxMean(I.mul(I), r) - mu.mul(mu), 0.0);

  cv::Mat a;
  if (mode == GuidedMode::WGIF) {
    cv::Mat w = var1 + eps, inv;
    cv::divide(1.0, w, inv);
    cv::Mat gamma = w * cv::mean(inv)[0];          // Gamma(p)
    cv::Mat denom = var + lambda / gamma;          // var + lambda / Gamma
    cv::divide(var, denom, a);
  } else {
    cv::Mat s1, sr, chi;
    cv::sqrt(var1, s1);
    cv::sqrt(var, sr);
    chi = s1.mul(sr);                              // chi(p) = sigma_1 * sigma_r
    cv::Mat w = chi + eps, inv;
    cv::divide(1.0, w, inv);
    cv::Mat gamma = w * cv::mean(inv)[0];          // Gamma(p)
    double muChi = cv::mean(chi)[0], minChi;
    cv::minMaxLoc(chi, &minChi);
    double eta = 4.0 / std::max(muChi - minChi, 1e-12);
    cv::Mat e, g;                                  // edge-preserving term gamma_p in (0,1)
    cv::exp(-eta * (chi - muChi), e);
    cv::divide(1.0, 1.0 + e, g);
    cv::Mat lg;
    cv::divide(lambda, gamma, lg);                 // lambda / Gamma
    cv::divide(var + lg.mul(g), var + lg, a);
  }
  cv::Mat b = mu - a.mul(mu);
  return boxMean(a, r).mul(I) + boxMean(b, r);
}

std::string GuidedFilterEnhancer::name() const {
  std::ostringstream s;
  s << (p_.mode == GuidedMode::WGIF ? "wgif" : "gdgif");
  if (base_) s << "[" << base_->name() << "]";
  if (p_.detailGain != 1.0) s << "x" << p_.detailGain;
  return s.str();
}

void GuidedFilterEnhancer::apply(const cv::Mat& src, cv::Mat& dst) {
  cv::Mat I = toGrayF(src);
  cv::Mat base = guidedFilterSelf(I, p_.mode, p_.radius, p_.lambda);
  cv::Mat detail = I - base;
  cv::Mat baseOut;
  if (base_) {
    cv::Mat b8, e8;
    base.convertTo(b8, CV_8U, 255.0);
    base_->apply(b8, e8);
    e8.convertTo(baseOut, CV_32F, 1.0 / 255.0);
  } else {
    baseOut = base;
  }
  cv::Mat out = baseOut + p_.detailGain * detail;
  out.convertTo(dst, CV_8U, 255.0);
}

}  // namespace trace
