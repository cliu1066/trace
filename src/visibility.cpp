#include "visibility.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>

namespace trace {

// ------------------------------------------------------------------------- //
double VisibilityMetric::analysisScale(cv::Size frame, const cv::Rect& box) const {
  const cv::Rect b = clipRect(box, frame);
  double s = 1.0;
  const int S = maxBoxShort(), L = maxBoxLong();
  const int shortSide = std::min(b.width, b.height), longSide = std::max(b.width, b.height);
  if (S > 0 && shortSide > S) s = std::min(s, static_cast<double>(S) / shortSide);
  if (L > 0 && longSide > L) s = std::min(s, static_cast<double>(L) / longSide);
  return s;
}

int VisibilityMetric::framePadding(cv::Size frame, const cv::Rect& box) const {
  const double s = analysisScale(frame, box);
  return static_cast<int>(std::ceil(padding() / s));
}

VisResult VisibilityMetric::compute(const cv::Mat& frame, const cv::Rect& box,
                                    const std::vector<cv::Rect>& exclude) const {
  const double s = analysisScale(frame.size(), box);
  Regions r = makeRegions(frame.size(), box, regions_, framePadding(frame.size(), box), exclude);
  cv::Mat roi;
  if (s < 1.0) {
    // Resize the raw pixels first (cheaper than converting the full window), then the masks
    // to exactly the same size.
    const cv::Size sz(std::max(1, static_cast<int>(std::lround(r.roi.width * s))),
                      std::max(1, static_cast<int>(std::lround(r.roi.height * s))));
    cv::Mat small;
    cv::resize(frame(r.roi), small, sz, 0, 0, cv::INTER_AREA);
    roi = toGrayF(small);
    cv::resize(r.target, r.target, sz, 0, 0, cv::INTER_NEAREST);
    cv::resize(r.background, r.background, sz, 0, 0, cv::INTER_NEAREST);
  } else {
    roi = toGrayF(frame(r.roi));  // convert only the pixels we need
  }
  VisResult res = evaluate(roi, r);
  res.score = toScore(res.value);
  return res;
}

// ---- histogram separability ----------------------------------------------- //
VisResult HistSeparability::evaluate(const cv::Mat& roi, const Regions& r) const {
  const int channels[] = {0};
  const int histSize[] = {bins_};
  const float range[] = {0.f, 1.0001f};
  const float* ranges[] = {range};
  cv::Mat ht, hb;
  cv::calcHist(&roi, 1, channels, r.target, ht, 1, histSize, ranges);
  cv::calcHist(&roi, 1, channels, r.background, hb, 1, histSize, ranges);
  VisResult res;
  res.targetStat = cv::mean(roi, r.target)[0];
  res.backgroundStat = cv::mean(roi, r.background)[0];
  // compareHist normalises both histograms itself; result in [0, 1].
  res.value = cv::compareHist(ht, hb, cv::HISTCMP_BHATTACHARYYA);
  return res;
}

// ---- modified CSNR ------------------------------------------------------- //
namespace {

// Odd (imaginary) Gabor kernel, scaled so an ideal unit step gives 1. With `quantize` the taps
// are first rounded to `levels` levels per sign (Yao et al.). respOut: the unit-step response
// of the unscaled taps (used to normalise the separable passes the same way).
cv::Mat sgwKernel(double omega, double theta, double sigma, int levels, bool quantize, double& sdOut,
                  double* gmaxOut = nullptr, double* respOut = nullptr) {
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
    double q = quantize ? std::nearbyint(levels * g.at<double>(i) / gmax) : g.at<double>(i);
    g.at<double>(i) = q;
    double uu = u.at<double>(i);
    resp += q * (std::abs(uu) < 1e-9 ? 0.5 : (uu > 0 ? 1.0 : 0.0));
  }
  cv::Mat k;
  g.convertTo(k, CV_32F, 1.0 / resp);
  sdOut = sd;
  if (gmaxOut) *gmaxOut = gmax;
  if (respOut) *respOut = resp;
  return k;
}

// 1-D factors of the unquantized kernels: envelope e(t) times sin/cos(a t), as a column vector.
cv::Mat factor(int r, double omega, double sigma, double a, int kind /*0 env, 1 sin, 2 cos*/, double scale) {
  cv::Mat v(2 * r + 1, 1, CV_32F);
  for (int t = -r; t <= r; ++t) {
    double e = std::exp(-(omega * omega) * t * t / (2 * sigma * sigma));
    double w = kind == 1 ? std::sin(a * t) : kind == 2 ? std::cos(a * t) : 1.0;
    v.at<float>(t + r) = static_cast<float>(scale * e * w);
  }
  return v;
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

// Builds pyramid levels on demand (level 0 = the input).
struct Pyramid {
  std::vector<cv::Mat> lv;
  explicit Pyramid(const cv::Mat& img) { lv.push_back(img); }
  const cv::Mat& at(int l) {
    while (static_cast<int>(lv.size()) <= l) {
      cv::Mat d;
      cv::pyrDown(lv.back(), d, cv::Size(), cv::BORDER_REFLECT);
      lv.push_back(d);
    }
    return lv[static_cast<size_t>(l)];
  }
};

// Upsample a level-l map back to `size` and fold it into `out` with max.
void maxInto(cv::Mat& out, const cv::Mat& local, int level) {
  if (level == 0) {
    cv::max(out, local, out);
    return;
  }
  cv::Mat up;
  cv::resize(local, up, out.size(), 0, 0, cv::INTER_LINEAR);
  cv::max(out, up, out);
}

}  // namespace

ModifiedCSNR::ModifiedCSNR(SgwParams p, RegionParams r) : VisibilityMetric(r), p_(std::move(p)) {
  const bool sepOk = p_.separable && !p_.quantize && p_.orientations == 4;
  for (double w : p_.omegas) {
    double resp[4] = {1, 1, 1, 1};
    for (int k = 0; k < p_.orientations; ++k) {
      Kernel ker;
      double rs = 1;
      ker.k = sgwKernel(w, k * kPi / p_.orientations, p_.sigma, p_.levels, p_.quantize, ker.sd, nullptr, &rs);
      if (k < 4) resp[k] = rs;
      bank_.push_back(ker);
    }
    if (sepOk) {
      const int r = static_cast<int>(std::ceil(3 * p_.sigma / w));
      const double a = w / std::sqrt(2.0);
      SepScale s;
      s.x0 = factor(r, w, p_.sigma, w, 1, 1.0 / resp[0]);
      s.gy = factor(r, w, p_.sigma, 0, 0, 1.0);
      s.gx = factor(r, w, p_.sigma, 0, 0, 1.0);
      s.y90 = factor(r, w, p_.sigma, w, 1, 1.0 / resp[2]);
      s.sx = factor(r, w, p_.sigma, a, 1, 1.0);
      s.cy = factor(r, w, p_.sigma, a, 2, 1.0);
      s.cx = factor(r, w, p_.sigma, a, 2, 1.0);
      s.sy = factor(r, w, p_.sigma, a, 1, 1.0);
      s.n45 = 1.0 / resp[1];
      s.n135 = 1.0 / resp[3];
      sep_.push_back(s);
    }
  }

  // Pyramid: a scale whose omega is omega0 / 2^L is the finest scale applied L levels down.
  const double w0 = p_.omegas.empty() ? 1.0 : p_.omegas.front();
  for (size_t i = 0; i < p_.omegas.size(); ++i) {
    int level = 0;
    if (p_.pyramid && i > 0) {
      const double ratio = w0 / p_.omegas[i];
      const double L = std::log2(ratio);
      if (ratio > 1.5 && std::abs(L - std::round(L)) < 1e-6) level = static_cast<int>(std::lround(L));
    }
    level_.push_back(level);
    src_.push_back(level > 0 ? 0 : i);
  }
  for (size_t i = 0; i < p_.omegas.size(); ++i) {
    const int r = bank_[src_[i] * static_cast<size_t>(p_.orientations)].k.rows / 2;
    radius_ = std::max(radius_, r << level_[i]);
  }
}

std::string ModifiedCSNR::name() const {
  const bool fast = !p_.quantize || p_.separable || p_.pyramid || p_.maxBoxShort > 0 || p_.maxBoxLong > 0;
  return fast ? "modified_csnr_fast" : "modified_csnr";
}

cv::Mat ModifiedCSNR::scaleContrast(const cv::Mat& img, size_t s) const {
  const size_t no = static_cast<size_t>(p_.orientations);
  const double sd = bank_[s * no].sd;
  cv::Mat mean;
  cv::GaussianBlur(img, mean, cv::Size(0, 0), 2 * sd, 0, cv::BORDER_REFLECT);
  mean += kEps + p_.lumFloor;

  cv::Mat best;
  if (s < sep_.size()) {
    const SepScale& k = sep_[s];
    cv::Mat r0, r90, A, B;
    const cv::Point c(-1, -1);
    cv::sepFilter2D(img, r0, CV_32F, k.x0, k.gy, c, 0, cv::BORDER_REFLECT);
    cv::sepFilter2D(img, r90, CV_32F, k.gx, k.y90, c, 0, cv::BORDER_REFLECT);
    cv::sepFilter2D(img, A, CV_32F, k.sx, k.cy, c, 0, cv::BORDER_REFLECT);
    cv::sepFilter2D(img, B, CV_32F, k.cx, k.sy, c, 0, cv::BORDER_REFLECT);
    best.create(img.size(), CV_32F);
    const float n45 = static_cast<float>(k.n45), n135 = static_cast<float>(k.n135);
    for (int y = 0; y < img.rows; ++y) {
      const float *p0 = r0.ptr<float>(y), *p90 = r90.ptr<float>(y), *pa = A.ptr<float>(y), *pb = B.ptr<float>(y);
      const float* pm = mean.ptr<float>(y);
      float* o = best.ptr<float>(y);
      for (int x = 0; x < img.cols; ++x) {
        const float m = std::max(std::max(std::abs(p0[x]), std::abs(p90[x])),
                                 std::max(std::abs((pa[x] + pb[x]) * n45), std::abs((pb[x] - pa[x]) * n135)));
        o[x] = m / pm[x];
      }
    }
    return best;
  }

  cv::Mat resp;
  best = cv::Mat::zeros(img.size(), CV_32F);
  for (size_t o = 0; o < no; ++o) {
    cv::filter2D(img, resp, CV_32F, bank_[s * no + o].k, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
    cv::max(best, cv::abs(resp), best);
  }
  cv::divide(best, mean, best);
  return best;
}

cv::Mat ModifiedCSNR::contrastMap(const cv::Mat& grayF) const {
  cv::Mat out = cv::Mat::zeros(grayF.size(), CV_32F);
  Pyramid pyr(grayF);
  for (size_t i = 0; i < p_.omegas.size(); ++i) maxInto(out, scaleContrast(pyr.at(level_[i]), src_[i]), level_[i]);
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

// ---- gradient CSNR -------------------------------------------------------- //
GradientCSNR::GradientCSNR(int levels, double meanSigma, SgwParams p, RegionParams r)
    : ModifiedCSNR(std::move(p), r), levels_(std::max(1, levels)), meanSigma_(meanSigma) {}

int GradientCSNR::padding() const {
  return static_cast<int>(std::ceil(3 * meanSigma_)) << (levels_ - 1);
}

cv::Mat GradientCSNR::contrastMap(const cv::Mat& grayF) const {
  cv::Mat out = cv::Mat::zeros(grayF.size(), CV_32F), gx, gy, mag, mean;
  Pyramid pyr(grayF);
  for (int l = 0; l < levels_; ++l) {
    const cv::Mat& img = pyr.at(l);
    // Scharr ([3 10 3] smoothing) gives 16 for a unit step: scale to 1.
    cv::Scharr(img, gx, CV_32F, 1, 0, 1.0 / 16, 0, cv::BORDER_REFLECT);
    cv::Scharr(img, gy, CV_32F, 0, 1, 1.0 / 16, 0, cv::BORDER_REFLECT);
    cv::magnitude(gx, gy, mag);
    cv::GaussianBlur(img, mean, cv::Size(0, 0), meanSigma_, 0, cv::BORDER_REFLECT);
    mean += kEps + p_.lumFloor;
    cv::divide(mag, mean, mag);
    maxInto(out, mag, l);
  }
  return out;
}

// ---- band-limited (DoG) CSNR --------------------------------------------- //
DogCSNR::DogCSNR(std::vector<double> sigmas, SgwParams p, RegionParams r)
    : ModifiedCSNR(std::move(p), r), sigmas_(std::move(sigmas)) {
  // Unit-step gain of each band, measured on a 1-row step 0 -> 1.
  for (double s : sigmas_) {
    const int n = static_cast<int>(std::ceil(40 * s)) * 2;
    cv::Mat step = cv::Mat::zeros(1, n, CV_32F);
    step.colRange(n / 2, n).setTo(1.0f);
    cv::Mat a, b;
    cv::GaussianBlur(step, a, cv::Size(0, 0), s, 0, cv::BORDER_REFLECT);
    cv::GaussianBlur(step, b, cv::Size(0, 0), 2 * s, 0, cv::BORDER_REFLECT);
    double mx = 0;
    cv::minMaxLoc(cv::abs(a - b), nullptr, &mx);
    gain_.push_back(mx > 0 ? 1.0 / mx : 1.0);
  }
}

int DogCSNR::padding() const {
  const double m = sigmas_.empty() ? 1.0 : *std::max_element(sigmas_.begin(), sigmas_.end());
  return static_cast<int>(std::ceil(3 * 4 * m));
}

cv::Mat DogCSNR::contrastMap(const cv::Mat& grayF) const {
  cv::Mat out = cv::Mat::zeros(grayF.size(), CV_32F), a, b, mean;
  for (size_t i = 0; i < sigmas_.size(); ++i) {
    const double s = sigmas_[i];
    cv::GaussianBlur(grayF, a, cv::Size(0, 0), s, 0, cv::BORDER_REFLECT);
    cv::GaussianBlur(grayF, b, cv::Size(0, 0), 2 * s, 0, cv::BORDER_REFLECT);
    cv::GaussianBlur(grayF, mean, cv::Size(0, 0), 4 * s, 0, cv::BORDER_REFLECT);
    mean += kEps + p_.lumFloor;
    a = cv::abs(a - b) * gain_[i];
    cv::divide(a, mean, a);
    cv::max(out, a, out);
  }
  return out;
}

}  // namespace trace
