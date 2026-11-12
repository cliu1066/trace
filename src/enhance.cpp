#include "enhance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include <opencv2/photo.hpp>

#include "common.hpp"

namespace trace {

// ---- FixedClahe ---------------------------------------------------------- //
FixedClahe::FixedClahe(double clipLimit, int tileGrid) : clip_(clipLimit), tile_(tileGrid) {
  clahe_ = cv::createCLAHE(clip_, cv::Size(tile_, tile_));
}

void FixedClahe::setParams(double clipLimit, int tileGrid) {
  clip_ = clipLimit;
  tile_ = tileGrid;
  clahe_->setClipLimit(clip_);
  clahe_->setTilesGridSize(cv::Size(tile_, tile_));
}

std::string FixedClahe::name() const {
  std::ostringstream s;
  s << "clahe(" << clip_ << "," << tile_ << ")";
  return s.str();
}

void FixedClahe::apply(const cv::Mat& src, cv::Mat& dst) { clahe_->apply(src, dst); }

// ---- AGCWD --------------------------------------------------------------- //
void Agcwd::apply(const cv::Mat& src, cv::Mat& dst) {
  CV_Assert(src.type() == CV_8UC1);
  bool inv = invert_ == Invert::Always || (invert_ == Invert::Auto && cv::mean(src)[0] > 127.0);
  cv::Mat x = inv ? cv::Mat(255 - src) : src;

  std::array<double, 256> pdf{};
  for (int y = 0; y < x.rows; ++y) {
    const uchar* p = x.ptr<uchar>(y);
    for (int i = 0; i < x.cols; ++i) pdf[p[i]] += 1.0;
  }
  for (double& v : pdf) v /= static_cast<double>(x.total());
  const double pmin = *std::min_element(pdf.begin(), pdf.end());
  const double pmax = *std::max_element(pdf.begin(), pdf.end());

  std::array<double, 256> pdfw{};
  double sum = 0;
  for (int i = 0; i < 256; ++i) {
    pdfw[i] = pmax * std::pow((pdf[i] - pmin) / (pmax - pmin + kEps), alpha_);
    sum += pdfw[i];
  }
  cv::Mat lut(1, 256, CV_8U);
  double cdf = 0;
  for (int i = 0; i < 256; ++i) {
    cdf += pdfw[i] / sum;
    lut.at<uchar>(i) = cv::saturate_cast<uchar>(255.0 * std::pow(i / 255.0, 1.0 - cdf));
  }
  cv::LUT(x, lut, dst);
  if (inv) dst = 255 - dst;
}

// ---- Multi-scale retinex ------------------------------------------------- //
namespace {
// Large-sigma Gaussian via downsample -> blur -> upsample.
cv::Mat fastBlur(const cv::Mat& f, double sigma) {
  int s = std::max(1, static_cast<int>(sigma / 8));
  cv::Mat out;
  if (s == 1) {
    cv::GaussianBlur(f, out, cv::Size(0, 0), sigma, 0, cv::BORDER_REFLECT);
    return out;
  }
  cv::Mat small;
  cv::resize(f, small, cv::Size(std::max(1, f.cols / s), std::max(1, f.rows / s)), 0, 0,
             cv::INTER_AREA);
  cv::GaussianBlur(small, small, cv::Size(0, 0), sigma / s, 0, cv::BORDER_REFLECT);
  cv::resize(small, out, f.size(), 0, 0, cv::INTER_LINEAR);
  return out;
}

double percentile(const cv::Mat& f, double pct) {
  std::vector<float> v(f.begin<float>(), f.end<float>());
  size_t k = static_cast<size_t>(std::clamp(pct / 100.0, 0.0, 1.0) * (v.size() - 1));
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
  return v[k];
}
}  // namespace

void MultiScaleRetinex::apply(const cv::Mat& src, cv::Mat& dst) {
  cv::Mat f = toGrayF(src) + 1.0 / 255.0, logf, R = cv::Mat::zeros(src.size(), CV_32F), lb;
  cv::log(f, logf);
  for (double s : sigmas_) {
    cv::log(fastBlur(f, s), lb);
    R += logf - lb;
  }
  R /= static_cast<double>(sigmas_.size());
  const double a = percentile(R, lo_), b = percentile(R, hi_);
  R.convertTo(dst, CV_8U, 255.0 / (b - a + kEps), -255.0 * a / (b - a + kEps));
}

// ---- Pipeline ------------------------------------------------------------ //
Pipeline::Pipeline(std::vector<std::unique_ptr<Enhancer>> stages) : stages_(std::move(stages)) {
  if (stages_.empty()) throw std::invalid_argument("Pipeline needs at least one stage");
  for (const auto& s : stages_)
    if (s->needsTarget())
      throw std::invalid_argument("adaptive enhancer '" + s->name() +
                                  "' inside a Pipeline: use AdaptiveClahe's builder instead");
}

std::string Pipeline::name() const {
  std::string n;
  for (const auto& s : stages_) n += (n.empty() ? "" : "+") + s->name();
  return n;
}

void Pipeline::apply(const cv::Mat& src, cv::Mat& dst) {
  src.copyTo(tmp_);
  for (auto& s : stages_) {
    s->apply(tmp_, dst);
    dst.copyTo(tmp_);
  }
}

// ---- RoiEnhancer --------------------------------------------------------- //
cv::Mat RoiEnhancer::process(const cv::Mat& frame, const cv::Rect& boxIn) {
  cv::Mat g = toGray8(frame);
  cv::Mat out = g.clone();
  const cv::Rect box = clipRect(boxIn, g.size());
  if (box.empty()) return out;

  const cv::Rect work = clipRect(expandRect(box, feather_ + context_), g.size());
  cv::Mat crop = g(work).clone(), enh;
  e_.apply(crop, enh);

  const cv::Rect blend = clipRect(expandRect(box, feather_), g.size());

  if (blend_ == Blend::Seamless) {
    // Local window with a 2 px margin around the cloned region; seamlessClone
    // needs the region strictly inside the window.
    const cv::Rect win = clipRect(expandRect(blend, 2), g.size());
    if (blend.x - win.x >= 1 && blend.y - win.y >= 1 && win.br().x - blend.br().x >= 1 &&
        win.br().y - blend.br().y >= 1) {
      cv::Mat src = g(win).clone();
      enh(blend - work.tl()).copyTo(src(blend - win.tl()));
      cv::Mat mask = cv::Mat::zeros(win.size(), CV_8U);
      mask(blend - win.tl()).setTo(255);
      cv::Mat s3, d3, o3;
      cv::cvtColor(src, s3, cv::COLOR_GRAY2BGR);
      cv::cvtColor(g(win), d3, cv::COLOR_GRAY2BGR);
      const cv::Rect m = blend - win.tl();
      cv::seamlessClone(s3, d3, mask, cv::Point(m.x + m.width / 2, m.y + m.height / 2), o3,
                        cv::NORMAL_CLONE);
      cv::Mat o1;
      cv::cvtColor(o3, o1, cv::COLOR_BGR2GRAY);
      o1.copyTo(out(win));
      return out;
    }
    // box touches the frame edge: fall through to feathering
  }

  for (int y = blend.y; y < blend.y + blend.height; ++y) {
    const uchar* pe = enh.ptr<uchar>(y - work.y);
    const uchar* po = g.ptr<uchar>(y);
    uchar* pd = out.ptr<uchar>(y);
    const int dy = std::max({box.y - y, 0, y - (box.y + box.height - 1)});
    for (int x = blend.x; x < blend.x + blend.width; ++x) {
      const int dx = std::max({box.x - x, 0, x - (box.x + box.width - 1)});
      double w;
      if (dx == 0 && dy == 0)
        w = 1.0;
      else if (blend_ == Blend::Hard || feather_ <= 0)
        w = 0.0;
      else
        w = std::max(0.0, 1.0 - std::sqrt(double(dx * dx + dy * dy)) / (feather_ + 1));
      pd[x] = cv::saturate_cast<uchar>(w * pe[x - work.x] + (1.0 - w) * po[x]);
    }
  }
  return out;
}

}  // namespace trace
