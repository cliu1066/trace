#pragma once
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace trace {

class Enhancer {
 public:
  virtual ~Enhancer() = default;
  virtual std::string name() const = 0;

  // src, dst: CV_8UC1. dst may be reallocated.
  virtual void apply(const cv::Mat& src, cv::Mat& dst) = 0;

  // Called with the full frame + target before apply(). Adaptive enhancers tune
  // here; everything else ignores it. Call it once per frame, or every N frames.
  virtual void prepare(const cv::Mat& /*frame*/, const cv::Rect& /*box*/) {}

  // True if prepare() must be called (the enhancer uses the target/background).
  virtual bool needsTarget() const { return false; }
};

class NoEnhance final : public Enhancer {
 public:
  std::string name() const override { return "original"; }
  void apply(const cv::Mat& src, cv::Mat& dst) override { src.copyTo(dst); }
};

class FixedClahe final : public Enhancer {
 public:
  explicit FixedClahe(double clipLimit = 2.0, int tileGrid = 8);
  std::string name() const override;
  void apply(const cv::Mat& src, cv::Mat& dst) override;
  void setParams(double clipLimit, int tileGrid);
  double clipLimit() const { return clip_; }
  int tileGrid() const { return tile_; }

 private:
  double clip_;
  int tile_;
  cv::Ptr<cv::CLAHE> clahe_;  // created once, reused every frame
};

// Huang et al. 2013. AGCWD brightens; with Invert::Auto a bright input
// (mean > 127) is processed as its negative, which darkens instead.
class Agcwd final : public Enhancer {
 public:
  enum class Invert { Never, Always, Auto };
  explicit Agcwd(double alpha = 0.5, Invert invert = Invert::Auto) : alpha_(alpha), invert_(invert) {}
  std::string name() const override { return "agcwd"; }
  void apply(const cv::Mat& src, cv::Mat& dst) override;

 private:
  double alpha_;
  Invert invert_;
};

// Multi-scale retinex: mean over scales of log(I) - log(G_sigma * I), then a
// percentile stretch to 0-255. Default sigmas suit target boxes of ~50-300 px;
// use larger ones (e.g. 15, 80, 250) for full frames.
class MultiScaleRetinex final : public Enhancer {
 public:
  explicit MultiScaleRetinex(std::vector<double> sigmas = {8, 30, 100}, double lowPct = 0.5,
                             double highPct = 99.5)
      : sigmas_(std::move(sigmas)), lo_(lowPct), hi_(highPct) {}
  std::string name() const override { return "msr"; }
  void apply(const cv::Mat& src, cv::Mat& dst) override;

 private:
  std::vector<double> sigmas_;
  double lo_, hi_;
};

// ---- guided filters ------------------------------------------------------ //
enum class GuidedMode {
  WGIF,   // weighted guided image filter (Li et al. 2015)
  GDGIF,  // gradient-domain guided image filter (Kou et al. 2015): WGIF-style edge
          // weighting plus an edge-preserving term
};

// Self-guided filter on a CV_32F [0,1] image. lambda <= 0 -> (3 * noise sigma)^2.
cv::Mat guidedFilterSelf(const cv::Mat& I, GuidedMode mode, int radius, double lambda);

struct GuidedParams {
  GuidedMode mode = GuidedMode::GDGIF;
  int radius = 4;
  double lambda = -1;       // <= 0: auto from the noise level
  double detailGain = 2.0;  // out = base' + detailGain * (I - base)
};

// base = guided filter(I), detail = I - base.
// Without a base stage: detail enhancement, out = base + gain * detail.
// With a base stage (e.g. CLAHE): out = stage(base) + gain * detail, so the
// smooth layer is stretched and the noisy detail layer is not.
class GuidedFilterEnhancer final : public Enhancer {
 public:
  explicit GuidedFilterEnhancer(GuidedParams p = {}, std::unique_ptr<Enhancer> baseStage = nullptr)
      : p_(p), base_(std::move(baseStage)) {}
  std::string name() const override;
  void apply(const cv::Mat& src, cv::Mat& dst) override;

 private:
  GuidedParams p_;
  std::unique_ptr<Enhancer> base_;
};

// ---- composition ----------------------------------------------------------- //
// Runs stages in order. Adaptive enhancers are not allowed inside (they need the
// whole chain to tune); give AdaptiveClahe a builder instead.
class Pipeline final : public Enhancer {
 public:
  explicit Pipeline(std::vector<std::unique_ptr<Enhancer>> stages);
  std::string name() const override;
  void apply(const cv::Mat& src, cv::Mat& dst) override;

 private:
  std::vector<std::unique_ptr<Enhancer>> stages_;
  cv::Mat tmp_;
};

template <class... E>
std::unique_ptr<Pipeline> makePipeline(std::unique_ptr<E>... stages) {
  std::vector<std::unique_ptr<Enhancer>> v;
  (v.push_back(std::move(stages)), ...);
  return std::make_unique<Pipeline>(std::move(v));
}

// ---- region-only enhancement ------------------------------------------------ //
// Enhances a crop of (region + feather + context) and puts it back into the
// frame. Pass metric.analysisRect(...) as the region (see the note at the top).
//
// Blend::Feather (default): alpha blend, weight 1 inside the region, falling to 0
//   at `feather` px outside it. ~0.2 ms. With the analysis window as the region,
//   the blend lies outside everything the metric reads.
// Blend::Seamless: gradient-domain (Poisson) blending, cv::seamlessClone. Keeps
//   the enhanced gradients but forces the region's border to match the original,
//   so no bright/dark rectangle shows. ~100 ms on a 300x400 window: too slow for
//   30 Hz on its own; useful for display experiments.
// Blend::Hard: paste the crop as-is (for comparison only).
//
class RoiEnhancer {
 public:
  enum class Blend { Seamless, Feather, Hard };
  explicit RoiEnhancer(Enhancer& e, int feather = 16, int context = 16, Blend blend = Blend::Feather)
      : e_(e), feather_(feather), context_(context), blend_(blend) {}
  // Returns the full frame (CV_8UC1) with only `region` enhanced.
  cv::Mat process(const cv::Mat& frame, const cv::Rect& region);

 private:
  Enhancer& e_;
  int feather_, context_;
  Blend blend_;
};

}  // namespace trace