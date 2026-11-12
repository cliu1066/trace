#pragma once
// CLAHE whose clip limit and tile grid are tuned, per frame or every N frames,
// to maximise a VisibilityMetric for the target box, subject to:
//   noise gain  <= maxNoiseGain  (noise s.d. inside the enhanced box vs original)
//   clipped px  <= maxSat        (fraction of box pixels at 0 or 255)
// Without these limits the score keeps rising with clip limit until the image
// saturates, so the search would always pick the largest clip.
//
// Search (not exhaustive): for each tile size, a coarse log-spaced scan of clip
// limit, then golden-section refinement around the best two (tile, clip) pairs.
// Among feasible settings within `tol` of the best score, the smallest clip wins.
//
// The builder decides what is tuned: by default a plain FixedClahe, but it can
// return any chain that contains CLAHE, e.g. AGCWD -> CLAHE, or a guided-filter
// base layer stretched by CLAHE.
//
// Usage:
//   trace::ModifiedCSNR metric;
//   trace::AdaptiveClahe ac(metric);
//   ac.prepare(frame, box);                       // tune (call every frame or every N frames)
//   cv::Rect win = metric.analysisRect(frame.size(), box);
//   cv::Mat out = trace::RoiEnhancer(ac).process(frame, win);
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "enhance.hpp"
#include "visibility.hpp"

namespace trace {

struct AdaptiveParams {
  std::vector<int> tiles{2, 4, 6, 8};
  double clipMin = 1.0, clipMax = 32.0;
  int nCoarse = 6;  // clip values per tile in the coarse scan
  int nGolden = 5;  // golden-section iterations per refinement
  double tol = 0.05;
  double maxNoiseGain = 3.0;
  double maxSat = 0.01;
  int feather = 16, context = 16;  // must match the RoiEnhancer used for output
  bool enhanceWindow = true;      // enhance box + background ring (false = box only; inflates scores)
  bool warmStart = true;          // after the first tune, search near the last result only
};

class AdaptiveClahe final : public Enhancer {
 public:
  using Builder = std::function<std::unique_ptr<Enhancer>(double clip, int tile)>;
  static std::unique_ptr<Enhancer> plainClahe(double clip, int tile);

  AdaptiveClahe(const VisibilityMetric& metric, AdaptiveParams p = {}, Builder builder = plainClahe,
                std::string label = "adaptive_clahe");

  std::string name() const override { return label_; }
  void prepare(const cv::Mat& frame, const cv::Rect& box) override;  // runs the search
  void apply(const cv::Mat& src, cv::Mat& dst) override;             // uses the tuned setting
  bool needsTarget() const override { return true; }

  void reset() { hasLast_ = false; }  // forget warm-start state (new scene)

  // Results of the last prepare()
  double clip() const { return clip_; }
  int tile() const { return tile_; }
  double bestValue() const { return value_; }
  double noiseGain() const { return gain_; }
  int evaluations() const { return evals_; }
  bool feasible() const { return feasible_; }

 private:
  struct Eval {
    double objective, value, gain, sat;
  };
  Eval evaluate(const cv::Mat& frame8, const cv::Rect& box, double n0, double clip, int tile);

  const VisibilityMetric& metric_;
  AdaptiveParams p_;
  Builder builder_;
  std::string label_;
  std::map<std::pair<long, int>, Eval> cache_;
  std::unique_ptr<Enhancer> best_;
  double clip_ = 2.0, value_ = 0, gain_ = 1;
  int tile_ = 8, evals_ = 0;
  bool feasible_ = true, hasLast_ = false;
};

}  // namespace trace
