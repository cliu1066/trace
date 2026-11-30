#pragma once
// Closed-loop adaptive CLAHE: no search. The clip limit and tile grid are nudged
// by feedback from the post-enhancement visibility score.
//
// One control iteration (one frame):
//   1. enhance the frame with the CURRENT (clip, tile)
//   2. score the enhanced frame (visibility metric on the target box)
//   3. observe(): compare with the best score so far and pick the settings for the NEXT frame
//
// The update rule is a hill climb (perturb and observe):
//   * Clip phase : move log(clip) by `step` in the current direction. Better by at least
//                  `minGain` -> accept and keep going. Not better -> go back to the best
//                  setting and try the other direction; if both directions fail, halve `step`.
//                  When `step` < `stepMin` the clip is settled.
//   * Tile phase : try the neighbouring tile grids (next larger, next smaller). An accepted
//                  one sends the controller back to the clip phase.
//   * Hold       : keep the best setting. If the score later drops by more than `retriggerDrop`
//                  (new scene, new lighting) the search restarts from the current setting.
//
// Guards: a setting whose noise gain exceeds maxNoiseGain or whose clipped-pixel fraction
// exceeds maxSat is penalised in the objective, so the loop never "wins" by saturating the
// image or amplifying noise. Without them the score keeps rising with the clip limit.
//
// Pass-through: CLAHE has no "off" setting (even clip 1.0 changes the image), so a target that is
// already easy to see can only lose. The controller is told the score of the original frame
// (observeOriginal); while the best enhancement found so far does not beat it by minGain,
// bypassing() is true and the original frame should be shown instead. The search keeps running on
// the enhanced frames underneath (they are still scored), so it switches back on as soon as a
// setting helps.
//
// Live use (once per frame):
//   trace::ModifiedCSNR metric;
//   trace::AdaptiveClahe ac(metric);
//   cv::Mat out;
//   trace::Observation o = ac.step(frame, box, out);   // enhance + score + update for next frame
//                                                      // (out = original frame while bypassing())
//
// Still-image use (benchmark): prepare(frame, box) runs `iterations` control iterations on the
// same image and leaves the best setting selected for apply().
#include <string>
#include <vector>

#include "enhance.hpp"
#include "visibility.hpp"

namespace trace {

// Which part of the frame the enhancer is applied to.
//   Frame  : the whole frame (what the display shows; the deployed configuration)
//   Window : the target box plus its background ring, feathered back into the frame
//   Box    : the target box only (scores are not meaningful: the ring is left untouched)
enum class EnhanceRegion { Box, Window, Frame };

struct AdaptiveParams {
  std::vector<int> tiles{2, 4, 6, 8};  // allowed tile grids (n x n), ascending
  double clipInit = 2.0;               // start at the same setting as the fixed-CLAHE baseline
  int tileInit = 8;
  double clipMin = 1.0, clipMax = 32.0;
  double step = 0.35;       // initial move in log(clip); 0.35 = x1.42 per move
  double stepMin = 0.06;    // clip search settles below this step
  double minGain = 0.02;    // objective must improve by this much (CSNR units) to accept a move
  double retriggerDrop = 0.25;  // Hold: restart the search if the objective falls this far
  int iterations = 20;      // prepare(): control iterations on a still image (= frames to converge live)
  double maxNoiseGain = 3.0;    // noise s.d. inside the enhanced box vs original
  double maxSat = 0.01;         // fraction of box pixels at 0 or 255
  int feather = 16, context = 16;  // must match the RoiEnhancer used for output
  EnhanceRegion region = EnhanceRegion::Frame;  // what to enhance; feather/context only matter for Window/Box
  bool allowBypass = true;  // show the original frame while no setting beats it (see pass-through above)
};

// What one iteration measured on the enhanced frame.
struct Observation {
  double value = 0;      // metric raw value (post-enhancement); the controller optimises this
  double score = 0;      // same result on the 0-100 scale
  double noiseGain = 1;  // noise s.d. in the box, enhanced / original
  double satFraction = 0;
  double clip = 0;       // setting that produced this observation
  int tile = 0;
};

class AdaptiveClahe final : public Enhancer {
 public:
  enum class Phase { Clip, Tile, Hold };

  explicit AdaptiveClahe(const VisibilityMetric& metric, AdaptiveParams p = {},
                         std::string label = "adaptive_clahe");

  std::string name() const override { return label_; }
  bool needsTarget() const override { return true; }

  // Live loop: enhance the frame with the current setting, score it, update the setting for
  // the next call. `out` is the full enhanced frame (CV_8UC1).
  Observation step(const cv::Mat& frame, const cv::Rect& box, cv::Mat& out);

  // The three parts of step(), exposed so a pipeline can time them separately:
  //   enhanceFrame(): apply the current setting (per p.region). f8 must be CV_8UC1.
  //   makeObservation(): post-enhancement score + noise/saturation guards for the current setting.
  //   observe(): update clip/tile for the next frame.
  void enhanceFrame(const cv::Mat& f8, const cv::Rect& box, cv::Mat& out);
  Observation makeObservation(const cv::Mat& f8, const cv::Mat& enhanced, const cv::Rect& box) const;

  // Feed an observation measured elsewhere (e.g. by a pipeline that already scores every frame).
  // `o` must come from the setting that is currently applied.
  void observe(const Observation& o);

  // Benchmark helper for a still image: runs p.iterations control iterations, then selects
  // the best setting seen. Call reset() first when the scene is new.
  void prepare(const cv::Mat& frame, const cv::Rect& box) override;
  void apply(const cv::Mat& src, cv::Mat& dst) override;  // uses the current setting

  // Apply the best setting accepted so far (a trial may be pending). For measuring what the
  // controller has settled on; the next observe() continues the search from there.
  void applyBest() { setCurrent(bestClip_, bestTile_); }
  double bestClip() const { return bestClip_; }
  int bestTile() const { return bestTile_; }

  void reset();  // forget everything (new scene); returns to clipInit / tileInit

  // Pass-through. observeOriginal(): the control metric's raw value on the ORIGINAL frame (with
  // the same exclusions), each frame or whenever it is recomputed. bypassing(): show the original
  // frame instead of the enhanced one (no setting found so far beats it by minGain).
  void observeOriginal(double value) {
    origValue_ = value;
    haveOrig_ = true;
  }
  bool bypassing() const { return p_.allowBypass && haveOrig_ && haveBest_ && bestObj_ < origValue_ + p_.minGain; }

  // Other people in the frame, masked out of the target's background ring when scoring.
  // Set per scene (or per frame from a detector); reset() leaves it alone.
  void setExclusions(std::vector<cv::Rect> others) { exclude_ = std::move(others); }

  double clip() const { return clip_; }
  int tile() const { return tile_; }
  Phase phase() const { return phase_; }
  double bestValue() const { return bestObs_.value; }
  double noiseGain() const { return bestObs_.noiseGain; }
  bool feasible() const;             // best setting meets both guards
  int iterations() const { return iters_; }  // control iterations since reset()

 private:
  double objective(const Observation& o) const;
  void setCurrent(double clip, int tile);
  void proposeClip();  // choose the next clip trial (or fall through to the tile phase)
  void proposeTile();  // choose the next tile trial (or fall through to Hold)
  void startClipSearch();

  const VisibilityMetric& metric_;
  AdaptiveParams p_;
  std::string label_;
  FixedClahe clahe_;
  cv::Mat tmp_;  // scratch for measure()
  std::vector<cv::Rect> exclude_;
  double origValue_ = 0;
  bool haveOrig_ = false;

  double clip_, bestClip_;  // clip_/tile_ = applied now, best* = best accepted
  int tile_, bestTile_;
  Phase phase_ = Phase::Clip;
  bool haveBest_ = false;
  double bestObj_ = 0, step_ = 0;
  int dir_ = +1, clipFails_ = 0;  // consecutive rejected clip moves at this step
  int tileTry_ = 0;               // 0: not tried, 1: tried +1, 2: tried both
  Observation bestObs_;
  int iters_ = 0;
};

}  // namespace trace
