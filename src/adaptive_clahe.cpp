#include "adaptive_clahe.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "common.hpp"

namespace trace {

AdaptiveClahe::AdaptiveClahe(const VisibilityMetric& metric, AdaptiveParams p, std::string label)
    : metric_(metric), p_(std::move(p)), label_(std::move(label)), clahe_(p_.clipInit, p_.tileInit) {
  if (std::find(p_.tiles.begin(), p_.tiles.end(), p_.tileInit) == p_.tiles.end()) p_.tiles.push_back(p_.tileInit);
  std::sort(p_.tiles.begin(), p_.tiles.end());
  reset();
}

void AdaptiveClahe::reset() {
  phase_ = Phase::Clip;
  haveBest_ = false;
  haveOrig_ = false;
  step_ = p_.step;
  dir_ = +1;
  clipFails_ = 0;
  tileTry_ = 0;
  bestClip_ = p_.clipInit;
  bestTile_ = p_.tileInit;
  bestObs_ = Observation{};
  bestObj_ = 0;
  iters_ = 0;
  setCurrent(p_.clipInit, p_.tileInit);
}

bool AdaptiveClahe::feasible() const {
  return bestObs_.noiseGain <= p_.maxNoiseGain && bestObs_.satFraction <= p_.maxSat;
}

void AdaptiveClahe::setCurrent(double clip, int tile) {
  clip_ = clip;
  tile_ = tile;
  clahe_.setParams(clip, tile);
}

double AdaptiveClahe::objective(const Observation& o) const {
  return o.value - 10.0 * std::max(0.0, o.noiseGain - p_.maxNoiseGain) -
         100.0 * std::max(0.0, o.satFraction - p_.maxSat);
}

void AdaptiveClahe::enhanceFrame(const cv::Mat& f8, const cv::Rect& box, cv::Mat& out) {
  if (p_.region == EnhanceRegion::Frame) {
    clahe_.apply(f8, out);
    return;
  }
  const cv::Rect region = p_.region == EnhanceRegion::Window ? metric_.analysisRect(f8.size(), box) : box;
  out = RoiEnhancer(clahe_, p_.feather, p_.context).process(f8, region);
}

Observation AdaptiveClahe::makeObservation(const cv::Mat& f8, const cv::Mat& enhanced, const cv::Rect& box) const {
  Observation o;
  o.clip = clip_;
  o.tile = tile_;
  const VisResult r = metric_.compute(enhanced, box, exclude_);
  o.value = r.value;
  o.score = r.score;
  const double n0 = std::max(noiseSigma(f8(box)), 1e-4);
  const cv::Mat ob = enhanced(box);
  o.noiseGain = noiseSigma(ob) / n0;
  o.satFraction = (cv::countNonZero(ob <= 1) + cv::countNonZero(ob >= 254)) / static_cast<double>(ob.total());
  return o;
}

Observation AdaptiveClahe::step(const cv::Mat& frame, const cv::Rect& boxIn, cv::Mat& out) {
  cv::Mat f8 = toGray8(frame);
  const cv::Rect box = clipRect(boxIn, f8.size());
  if (box.width < 3 || box.height < 3) {  // nothing to score: pass the frame through
    out = f8.clone();
    return Observation{};
  }
  if (p_.allowBypass) observeOriginal(metric_.compute(f8, box, exclude_).value);
  enhanceFrame(f8, box, out);
  Observation o = makeObservation(f8, out, box);
  observe(o);
  if (bypassing()) out = f8.clone();  // nothing found beats the original: show it unchanged
  return o;
}

void AdaptiveClahe::prepare(const cv::Mat& frame, const cv::Rect& boxIn) {
  cv::Mat f8 = toGray8(frame);
  const cv::Rect box = clipRect(boxIn, f8.size());
  if (box.width < 3 || box.height < 3) return;
  if (p_.allowBypass) observeOriginal(metric_.compute(f8, box, exclude_).value);
  for (int i = 0; i < p_.iterations; ++i) {
    enhanceFrame(f8, box, tmp_);
    observe(makeObservation(f8, tmp_, box));
  }
  // Budget used up: leave the best setting applied (a trial may still be pending).
  setCurrent(bestClip_, bestTile_);
}

void AdaptiveClahe::apply(const cv::Mat& src, cv::Mat& dst) {
  if (bypassing())
    src.copyTo(dst);
  else
    clahe_.apply(src, dst);
}

// ---- the controller ------------------------------------------------------ //
void AdaptiveClahe::observe(const Observation& o) {
  ++iters_;
  const double obj = objective(o);

  if (!haveBest_) {  // first frame: the starting setting is the reference
    haveBest_ = true;
    bestObj_ = obj;
    bestObs_ = o;
    bestClip_ = clip_;
    bestTile_ = tile_;
    startClipSearch();
    return;
  }

  if (phase_ == Phase::Hold) {
    if (obj > bestObj_) {
      bestObj_ = obj;
      bestObs_ = o;
    } else if (obj < bestObj_ - p_.retriggerDrop) {  // scene changed: search again from here
      bestObj_ = obj;
      bestObs_ = o;
      startClipSearch();
    }
    return;
  }

  if (obj > bestObj_ + p_.minGain) {  // trial beat the best: accept
    bestObj_ = obj;
    bestObs_ = o;
    bestClip_ = clip_;
    bestTile_ = tile_;
    if (phase_ == Phase::Tile) {
      startClipSearch();  // new tile grid: re-tune the clip for it
    } else {
      clipFails_ = 0;
      proposeClip();  // keep going in the same direction
    }
    return;
  }

  setCurrent(bestClip_, bestTile_);  // trial did not help: back to the best setting
  if (phase_ == Phase::Clip) {
    if (++clipFails_ == 1) {
      dir_ = -dir_;  // try the other direction
    } else {
      step_ *= 0.5;  // both directions failed at this step: refine
      clipFails_ = 0;
    }
    proposeClip();
  } else {
    proposeTile();
  }
}

void AdaptiveClahe::startClipSearch() {
  phase_ = Phase::Clip;
  step_ = p_.step;
  dir_ = +1;
  clipFails_ = 0;
  tileTry_ = 0;
  proposeClip();
}

void AdaptiveClahe::proposeClip() {
  for (;;) {
    if (step_ < p_.stepMin) {  // clip settled: look at the tile grid
      phase_ = Phase::Tile;
      tileTry_ = 0;
      proposeTile();
      return;
    }
    const double c = std::clamp(bestClip_ * std::exp(dir_ * step_), p_.clipMin, p_.clipMax);
    if (std::abs(std::log(c / bestClip_)) > 1e-3) {
      setCurrent(c, bestTile_);
      return;
    }
    // Pinned against clipMin/clipMax: this direction is a dead end, no frame needed to know.
    if (++clipFails_ == 1) {
      dir_ = -dir_;
    } else {
      step_ *= 0.5;
      clipFails_ = 0;
    }
  }
}

void AdaptiveClahe::proposeTile() {
  const auto it = std::find(p_.tiles.begin(), p_.tiles.end(), bestTile_);
  const long i = it - p_.tiles.begin();
  while (tileTry_ < 2) {  // order: next larger grid, then next smaller
    const long j = i + (tileTry_ == 0 ? 1 : -1);
    ++tileTry_;
    if (j >= 0 && j < static_cast<long>(p_.tiles.size())) {
      setCurrent(bestClip_, p_.tiles[static_cast<size_t>(j)]);
      return;
    }
  }
  setCurrent(bestClip_, bestTile_);  // nothing left to try
  phase_ = Phase::Hold;
}

}  // namespace trace
