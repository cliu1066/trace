#include "adaptive_clahe.hpp"

#include <algorithm>
#include <cmath>

#include "common.hpp"

namespace trace {

std::unique_ptr<Enhancer> AdaptiveClahe::plainClahe(double clip, int tile) {
  return std::make_unique<FixedClahe>(clip, tile);
}

AdaptiveClahe::AdaptiveClahe(const VisibilityMetric& metric, AdaptiveParams p, Builder builder,
                             std::string label)
    : metric_(metric), p_(std::move(p)), builder_(std::move(builder)), label_(std::move(label)) {
  best_ = builder_(clip_, tile_);
}

AdaptiveClahe::Eval AdaptiveClahe::evaluate(const cv::Mat& frame8, const cv::Rect& box, double n0,
                                            double clip, int tile) {
  const auto key = std::make_pair(std::lround(clip * 1000), tile);
  auto it = cache_.find(key);
  if (it != cache_.end()) return it->second;

  auto e = builder_(clip, tile);
  const cv::Rect region = p_.enhanceWindow ? metric_.analysisRect(frame8.size(), box) : box;
  cv::Mat out = RoiEnhancer(*e, p_.feather, p_.context).process(frame8, region);
  const double value = metric_.compute(out, box).value;
  cv::Mat o = out(box);
  const double gain = noiseSigma(o) / n0;
  const double sat = (cv::countNonZero(o <= 1) + cv::countNonZero(o >= 254)) / double(o.total());
  const double pen = 10.0 * std::max(0.0, gain - p_.maxNoiseGain) + 100.0 * std::max(0.0, sat - p_.maxSat);
  Eval ev{value - pen, value, gain, sat};
  cache_.emplace(key, ev);
  return ev;
}

void AdaptiveClahe::prepare(const cv::Mat& frame, const cv::Rect& boxIn) {
  cv::Mat f8 = toGray8(frame);
  const cv::Rect box = clipRect(boxIn, f8.size());
  if (box.width < 3 || box.height < 3) return;
  cache_.clear();
  const double n0 = std::max(noiseSigma(f8(box)), 1e-4);
  const double lo = std::log(p_.clipMin), hi = std::log(p_.clipMax);

  // ---- candidate grid: full search, or a narrow one around the last result
  std::vector<int> tiles = p_.tiles;
  std::vector<double> grid;
  if (p_.warmStart && hasLast_) {
    std::vector<int> ts = p_.tiles;
    if (std::find(ts.begin(), ts.end(), tile_) == ts.end()) ts.push_back(tile_);
    std::sort(ts.begin(), ts.end());
    auto i = std::find(ts.begin(), ts.end(), tile_) - ts.begin();
    tiles.assign(ts.begin() + std::max<long>(i - 1, 0), ts.begin() + std::min<long>(i + 2, ts.size()));
    for (int k = 0; k < 5; ++k)
      grid.push_back(std::clamp(std::log(clip_) - 0.7 + 0.35 * k, lo, hi));
  } else {
    for (int k = 0; k < p_.nCoarse; ++k) grid.push_back(lo + (hi - lo) * k / (p_.nCoarse - 1));
  }

  // ---- coarse scan
  for (int t : tiles)
    for (double lc : grid) evaluate(f8, box, n0, std::exp(lc), t);

  // ---- golden-section refinement (log clip) around the best two cells
  const double step = grid.size() > 1 ? grid[1] - grid[0] : 0.35;
  std::vector<std::pair<std::pair<long, int>, Eval>> ranked(cache_.begin(), cache_.end());
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.second.objective > b.second.objective; });
  const double g = (std::sqrt(5.0) - 1) / 2;
  for (size_t r = 0; r < std::min<size_t>(2, ranked.size()); ++r) {
    const int t = ranked[r].first.second;
    const double c0 = std::log(ranked[r].first.first / 1000.0);
    double a = std::max(c0 - step, lo), b = std::min(c0 + step, hi);
    double c = b - g * (b - a), d = a + g * (b - a);
    double fc = evaluate(f8, box, n0, std::exp(c), t).objective;
    double fd = evaluate(f8, box, n0, std::exp(d), t).objective;
    for (int k = 0; k < p_.nGolden; ++k) {
      if (fc > fd) {
        b = d; d = c; fd = fc;
        c = b - g * (b - a);
        fc = evaluate(f8, box, n0, std::exp(c), t).objective;
      } else {
        a = c; c = d; fc = fd;
        d = a + g * (b - a);
        fd = evaluate(f8, box, n0, std::exp(d), t).objective;
      }
    }
  }

  // ---- selection: smallest clip among feasible settings near the best
  std::vector<std::pair<std::pair<long, int>, Eval>> pool;
  for (const auto& kv : cache_)
    if (kv.second.gain <= p_.maxNoiseGain && kv.second.sat <= p_.maxSat) pool.push_back(kv);
  feasible_ = !pool.empty();
  if (!feasible_) pool.assign(cache_.begin(), cache_.end());
  auto score = [&](const Eval& e) { return feasible_ ? e.value : e.objective; };
  double best = -1e300;
  for (const auto& kv : pool) best = std::max(best, score(kv.second));
  const std::pair<std::pair<long, int>, Eval>* pick = nullptr;
  for (const auto& kv : pool)
    if (score(kv.second) >= best - p_.tol &&
        (!pick || kv.first.first < pick->first.first ||
         (kv.first.first == pick->first.first && score(kv.second) > score(pick->second))))
      pick = &kv;

  clip_ = pick->first.first / 1000.0;
  tile_ = pick->first.second;
  value_ = pick->second.value;
  gain_ = pick->second.gain;
  evals_ = static_cast<int>(cache_.size());
  hasLast_ = true;
  best_ = builder_(clip_, tile_);
}

void AdaptiveClahe::apply(const cv::Mat& src, cv::Mat& dst) { best_->apply(src, dst); }

}  // namespace trace
