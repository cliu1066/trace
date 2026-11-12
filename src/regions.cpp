#include "regions.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common.hpp"

namespace trace {

Regions makeRegions(cv::Size frame, const cv::Rect& boxIn, const RegionParams& p, int pad) {
  Regions r;
  r.box = clipRect(boxIn, frame);
  if (r.box.empty()) throw std::invalid_argument("target box is outside the frame");
  const int w = r.box.width, h = r.box.height;
  r.gap = p.gap >= 0 ? p.gap : std::max(4, static_cast<int>(std::lround(0.1 * std::min(w, h))));
  r.ring = p.ring >= 0 ? p.ring : static_cast<int>(std::lround(0.75 * std::max(w, h)));

  const cv::Rect outer = clipRect(expandRect(r.box, r.gap + r.ring), frame);
  const cv::Rect inner = clipRect(expandRect(r.box, r.gap), frame);
  r.roi = clipRect(expandRect(outer, pad), frame);

  const cv::Point o = r.roi.tl();
  r.target = cv::Mat::zeros(r.roi.size(), CV_8U);
  r.target(r.box - o).setTo(255);
  r.background = cv::Mat::zeros(r.roi.size(), CV_8U);
  r.background(outer - o).setTo(255);
  r.background(inner - o).setTo(0);
  if (cv::countNonZero(r.background) == 0)
    throw std::invalid_argument("no background ring: box covers the whole frame");
  return r;
}

}  // namespace trace
