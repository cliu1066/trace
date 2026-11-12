#include "common.hpp"

#include <cmath>
#include <opencv2/imgproc.hpp>

cv::Mat toGray8(const cv::Mat& img) {
  cv::Mat g;
  if (img.channels() == 3)
    cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
  else if (img.channels() == 4)
    cv::cvtColor(img, g, cv::COLOR_BGRA2GRAY);
  else
    g = img;
  if (g.depth() == CV_8U) return g;
  cv::Mat out;
  if (g.depth() == CV_16U)
    g.convertTo(out, CV_8U, 1.0 / 257.0);
  else if (g.depth() == CV_32F || g.depth() == CV_64F)
    g.convertTo(out, CV_8U, 255.0);
  else
    g.convertTo(out, CV_8U);
  return out;
}

cv::Mat toGrayF(const cv::Mat& img) {
  cv::Mat g = img.channels() == 1 ? img : toGray8(img);
  cv::Mat out;
  switch (g.depth()) {
    case CV_8U:  g.convertTo(out, CV_32F, 1.0 / 255.0); break;
    case CV_16U: g.convertTo(out, CV_32F, 1.0 / 65535.0); break;
    default:     g.convertTo(out, CV_32F); break;
  }
  return out;
}

double noiseSigma(const cv::Mat& gray) {
  cv::Mat f = gray.depth() == CV_32F ? gray : toGrayF(gray);
  if (f.rows < 3 || f.cols < 3) return 0.0;
  const float kData[9] = {1, -2, 1, -2, 4, -2, 1, -2, 1};
  cv::Mat k(3, 3, CV_32F, const_cast<float*>(kData));
  cv::Mat r;
  cv::filter2D(f, r, CV_32F, k);
  cv::Rect inner(1, 1, f.cols - 2, f.rows - 2);
  double s = cv::sum(cv::abs(r(inner)))[0];
  return std::sqrt(trace::kPi / 2.0) * s / (6.0 * inner.area());
}

cv::Rect expandRect(const cv::Rect& r, int by) {
  return {r.x - by, r.y - by, r.width + 2 * by, r.height + 2 * by};
}

cv::Rect clipRect(const cv::Rect& r, cv::Size frame) {
  return r & cv::Rect(0, 0, frame.width, frame.height);
}
