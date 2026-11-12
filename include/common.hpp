#pragma once

#include <opencv2/core.hpp>

namespace trace {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kEps = 1e-6;
}

cv::Mat toGray8(const cv::Mat& img);

cv::Mat toGrayF(const cv::Mat& img);

double noiseSigma(const cv::Mat& gray);

cv::Rect expandRect(const cv::Rect& r, int by);

cv::Rect clipRect(const cv::Rect& r, cv::Size frame);