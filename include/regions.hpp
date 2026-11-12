#pragma once

#include <opencv2/core.hpp>

namespace trace {

    struct RegionParams {
        int gap = -1;       // px btwn box and ring
        int ring = -1;      // px ring width
    };

    struct Regions {
        cv::Rect roi;       // frame area needed by metric (ring + extra padding)
        cv::Rect box;       // target box, clipped to frame
        int gap = 0;
        int ring = 0;
        cv::Mat target;     // CV_8U mask, roi-sized
        cv::Mat background; // CV_8U mask, roi-sized
    };

    Regions makeRegions(cv::Size frame, const cv::Rect&box, const RegionParams& p = {}, int pad = 0);

}   // namespace trace