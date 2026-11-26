#pragma once

#include <vector>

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

    // Gap kept around a box: max(4 px, 10% of its short side). Used for the target and for
    // every excluded person.
    int boxGap(const cv::Rect& box);

    // exclude: other people in the frame (frame coords). Each one, grown by its own boxGap, is
    // removed from the background ring so another person never counts as background.
    // Throws if no background pixels remain.
    Regions makeRegions(cv::Size frame, const cv::Rect&box, const RegionParams& p = {}, int pad = 0,
                        const std::vector<cv::Rect>& exclude = {});

}   // namespace trace
