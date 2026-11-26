#pragma once
// Reads the boxes file shared by every app:
//
//   filename,x,y,w,h[,target]
//
// target = 1 (or column missing): a person to score.
// target = 0: another person in the same image. Not scored, but masked out of the background
//             ring of every target in that image (see makeRegions).
// Every row of an image, scored or not, is an exclusion for the other targets of that image.
// Lines starting with '#' and a header row are skipped.
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace trace {

struct Target {
  std::string file;
  cv::Rect box;
  std::vector<cv::Rect> exclude;  // the other people in the same image
};

// Only the scored rows, in file order, each with its exclusions. Throws if the file can't be read.
std::vector<Target> readTargets(const std::string& csvPath);

}  // namespace trace
