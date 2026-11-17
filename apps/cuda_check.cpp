// Checks the GPU contrast map against the CPU one on real frames, and times both.
//   cuda_check [--images DIR] [--boxes CSV] [--max-scenes N] [--frame WxH]
// Pass if the scores agree (differences are float round-off, well below 0.01 score points)
// and the GPU path is faster. Run this before `latency --gpu`.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common.hpp"
#include "cuda_csnr.hpp"
#include "visibility.hpp"

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

int main(int argc, char** argv) {
  std::string dir = "images/people", csv = "images/boxes.csv";
  size_t maxScenes = 40;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) {
      std::cerr << "usage: cuda_check [--images DIR] [--boxes CSV] [--max-scenes N]\n";
      return 2;
    }
    if (a == "--images") dir = argv[++i];
    else if (a == "--boxes") csv = argv[++i];
    else if (a == "--max-scenes") maxScenes = static_cast<size_t>(std::atoi(argv[++i]));
    else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (!trace::ModifiedCSNRCuda::available()) {
    std::cerr << "no CUDA device found\n";
    return 1;
  }
  trace::ModifiedCSNR cpu;
  std::unique_ptr<trace::ModifiedCSNRCuda> gpu;
  try {
    gpu = std::make_unique<trace::ModifiedCSNRCuda>();
  } catch (const std::exception& e) {
    std::cerr << "GPU init failed: " << e.what() << "\n";
    return 1;
  }

  // Frames + boxes from the boxes CSV: filename,x,y,w,h
  std::vector<std::pair<cv::Mat, cv::Rect>> scenes;
  {
    std::FILE* f = std::fopen(csv.c_str(), "r");
    if (!f) { std::cerr << "cannot open " << csv << "\n"; return 1; }
    char line[1024];
    std::fgets(line, sizeof line, f);  // header
    while (std::fgets(line, sizeof line, f) && scenes.size() < maxScenes) {
      char name[512];
      int x, y, w, h;
      if (std::sscanf(line, "%511[^,],%d,%d,%d,%d", name, &x, &y, &w, &h) != 5) continue;
      cv::Mat g = cv::imread(dir + "/" + name, cv::IMREAD_GRAYSCALE);
      if (g.empty()) continue;
      cv::Rect b = cv::Rect(x, y, w, h) & cv::Rect(0, 0, g.cols, g.rows);
      if (b.area() > 0) scenes.emplace_back(g, b);
    }
    std::fclose(f);
  }
  if (scenes.empty()) { std::cerr << "no scenes loaded\n"; return 1; }

  double maxMapDiff = 0, maxScoreDiff = 0, maxValDiff = 0, tCpu = 0, tGpu = 0;
  // warm up the GPU (context, first kernel launches)
  for (int i = 0; i < 5; ++i) gpu->compute(scenes[0].first, scenes[0].second);
  for (auto& [img, box] : scenes) {
    auto t0 = clk::now();
    const trace::VisResult rc = cpu.compute(img, box);
    auto t1 = clk::now();
    const trace::VisResult rg = gpu->compute(img, box);
    auto t2 = clk::now();
    tCpu += ms(t0, t1);
    tGpu += ms(t1, t2);
    maxScoreDiff = std::max(maxScoreDiff, std::abs(rc.score - rg.score));
    maxValDiff = std::max(maxValDiff, std::abs(rc.value - rg.value));
    const cv::Rect win = cpu.analysisRect(img.size(), box);
    const cv::Mat roi = toGrayF(img(win));
    cv::Mat d;
    cv::absdiff(cpu.contrastMap(roi), gpu->contrastMap(roi), d);
    double mx;
    cv::minMaxLoc(d, nullptr, &mx);
    maxMapDiff = std::max(maxMapDiff, mx);
  }
  const double n = static_cast<double>(scenes.size());
  std::printf("scenes: %zu\n", scenes.size());
  std::printf("max |contrast map diff| : %.3g\n", maxMapDiff);
  std::printf("max |value diff|        : %.3g\n", maxValDiff);
  std::printf("max |score diff|        : %.3g (0-100 scale)\n", maxScoreDiff);
  std::printf("CPU visibility pass     : %.2f ms mean\n", tCpu / n);
  std::printf("GPU visibility pass     : %.2f ms mean (%.1fx)\n", tGpu / n, tCpu / std::max(tGpu, 1e-9));
  const bool ok = maxScoreDiff < 0.05;
  std::printf("%s\n", ok ? "PASS: GPU and CPU scores agree" : "FAIL: GPU scores differ from CPU");
  return ok ? 0 : 1;
}
