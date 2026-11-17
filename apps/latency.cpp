// Latency + visibility test for the TRACE per-frame pipeline (run it on the Jetson).
//
// Per frame it times, with std::chrono::steady_clock:
//   1. initial visibility score   modified CSNR on the original frame
//   2. contrast enhancement       CLAHE at the controller's current clip/tile (whole frame)
//   3. post visibility score      modified CSNR on the enhanced frame + noise/saturation guards
//   4. controller update          pick clip/tile for the next frame
// and reports mean / p50 / p95 / p99 / max per stage and for the total, against a budget
// (default 20 ms: the part of the 100 ms end-to-end latency that this software owns).
//
// Frames are read from disk, converted to 8-bit gray and (optionally) padded to the camera
// frame size BEFORE timing starts, so disk I/O and the colour conversion are not counted (the Blackfly S BFS-U3-16S2M
// is a mono camera, so the live pipeline has neither). Every target in the boxes file is a
// "scene": the same frame is replayed --repeat times, like a static scene in video, so the
// adaptive controller runs the way it would live (it is reset at the start of each scene).
//
// The same run checks the visibility requirement on the 0-100 score:
//   score after enhancement >= 1.10 x score before enhancement,
// for the first frame (controller still at its starting setting) and the last frame
// (controller converged).
//
// Usage: latency [--images DIR] [--boxes CSV] [--repeat N] [--warmup N] [--hz F]
//                [--frame WxH] [--budget MS] [--max-scenes N] [--threads N] [--gpu] [--csv FILE]
//   defaults: images/people images/boxes.csv, 30 frames per scene, 60 warm-up frames,
//             30 Hz pacing (--hz 0 = back to back), 20 ms budget, frames as they are
//   --gpu computes the contrast map on the CUDA GPU (needs a build with -DTRACE_CUDA=ON).
//   --frame 1440x1080 pads each image (mirror border) to the camera's frame size so the
//   whole-frame CLAHE costs what it will on the camera. Boxes keep their pixel size, so the
//   metric cost still reflects the box sizes in the boxes file.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "adaptive_clahe.hpp"
#include "common.hpp"
#include "visibility.hpp"
#ifdef TRACE_HAVE_CUDA
#include "cuda_csnr.hpp"
#endif

namespace fs = std::filesystem;
using namespace trace;
using clk = std::chrono::steady_clock;

struct Scene {
  std::string name;
  cv::Mat gray;
  cv::Rect box;
};

struct FrameTime {
  double pre, enh, post, upd;
  double total() const { return pre + enh + post + upd; }
};

static double msBetween(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stats {
  double mean = 0, p50 = 0, p95 = 0, p99 = 0, max = 0;
};

static Stats summarize(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) {  // nearest-rank percentile
    size_t i = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(v.size())));
    return v[std::min(v.size() - 1, i == 0 ? 0 : i - 1)];
  };
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / static_cast<double>(v.size());
  s.p50 = pct(50);
  s.p95 = pct(95);
  s.p99 = pct(99);
  s.max = v.back();
  return s;
}

static void printRow(const char* label, const Stats& s) {
  std::printf("%-26s %8.3f %8.3f %8.3f %8.3f %8.3f\n", label, s.mean, s.p50, s.p95, s.p99, s.max);
}

// One pipeline pass on one frame; times each stage.
static FrameTime runFrame(const Scene& sc, const VisibilityMetric& metric, AdaptiveClahe& ac, cv::Mat& out,
                          VisResult& pre, Observation& post) {
  const auto t0 = clk::now();
  pre = metric.compute(sc.gray, sc.box);
  const auto t1 = clk::now();
  ac.enhanceFrame(sc.gray, sc.box, out);
  const auto t2 = clk::now();
  post = ac.makeObservation(sc.gray, out, sc.box);
  const auto t3 = clk::now();
  ac.observe(post);
  const auto t4 = clk::now();
  return {msBetween(t0, t1), msBetween(t1, t2), msBetween(t2, t3), msBetween(t3, t4)};
}

static std::vector<Scene> loadScenes(const std::string& imageDir, const std::string& boxesCsv, int fw, int fh,
                                     size_t maxScenes) {
  std::ifstream in(boxesCsv);
  if (!in) throw std::runtime_error("cannot open " + boxesCsv);
  std::vector<Scene> scenes;
  std::string line;
  while (std::getline(in, line) && scenes.size() < maxScenes) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    if (f.size() < 5) continue;
    int x, y, w, h;
    try {
      x = std::stoi(f[1]);
      y = std::stoi(f[2]);
      w = std::stoi(f[3]);
      h = std::stoi(f[4]);
    } catch (const std::exception&) {
      continue;  // header row
    }
    cv::Mat img = cv::imread((fs::path(imageDir) / f[0]).string(), cv::IMREAD_UNCHANGED);
    if (img.empty()) {
      std::cerr << "skip: cannot read " << f[0] << "\n";
      continue;
    }
    Scene sc;
    sc.name = f[0];
    sc.gray = toGray8(img).clone();
    cv::Rect box(x, y, w, h);
    if (fw > 0 && fh > 0) {  // emulate the camera frame size; the image stays at the top-left, unscaled
      if (sc.gray.cols > fw || sc.gray.rows > fh) {
        std::cerr << "skip: " << f[0] << " is larger than --frame\n";
        continue;
      }
      cv::copyMakeBorder(sc.gray, sc.gray, 0, fh - sc.gray.rows, 0, fw - sc.gray.cols, cv::BORDER_REFLECT_101);
    }
    sc.box = clipRect(box, sc.gray.size());
    if (sc.box.width < 8 || sc.box.height < 8) continue;
    scenes.push_back(std::move(sc));
  }
  return scenes;
}

int main(int argc, char** argv) {
  std::string imageDir = "images/people", boxesCsv = "images/boxes.csv", csvOut;
  int repeat = 30, warmup = 60, fw = 0, fh = 0, threads = -1;
  bool useGpu = false;
  double hz = 30.0, budget = 20.0;
  size_t maxScenes = static_cast<size_t>(-1);

  for (int i = 1; i < argc; ++i) {
    auto next = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    const std::string a = argv[i];
    if (a == "--images") imageDir = next("--images");
    else if (a == "--boxes") boxesCsv = next("--boxes");
    else if (a == "--repeat") repeat = std::atoi(next("--repeat"));
    else if (a == "--warmup") warmup = std::atoi(next("--warmup"));
    else if (a == "--hz") hz = std::atof(next("--hz"));
    else if (a == "--budget") budget = std::atof(next("--budget"));
    else if (a == "--max-scenes") maxScenes = static_cast<size_t>(std::atoi(next("--max-scenes")));
    else if (a == "--threads") threads = std::atoi(next("--threads"));
    else if (a == "--csv") csvOut = next("--csv");
    else if (a == "--gpu") useGpu = true;
    else if (a == "--frame") {
      if (std::sscanf(next("--frame"), "%dx%d", &fw, &fh) != 2) {
        std::cerr << "--frame expects WxH, e.g. 1440x1080\n";
        return 2;
      }
    } else {
      std::cerr << "unknown option " << a << "\n";
      return 2;
    }
  }
  if (repeat < 2) repeat = 2;
  if (threads >= 0) cv::setNumThreads(threads);

  std::vector<Scene> scenes;
  try {
    scenes = loadScenes(imageDir, boxesCsv, fw, fh, maxScenes);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  if (scenes.empty()) {
    std::cerr << "no usable scenes\n";
    return 1;
  }

  std::unique_ptr<ModifiedCSNR> metricPtr;
  if (useGpu) {
#ifdef TRACE_HAVE_CUDA
    try {
      metricPtr = std::make_unique<ModifiedCSNRCuda>();
    } catch (const std::exception& e) {
      std::cerr << "GPU backend failed: " << e.what() << "\n";
      return 1;
    }
#else
    std::cerr << "this build has no CUDA backend; reconfigure with -DTRACE_CUDA=ON\n";
    return 1;
#endif
  } else {
    metricPtr = std::make_unique<ModifiedCSNR>();
  }
  const ModifiedCSNR& metric = *metricPtr;
  AdaptiveParams ap;  // region = whole frame
  AdaptiveClahe ac(metric, ap);
  cv::Mat out;
  VisResult pre;
  Observation post;

  // Warm-up: allocator, caches, CPU clocks. Not timed.
  for (int i = 0; i < warmup; ++i) {
    if (i % repeat == 0) ac.reset();
    runFrame(scenes[0], metric, ac, out, pre, post);
  }

  std::ofstream csv;
  if (!csvOut.empty()) {
    csv.open(csvOut);
    csv << "scene,frame,pre_ms,enh_ms,post_ms,upd_ms,total_ms,pre_score,post_score,clip,tile\n";
  }

  std::vector<double> vPre, vEnh, vPost, vUpd, vTot;
  std::vector<double> preFirst, postFirst, postLast;  // per scene, 0-100 scores
  size_t over = 0, missed = 0;
  const double period = hz > 0 ? 1000.0 / hz : 0.0;
  auto tick = clk::now();

  for (const Scene& sc : scenes) {
    ac.reset();
    for (int f = 0; f < repeat; ++f) {
      const FrameTime t = runFrame(sc, metric, ac, out, pre, post);
      vPre.push_back(t.pre);
      vEnh.push_back(t.enh);
      vPost.push_back(t.post);
      vUpd.push_back(t.upd);
      vTot.push_back(t.total());
      over += t.total() > budget ? 1 : 0;
      if (f == 0) {
        preFirst.push_back(pre.score);
        postFirst.push_back(post.score);
      }
      if (f == repeat - 1) postLast.push_back(post.score);
      if (csv)
        csv << sc.name << ',' << f << ',' << t.pre << ',' << t.enh << ',' << t.post << ',' << t.upd << ','
            << t.total() << ',' << pre.score << ',' << post.score << ',' << post.clip << ',' << post.tile << '\n';

      if (period > 0) {  // hold a fixed frame rate: next frame arrives one period after the last tick
        tick += std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(period));
        if (clk::now() > tick) {
          ++missed;  // pipeline overran the frame period; resynchronise
          tick = clk::now();
        } else {
          std::this_thread::sleep_until(tick);
        }
      }
    }
  }

  // ---- report -------------------------------------------------------------- //
  const cv::Size fs0 = scenes[0].gray.size();
  std::printf("\nTRACE pipeline latency: %zu scenes x %d frames = %zu timed frames (+%d warm-up)\n", scenes.size(),
              repeat, vTot.size(), warmup);
  std::printf("frame %dx%d%s | pacing %s | OpenCV threads %d, optimized %s\n", fs0.width, fs0.height,
              fw > 0 ? " (padded)" : "", hz > 0 ? (std::to_string(int(hz)) + " Hz").c_str() : "none",
              cv::getNumThreads(), cv::useOptimized() ? "yes" : "no");
  std::vector<double> bw, bh, wk;  // what the metric actually processes
  for (const Scene& sc : scenes) {
    bw.push_back(sc.box.width);
    bh.push_back(sc.box.height);
    wk.push_back(metric.analysisRect(sc.gray.size(), sc.box).area() / 1000.0);
  }
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  std::printf("enhancement: CLAHE, whole frame | metric: %s | median box %.0fx%.0f px, metric window %.0f kpx\n\n",
              (metric.name() + (useGpu ? " (GPU contrast map)" : " (CPU)")).c_str(), median(bw), median(bh), median(wk));
  std::printf("%-26s %8s %8s %8s %8s %8s   (ms)\n", "stage", "mean", "p50", "p95", "p99", "max");
  printRow("initial visibility", summarize(vPre));
  printRow("contrast enhancement", summarize(vEnh));
  printRow("post visibility + guards", summarize(vPost));
  printRow("controller update", summarize(vUpd));
  const Stats tot = summarize(vTot);
  printRow("TOTAL", tot);

  std::printf("\nbudget %.1f ms:  mean %s | p99 %s | max %s | frames over budget %zu (%.2f%%)\n", budget,
              tot.mean <= budget ? "PASS" : "FAIL", tot.p99 <= budget ? "PASS" : "FAIL",
              tot.max <= budget ? "PASS" : "FAIL", over, 100.0 * double(over) / double(vTot.size()));
  if (period > 0) std::printf("missed %.1f ms frame periods: %zu\n", period, missed);

  auto improvement = [&](const char* label, const std::vector<double>& before, const std::vector<double>& after) {
    size_t ok = 0;
    double sb = 0, sa = 0;
    std::vector<double> gain;
    for (size_t i = 0; i < before.size(); ++i) {
      sb += before[i];
      sa += after[i];
      ok += after[i] >= 1.10 * before[i] ? 1 : 0;
      gain.push_back(before[i] > 0 ? 100.0 * (after[i] / before[i] - 1.0) : 0.0);
    }
    std::sort(gain.begin(), gain.end());
    const double n = static_cast<double>(before.size());
    std::printf("%-34s score %5.1f -> %5.1f | median gain %+6.1f%% | scenes >= +10%%: %zu/%zu (%.1f%%)\n", label,
                sb / n, sa / n, gain[gain.size() / 2], ok, before.size(), 100.0 * double(ok) / n);
  };
  std::printf("\nvisibility improvement (0-100 score, requirement: after >= 1.10 x before)\n");
  improvement("first frame (start setting 2.0, 8x8)", preFirst, postFirst);
  improvement("last frame (controller converged)", preFirst, postLast);
  if (!csvOut.empty()) std::printf("\nper-frame data: %s\n", csvOut.c_str());
  return 0;
}
