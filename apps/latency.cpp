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
//                [--metric M] [--control M] [--pre-every N]
//   defaults: images/people_gray images/boxes.csv, 30 frames per scene, 60 warm-up frames,
//             30 Hz pacing (--hz 0 = back to back), 20 ms budget, frames as they are
//   --gpu computes the contrast map on the CUDA GPU (needs a build with -DTRACE_CUDA=ON).
//   --metric M   reported visibility score: csnr (reference, default), fast (CSNR with all speed
//                options, see SgwParams::fast), gradient, dog, hist
//   --control M  metric the controller optimises every frame (default: same as --metric).
//                A different one makes a hybrid: cheap control loop, reported score from --metric.
//   --max-short N / --max-long N  override the box-size caps of csnr / fast (SgwParams maxBoxShort /
//                maxBoxLong; 0 = off).
//   --no-bypass  never show the original frame (old behaviour: always show the CLAHE output).
//   --visible-score S  targets starting at score >= S (default 50) count as already visible: they
//                must not get worse (--no-harm F, default 0.95: after >= F x before) instead of +10%.
//   --pre-every N  compute the pre score (and a hybrid's reported post score) every N frames
//                instead of every frame; first and last frame of a scene are always scored.
//   --frame 1440x1080 pads each image (mirror border) to the camera's frame size so the
//   whole-frame CLAHE costs what it will on the camera. Boxes keep their pixel size, so the
//   metric cost still reflects the box sizes in the boxes file.
//   A portrait image is padded to the portrait form of the frame (1080x1440), same pixel count.
//   Boxes come from targets.hpp: other people in the image are masked out of each target's ring.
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
#include "targets.hpp"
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
  std::vector<cv::Rect> exclude;  // other people in the image (masked out of the background)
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
//   metric : the reported visibility score (pre and post).
//   ac     : the controller, which scores with its own (control) metric every frame.
//   doPre  : compute the pre score this frame (else `pre` keeps its last value).
//   doReport: when the control metric differs from `metric`, also compute the reported post
//            score this frame (counted in the post stage). Otherwise the control observation
//            is the reported post score.
//   control: the control metric when it differs from `metric` (hybrid), else null.
//   Pass-through: the original frame's score goes to the controller (observeOriginal). For the
//   same metric that is the pre score, so it costs nothing; a hybrid scores the original with
//   the control metric too (counted in the pre stage). When the controller is bypassing, the
//   frame shown is the original and the reported post score equals the pre score.
//   bypassed: set to whether the original frame was shown.
static FrameTime runFrame(const Scene& sc, const VisibilityMetric& metric, const VisibilityMetric* control,
                          AdaptiveClahe& ac, bool doPre, bool doReport, cv::Mat& out, VisResult& pre,
                          Observation& post, double& postScore, bool& bypassed) {
  const auto t0 = clk::now();
  if (doPre) {
    pre = metric.compute(sc.gray, sc.box, sc.exclude);
    ac.observeOriginal(control ? control->compute(sc.gray, sc.box, sc.exclude).value : pre.value);
  }
  const auto t1 = clk::now();
  ac.enhanceFrame(sc.gray, sc.box, out);
  const auto t2 = clk::now();
  post = ac.makeObservation(sc.gray, out, sc.box);
  const auto t3 = clk::now();
  ac.observe(post);
  const auto t4 = clk::now();
  bypassed = ac.bypassing();
  if (bypassed) {
    // The original frame (sc.gray) is what gets shown. `out` must NOT be pointed at sc.gray:
    // the next enhanceFrame() writes into `out`, which would overwrite the source frame.
    postScore = pre.score;
  } else if (!control) {
    postScore = post.score;
  } else if (doReport) {
    postScore = metric.compute(out, sc.box, sc.exclude).score;
  }
  const auto t5 = clk::now();
  return {msBetween(t0, t1), msBetween(t1, t2), msBetween(t2, t3) + msBetween(t4, t5), msBetween(t3, t4)};
}

// csnr | fast | gradient | dog | hist  (gpu: the CSNR contrast map on CUDA)
// maxShort / maxLong >= 0 override the box-size caps of csnr / fast (see SgwParams).
static std::unique_ptr<VisibilityMetric> makeMetric(const std::string& name, bool gpu, int maxShort = -1,
                                                    int maxLong = -1) {
  SgwParams p = name == "fast" ? SgwParams::fast() : SgwParams{};
  if (maxShort >= 0) p.maxBoxShort = maxShort;
  if (maxLong >= 0) p.maxBoxLong = maxLong;
  if (gpu) {
#ifdef TRACE_HAVE_CUDA
    if (name != "csnr" && name != "fast") throw std::runtime_error("--gpu only applies to csnr / fast");
    p.pyramid = false;  // CPU-only option; separable is equivalent to the GPU's direct filter
    return std::make_unique<ModifiedCSNRCuda>(p);
#else
    throw std::runtime_error("this build has no CUDA backend; reconfigure with -DTRACE_CUDA=ON");
#endif
  }
  if (name == "csnr" || name == "fast") return std::make_unique<ModifiedCSNR>(p);
  if (name == "gradient") return std::make_unique<GradientCSNR>();
  if (name == "dog") return std::make_unique<DogCSNR>();
  if (name == "hist") return std::make_unique<HistSeparability>();
  throw std::runtime_error("unknown metric '" + name + "' (csnr, fast, gradient, dog, hist)");
}

static std::vector<Scene> loadScenes(const std::string& imageDir, const std::string& boxesCsv, int fw, int fh,
                                     size_t maxScenes) {
  std::vector<Scene> scenes;
  std::string cachedName;
  cv::Mat cached;
  for (const Target& t : readTargets(boxesCsv)) {
    if (scenes.size() >= maxScenes) break;
    if (t.file != cachedName) {  // several people per image: read it once
      cachedName = t.file;
      cached = cv::imread((fs::path(imageDir) / t.file).string(), cv::IMREAD_UNCHANGED);
      if (cached.empty()) {
        std::cerr << "skip: cannot read " << t.file << "\n";
        continue;
      }
      cached = toGray8(cached).clone();
      if (fw > 0 && fh > 0) {  // emulate the camera frame size; the image stays at the top-left, unscaled
        // A portrait image is padded to the portrait form of the frame (same pixel count).
        const bool portrait = cached.rows > cached.cols;
        const int w = portrait ? std::min(fw, fh) : std::max(fw, fh), h = portrait ? std::max(fw, fh) : std::min(fw, fh);
        if (cached.cols > w || cached.rows > h) {
          std::cerr << "skip: " << t.file << " is larger than --frame\n";
          cached.release();
          continue;
        }
        cv::copyMakeBorder(cached, cached, 0, h - cached.rows, 0, w - cached.cols, cv::BORDER_REFLECT_101);
      }
    }
    if (cached.empty()) continue;
    Scene sc;
    sc.name = t.file;
    sc.gray = cached;  // shared, read-only
    sc.box = clipRect(t.box, sc.gray.size());
    sc.exclude = t.exclude;
    if (sc.box.width < 8 || sc.box.height < 8) continue;
    scenes.push_back(std::move(sc));
  }
  return scenes;
}

int main(int argc, char** argv) {
  std::string imageDir = "images/people_gray", boxesCsv = "images/boxes.csv", csvOut;
  std::string metricName = "csnr", controlName;
  int repeat = 30, warmup = 60, fw = 0, fh = 0, threads = -1, preEvery = 1, maxShort = -1, maxLong = -1;
  bool useGpu = false, allowBypass = true;
  double hz = 30.0, budget = 20.0, visibleScore = 50.0, noHarm = 0.95;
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
    else if (a == "--metric") metricName = next("--metric");
    else if (a == "--control") controlName = next("--control");
    else if (a == "--pre-every") preEvery = std::max(1, std::atoi(next("--pre-every")));
    else if (a == "--max-short") maxShort = std::atoi(next("--max-short"));
    else if (a == "--max-long") maxLong = std::atoi(next("--max-long"));
    else if (a == "--no-bypass") allowBypass = false;
    else if (a == "--visible-score") visibleScore = std::atof(next("--visible-score"));
    else if (a == "--no-harm") noHarm = std::atof(next("--no-harm"));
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

  // Reported metric (pre/post score) and control metric (drives the hill climb every frame).
  // Same name -> one metric object, and the controller's observation is the post score.
  if (controlName.empty()) controlName = metricName;
  const bool hybrid = controlName != metricName;
  std::unique_ptr<VisibilityMetric> metricPtr, controlPtr;
  try {
    metricPtr = makeMetric(metricName, useGpu, maxShort, maxLong);
    if (hybrid)
      controlPtr = makeMetric(controlName, useGpu && (controlName == "csnr" || controlName == "fast"), maxShort, maxLong);
  } catch (const std::exception& e) {
    std::cerr << "metric setup failed: " << e.what() << "\n";
    return 1;
  }
  const VisibilityMetric& metric = *metricPtr;
  const VisibilityMetric& control = hybrid ? *controlPtr : metric;
  AdaptiveParams ap;  // region = whole frame
  ap.allowBypass = allowBypass;
  AdaptiveClahe ac(control, ap);
  cv::Mat out;
  VisResult pre;
  Observation post;
  double postScore = 0;
  bool bypassed = false;
  size_t nBypass = 0;  // scenes whose converged output is the original frame

  // Warm-up: allocator, caches, CPU clocks. Not timed.
  for (int i = 0; i < warmup; ++i) {
    if (i % repeat == 0) ac.reset();
    ac.setExclusions(scenes[0].exclude);
    runFrame(scenes[0], metric, controlPtr.get(), ac, true, true, out, pre, post, postScore, bypassed);
  }

  std::ofstream csv;
  if (!csvOut.empty()) {
    csv.open(csvOut);
    csv << "scene,x,y,w,h,frame,pre_ms,enh_ms,post_ms,upd_ms,total_ms,pre_score,post_score,clip,tile,bypass\n";
  }

  std::vector<double> vPre, vEnh, vPost, vUpd, vTot;
  std::vector<double> preFirst, postFirst, postLast, postBest;  // per scene, 0-100 scores
  size_t over = 0, missed = 0;
  const double period = hz > 0 ? 1000.0 / hz : 0.0;
  auto tick = clk::now();

  for (const Scene& sc : scenes) {
    ac.reset();
    ac.setExclusions(sc.exclude);
    for (int f = 0; f < repeat; ++f) {
      // Scores needed for the requirement check are always computed (first and last frame);
      // in between, the pre score (and, for a hybrid, the reported post score) every preEvery frames.
      const bool sample = f % preEvery == 0 || f == repeat - 1;
      const FrameTime t = runFrame(sc, metric, controlPtr.get(), ac, sample, sample, out, pre, post, postScore, bypassed);
      vPre.push_back(t.pre);
      vEnh.push_back(t.enh);
      vPost.push_back(t.post);
      vUpd.push_back(t.upd);
      vTot.push_back(t.total());
      over += t.total() > budget ? 1 : 0;
      if (f == 0) {
        preFirst.push_back(pre.score);
        postFirst.push_back(postScore);
      }
      if (f == repeat - 1) postLast.push_back(postScore);
      if (csv)
        csv << sc.name << ',' << sc.box.x << ',' << sc.box.y << ',' << sc.box.width << ',' << sc.box.height << ','
            << f << ',' << t.pre << ',' << t.enh << ',' << t.post << ',' << t.upd << ','
            << t.total() << ',' << pre.score << ',' << postScore << ',' << post.clip << ',' << post.tile << ',' << bypassed << '\n';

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
    // Untimed: score the best setting the controller accepted. The last frame may be a trial
    // of a neighbouring setting; this is what the display shows once the search holds.
    ac.applyBest();
    ac.enhanceFrame(sc.gray, sc.box, out);
    const bool bestBypass = ac.bypassing();  // the best setting does not beat the original: it is shown
    const double best = bestBypass ? preFirst.back() : metric.compute(out, sc.box, sc.exclude).score;
    nBypass += bestBypass ? 1 : 0;
    postBest.push_back(best);
    if (csv)
      csv << sc.name << ',' << sc.box.x << ',' << sc.box.y << ',' << sc.box.width << ',' << sc.box.height
          << ",best,0,0,0,0,0," << preFirst.back() << ',' << best << ',' << ac.bestClip() << ',' << ac.bestTile() << ',' << bestBypass << '\n';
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
  std::printf("enhancement: CLAHE, whole frame | metric: %s%s | control: %s | pre every %d | median box %.0fx%.0f px, "
              "metric window %.0f kpx\n\n",
              metric.name().c_str(), useGpu ? " (GPU contrast map)" : " (CPU)", control.name().c_str(), preEvery,
              median(bw), median(bh), median(wk));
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
  improvement("last frame (may be a trial setting)", preFirst, postLast);
  improvement("best setting found (converged)", preFirst, postBest);
  std::printf("pass-through: %zu/%zu scenes end showing the original frame (no setting beat it)%s\n", nBypass,
              postBest.size(), allowBypass ? "" : " [disabled by --no-bypass]");

  // Split by starting visibility. A target that is already easy to see (pre score >= visibleScore;
  // 50 is the score at ACSNR = d0, the midpoint of the score curve) has little room to gain, and
  // above ~91 a +10% gain is impossible. For those the requirement is "not made worse":
  // after >= noHarm x before. Targets below visibleScore must still gain +10%.
  {
    size_t nLow = 0, okLow = 0, nHigh = 0, okHigh = 0;
    for (size_t i = 0; i < preFirst.size(); ++i) {
      if (preFirst[i] < visibleScore) {
        ++nLow;
        okLow += postBest[i] >= 1.10 * preFirst[i] ? 1 : 0;
      } else {
        ++nHigh;
        okHigh += postBest[i] >= noHarm * preFirst[i] ? 1 : 0;
      }
    }
    auto pc = [](size_t a, size_t b) { return b ? 100.0 * double(a) / double(b) : 0.0; };
    std::printf("\nsplit by starting score (best setting found), visible = pre score >= %.0f\n", visibleScore);
    std::printf("  needs help  (pre <  %3.0f): %zu/%zu reach +10%% (%.1f%%)\n", visibleScore, okLow, nLow, pc(okLow, nLow));
    std::printf("  already visible (pre >= %3.0f): %zu/%zu not made worse (after >= %.2f x before) (%.1f%%)\n",
                visibleScore, okHigh, nHigh, noHarm, pc(okHigh, nHigh));
    std::printf("  overall: %zu/%zu (%.1f%%)\n", okLow + okHigh, nLow + nHigh, pc(okLow + okHigh, nLow + nHigh));
  }
  if (!csvOut.empty()) std::printf("\nper-frame data: %s\n", csvOut.c_str());
  return 0;
}
