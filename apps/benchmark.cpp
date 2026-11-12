// Benchmark: run every enhancement method on every target in a folder of images,
// score each result with every visibility metric, and rank the methods.
//
// Input : IMAGE_DIR with images + BOXES_CSV ("filename,x,y,w,h" per row; one row
//         per target, several rows per image allowed; '#' lines are comments).
// Each method enhances a window around the target (box + background ring, see
// VisibilityMetric::analysisRect) unless ENHANCE_WINDOW is false.
//
// Control check: for every target, the same pipeline is also run on an empty
// box of the same size elsewhere in the frame. A method's "control" column is
// the mean change in the tuning metric for those empty boxes; it should be ~0.
// A large value means the method raises the score without any target present.
//
// Output: OUT_DIR/results.csv  one row per (target, method, metric)
//         OUT_DIR/summary.csv  one row per method
//         OUT_DIR/montages/    side-by-side crops per target (if SAVE_MONTAGES)
//
// Ranking: for each target and metric, methods are ranked 1 = best (ties share
// the average rank); a method's overall rank is its mean rank over all targets
// and metrics. Metrics use different units, so raw values are never averaged
// across metrics.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "adaptive_clahe.hpp"
#include "enhance.hpp"
#include "visibility.hpp"

namespace fs = std::filesystem;
using namespace trace;

struct Target {
  std::string file;
  cv::Rect box;
};

struct Method {
  std::string label;
  std::unique_ptr<Enhancer> enhancer;
};

// ---------------------------------------------------------------------------
static std::vector<Target> readBoxes(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<Target> out;
  std::string line;
  auto trim = [](std::string s) {
    s.erase(0, s.find_first_not_of(" \t\r"));
    s.erase(s.find_last_not_of(" \t\r") + 1);
    return s;
  };
  while (std::getline(in, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(trim(tok));
    if (f.size() != 5) continue;
    try {
      out.push_back({f[0], cv::Rect(std::stoi(f[1]), std::stoi(f[2]), std::stoi(f[3]), std::stoi(f[4]))});
    } catch (const std::exception&) {  // header row
    }
  }
  return out;
}

// Mean of ranks (1 = best, highest value), ties share the average rank.
static std::vector<double> rankDescending(const std::vector<double>& v) {
  std::vector<size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] > v[b]; });
  std::vector<double> r(v.size());
  for (size_t i = 0; i < idx.size();) {
    size_t j = i;
    while (j + 1 < idx.size() && std::abs(v[idx[j + 1]] - v[idx[i]]) < 1e-12) ++j;
    for (size_t k = i; k <= j; ++k) r[idx[k]] = (i + j) / 2.0 + 1.0;
    i = j + 1;
  }
  return r;
}

// Empty box of the same size whose analysis window does not overlap the target's.
static bool controlBox(const VisibilityMetric& m, cv::Size frame, const cv::Rect& box, cv::Rect& out) {
  const cv::Rect win = m.analysisRect(frame, box);
  const int dx = win.width, dy = win.height;
  for (cv::Point d : {cv::Point(dx, 0), cv::Point(-dx, 0), cv::Point(0, dy), cv::Point(0, -dy)}) {
    cv::Rect c = box + d;
    if ((c & cv::Rect(0, 0, frame.width, frame.height)) == c) {
      out = c;
      return true;
    }
  }
  return false;
}

static cv::Mat montage(const std::vector<std::pair<std::string, cv::Mat>>& outs, const cv::Rect& box,
                       const std::vector<std::vector<double>>& scores, const std::string& metricName) {
  const int pad = static_cast<int>(0.9 * std::max(box.width, box.height));
  const int H = 220, cols = 4;
  std::vector<cv::Mat> tiles;
  for (size_t i = 0; i < outs.size(); ++i) {
    const cv::Mat& o = outs[i].second;
    cv::Rect r = expandRect(box, pad) & cv::Rect(0, 0, o.cols, o.rows);
    cv::Mat crop, t;
    double s = double(H) / r.height;
    cv::resize(o(r), crop, cv::Size(std::max(1, int(r.width * s)), H), 0, 0, cv::INTER_NEAREST);
    cv::cvtColor(crop, t, cv::COLOR_GRAY2BGR);
    cv::Rect b((box.x - r.x) * s, (box.y - r.y) * s, box.width * s, box.height * s);
    cv::rectangle(t, b, cv::Scalar(0, 255, 255), 1);
    cv::Mat head(36, t.cols, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::putText(head, outs[i].first, {4, 14}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {255, 255, 255}, 1, cv::LINE_AA);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s %.0f", metricName.c_str(), scores[i][0]);
    cv::putText(head, buf, {4, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 220, 255}, 1, cv::LINE_AA);
    cv::Mat tile;
    cv::vconcat(head, t, tile);
    cv::copyMakeBorder(tile, tile, 0, 3, 0, 3, cv::BORDER_CONSTANT);
    tiles.push_back(tile);
  }
  const int tw = tiles[0].cols, th = tiles[0].rows;
  const int rows = int((tiles.size() + cols - 1) / cols);
  cv::Mat m(rows * th, cols * tw, CV_8UC3, cv::Scalar(0, 0, 0));
  for (size_t i = 0; i < tiles.size(); ++i) {
    cv::Mat t;
    cv::resize(tiles[i], t, cv::Size(tw, th));
    t.copyTo(m(cv::Rect(int(i % cols) * tw, int(i / cols) * th, tw, th)));
  }
  return m;
}

// ---------------------------------------------------------------------------
int main() {
  // ------------------------------ settings ------------------------------ //
  const std::string IMAGE_DIR = "images/people";              // folder with the test images
  const std::string BOXES_CSV = "images/boxes.csv";    // filename,x,y,w,h
  const std::string OUT_DIR = "results";
  const bool SAVE_MONTAGES = true;

  const bool ENHANCE_WINDOW = true;  // false = box only (scores become meaningless, see enhance.hpp)
  const bool CONTROL_CHECK = true;   // also score an empty box per target
  const int FEATHER = 16;            // px of blend outside the enhanced region
  const int CONTEXT = 16;            // extra px of context given to each enhancer
  // ---------------------------------------------------------------------- //

  // Metrics (the first one is also what the adaptive methods optimize).
  std::vector<std::unique_ptr<VisibilityMetric>> metrics;
  metrics.push_back(std::make_unique<ModifiedCSNR>());
  metrics.push_back(std::make_unique<WeberContrast>());
  metrics.push_back(std::make_unique<MichelsonContrast>());
  metrics.push_back(std::make_unique<RmsContrast>());
  const VisibilityMetric& tuneMetric = *metrics[0];

  AdaptiveParams ap;
  ap.feather = FEATHER;
  ap.context = CONTEXT;
  ap.warmStart = false;  // every target is a different scene
  ap.enhanceWindow = ENHANCE_WINDOW;

  GuidedParams detailBoost;                 // guided filter as a detail enhancer
  detailBoost.detailGain = 2.0;
  GuidedParams baseOnly;                    // guided filter as base/detail split
  baseOnly.detailGain = 1.0;
  GuidedParams wgifBoost = detailBoost;
  wgifBoost.mode = GuidedMode::WGIF;

  // Methods to compare. Add/remove lines here.
  std::vector<Method> methods;
  methods.push_back({"original", std::make_unique<NoEnhance>()});
  methods.push_back({"fixed_clahe", std::make_unique<FixedClahe>(2.0, 8)});
  methods.push_back({"agcwd", std::make_unique<Agcwd>()});
  methods.push_back({"msr", std::make_unique<MultiScaleRetinex>()});
  methods.push_back({"wgif_detail", std::make_unique<GuidedFilterEnhancer>(wgifBoost)});
  methods.push_back({"gdgif_detail", std::make_unique<GuidedFilterEnhancer>(detailBoost)});
  methods.push_back({"agcwd+clahe", makePipeline(std::make_unique<Agcwd>(), std::make_unique<FixedClahe>(2.0, 8))});
  methods.push_back({"msr+clahe", makePipeline(std::make_unique<MultiScaleRetinex>(), std::make_unique<FixedClahe>(1.5, 8))});
  methods.push_back({"gdgif_base+clahe", std::make_unique<GuidedFilterEnhancer>(baseOnly, std::make_unique<FixedClahe>(2.0, 8))});
  methods.push_back({"adaptive_clahe", std::make_unique<AdaptiveClahe>(tuneMetric, ap)});
  methods.push_back({"adaptive_agcwd+clahe",
                     std::make_unique<AdaptiveClahe>(tuneMetric, ap, [](double c, int t) -> std::unique_ptr<Enhancer> {
                       return makePipeline(std::make_unique<Agcwd>(), std::make_unique<FixedClahe>(c, t));
                     }, "adaptive_agcwd+clahe")});
  methods.push_back({"adaptive_gdgif_base+clahe",
                     std::make_unique<AdaptiveClahe>(tuneMetric, ap, [baseOnly](double c, int t) -> std::unique_ptr<Enhancer> {
                       return std::make_unique<GuidedFilterEnhancer>(baseOnly, std::make_unique<FixedClahe>(c, t));
                     }, "adaptive_gdgif_base+clahe")});

  // ---------------------------------------------------------------------- //
  std::vector<Target> targets;
  try {
    targets = readBoxes(BOXES_CSV);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  if (targets.empty()) {
    std::cerr << "no targets in " << BOXES_CSV << "\n";
    return 1;
  }
  fs::create_directories(OUT_DIR);
  if (SAVE_MONTAGES) fs::create_directories(fs::path(OUT_DIR) / "montages");

  const size_t M = methods.size(), K = metrics.size();
  std::vector<std::vector<double>> rankSum(M, std::vector<double>(K, 0.0));
  std::vector<std::vector<double>> scoreSum(M, std::vector<double>(K, 0.0));
  std::vector<std::vector<int>> improved(M, std::vector<int>(K, 0));
  std::vector<double> msSum(M, 0.0), msMax(M, 0.0), ctrlSum(M, 0.0);
  int nDone = 0, nCtrl = 0;

  std::ofstream res(fs::path(OUT_DIR) / "results.csv");
  res << "image,x,y,w,h,method,metric,value,score,time_ms,adaptive_clip,adaptive_tile\n";

  for (const Target& tg : targets) {
    const fs::path ip = fs::path(IMAGE_DIR) / tg.file;
    cv::Mat img = cv::imread(ip.string(), cv::IMREAD_UNCHANGED);
    if (img.empty()) {
      std::cerr << "skip: cannot read " << ip << "\n";
      continue;
    }
    cv::Mat gray = toGray8(img);
    const cv::Rect box = clipRect(tg.box, gray.size());
    if (box.width < 8 || box.height < 8) {
      std::cerr << "skip: box too small or outside " << tg.file << "\n";
      continue;
    }

    auto regionFor = [&](const cv::Rect& b) { return ENHANCE_WINDOW ? tuneMetric.analysisRect(gray.size(), b) : b; };
    cv::Rect ctrl;
    const bool haveCtrl = CONTROL_CHECK && controlBox(tuneMetric, gray.size(), box, ctrl);
    const double ctrl0 = haveCtrl ? tuneMetric.compute(gray, ctrl).value : 0.0;

    std::vector<std::vector<double>> val(M, std::vector<double>(K)), sc(M, std::vector<double>(K));
    std::vector<std::pair<std::string, cv::Mat>> outs;
    for (size_t m = 0; m < M; ++m) {
      Enhancer& e = *methods[m].enhancer;
      if (auto* a = dynamic_cast<AdaptiveClahe*>(&e)) a->reset();
      const auto t0 = std::chrono::steady_clock::now();
      e.prepare(gray, box);
      cv::Mat out = RoiEnhancer(e, FEATHER, CONTEXT).process(gray, regionFor(box));
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      msSum[m] += ms;
      msMax[m] = std::max(msMax[m], ms);

      std::string clipS, tileS;
      if (auto* a = dynamic_cast<AdaptiveClahe*>(&e)) {
        clipS = std::to_string(a->clip());
        tileS = std::to_string(a->tile());
      }
      if (haveCtrl) {  // same pipeline on an empty box (adaptive methods re-tune on it)
        if (auto* a = dynamic_cast<AdaptiveClahe*>(&e)) a->reset();
        e.prepare(gray, ctrl);
        cv::Mat oc = RoiEnhancer(e, FEATHER, CONTEXT).process(gray, regionFor(ctrl));
        ctrlSum[m] += tuneMetric.compute(oc, ctrl).value - ctrl0;
      }
      for (size_t k = 0; k < K; ++k) {
        VisResult r = metrics[k]->compute(out, box);
        val[m][k] = r.value;
        sc[m][k] = r.score;
        res << tg.file << ',' << box.x << ',' << box.y << ',' << box.width << ',' << box.height << ','
            << methods[m].label << ',' << metrics[k]->name() << ',' << r.value << ',' << r.score << ','
            << ms << ',' << clipS << ',' << tileS << '\n';
      }
      outs.emplace_back(methods[m].label, out);
    }
    for (size_t k = 0; k < K; ++k) {
      std::vector<double> col(M);
      for (size_t m = 0; m < M; ++m) col[m] = val[m][k];
      auto rk = rankDescending(col);
      for (size_t m = 0; m < M; ++m) {
        rankSum[m][k] += rk[m];
        scoreSum[m][k] += sc[m][k];
        improved[m][k] += val[m][k] > val[0][k] ? 1 : 0;  // methods[0] is "original"
      }
    }
    if (SAVE_MONTAGES) {
      std::string stem = fs::path(tg.file).stem().string() + "_" + std::to_string(box.x) + "_" + std::to_string(box.y);
      cv::imwrite((fs::path(OUT_DIR) / "montages" / (stem + ".png")).string(),
                  montage(outs, box, sc, metrics[0]->name()));
    }
    ++nDone;
    nCtrl += haveCtrl ? 1 : 0;
    std::cout << "[" << nDone << "/" << targets.size() << "] " << tg.file << "\n";
  }
  if (nDone == 0) return 1;

  // ---- summary ----------------------------------------------------------- //
  std::vector<size_t> order(M);
  std::iota(order.begin(), order.end(), 0);
  auto overall = [&](size_t m) {
    return std::accumulate(rankSum[m].begin(), rankSum[m].end(), 0.0) / (K * nDone);
  };
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return overall(a) < overall(b); });

  std::ofstream sum(fs::path(OUT_DIR) / "summary.csv");
  sum << "method,mean_rank";
  for (auto& mt : metrics) sum << ",rank_" << mt->name();
  for (auto& mt : metrics) sum << ",score_" << mt->name();
  for (auto& mt : metrics) sum << ",improved_frac_" << mt->name();
  sum << ",control_delta_" << tuneMetric.name() << ",mean_ms,max_ms\n";

  std::printf("\n%d targets, %zu methods, %zu metrics (adaptive methods optimize %s)\n\n", nDone, M, K,
              tuneMetric.name().c_str());
  std::printf("%-27s %6s |", "method (best first)", "rank");
  for (auto& mt : metrics) std::printf(" %13s", mt->name().c_str());
  std::printf(" | %8s | %8s %8s\n", "control", "mean ms", "max ms");
  std::printf("%-27s %6s |", "", "");
  for (size_t k = 0; k < K; ++k) std::printf(" %13s", "rank / score");
  std::printf(" | %8s |\n", "(~0 ok)");
  for (size_t m : order) {
    std::printf("%-27s %6.2f |", methods[m].label.c_str(), overall(m));
    sum << methods[m].label << ',' << overall(m);
    for (size_t k = 0; k < K; ++k) {
      std::printf("   %4.1f / %4.0f", rankSum[m][k] / nDone, scoreSum[m][k] / nDone);
      sum << ',' << rankSum[m][k] / nDone;
    }
    for (size_t k = 0; k < K; ++k) sum << ',' << scoreSum[m][k] / nDone;
    for (size_t k = 0; k < K; ++k) sum << ',' << double(improved[m][k]) / nDone;
    const double cd = nCtrl ? ctrlSum[m] / nCtrl : 0.0;
    std::printf(" | %+8.2f | %8.1f %8.1f\n", cd, msSum[m] / nDone, msMax[m]);
    sum << ',' << cd << ',' << msSum[m] / nDone << ',' << msMax[m] << '\n';
  }
  std::printf("\ncontrol = mean change in %s on an empty box (%d of %d targets had room for one)\n",
              tuneMetric.name().c_str(), nCtrl, nDone);
  std::printf("results: %s/results.csv, %s/summary.csv\n", OUT_DIR.c_str(), OUT_DIR.c_str());
  return 0;
}
