// Benchmark: run original / fixed CLAHE / adaptive CLAHE on every target in a folder of
// images, score each result with the modified CSNR visibility metric, and rank the methods.
//
// Input : IMAGE_DIR with images + BOXES_CSV ("filename,x,y,w,h" per row; one row
//         per target, several rows per image allowed; '#' lines are comments).
// REGION (see main) chooses what each method enhances: the whole frame (default,
// the deployed configuration) or a window around the target (box + background ring,
// see VisibilityMetric::analysisRect).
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
// Ranking: for each target, methods are ranked 1 = best (ties share the average rank).
// "+10%": share of targets whose 0-100 score reaches 110% of the original's.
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
    if (f.size() < 5) continue;  // extra columns (e.g. visibility, pose) are ignored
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
int main(int argc, char** argv) {
  // Usage: benchmark [image_dir [boxes_csv [out_dir]]]   (defaults = the ExDark set)
  // e.g.   benchmark images/forestpersons images/boxes_forestpersons.csv results_forestpersons
  // ------------------------------ settings ------------------------------ //
  const std::string IMAGE_DIR = argc > 1 ? argv[1] : "images/people";           // folder with the test images
  const std::string BOXES_CSV = argc > 2 ? argv[2] : "images/boxes.csv";        // filename,x,y,w,h
  const std::string OUT_DIR = argc > 3 ? argv[3] : "results";
  const bool SAVE_MONTAGES = true;

  // Frame = enhance the whole frame (deployed configuration). Window = box + background ring only.
  const EnhanceRegion REGION = EnhanceRegion::Frame;
  const bool CONTROL_CHECK = true;   // also score an empty box per target
  const int FEATHER = 16;            // px of blend outside the enhanced region
  const int CONTEXT = 16;            // extra px of context given to each enhancer
  // ---------------------------------------------------------------------- //

  // Metric: modified CSNR (also what the adaptive method optimizes).
  std::vector<std::unique_ptr<VisibilityMetric>> metrics;
  metrics.push_back(std::make_unique<ModifiedCSNR>());
  const VisibilityMetric& tuneMetric = *metrics[0];

  AdaptiveParams ap;
  ap.feather = FEATHER;
  ap.context = CONTEXT;
  ap.region = REGION;

  // Methods to compare (methods[0] must be "original": it is the reference for the
  // "improved" counts).
  std::vector<Method> methods;
  methods.push_back({"original", std::make_unique<NoEnhance>()});
  methods.push_back({"fixed_clahe", std::make_unique<FixedClahe>(2.0, 8)});
  methods.push_back({"adaptive_clahe", std::make_unique<AdaptiveClahe>(tuneMetric, ap)});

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

  const double TARGET_GAIN = 1.10;  // requirement: score >= 1.10 x original (0-100 score)
  const size_t M = methods.size(), K = metrics.size();
  std::vector<int> reach10(M, 0);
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

    // Apply an enhancer per REGION. For Window/Box the result is blended back into the frame.
    auto enhance = [&](Enhancer& e, const cv::Rect& b) {
      cv::Mat o;
      if (REGION == EnhanceRegion::Frame) {
        e.apply(gray, o);
      } else {
        const cv::Rect r = REGION == EnhanceRegion::Window ? tuneMetric.analysisRect(gray.size(), b) : b;
        o = RoiEnhancer(e, FEATHER, CONTEXT).process(gray, r);
      }
      return o;
    };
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
      cv::Mat out = enhance(e, box);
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
        cv::Mat oc = enhance(e, ctrl);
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
    for (size_t m = 0; m < M; ++m) reach10[m] += sc[m][0] >= TARGET_GAIN * sc[0][0] ? 1 : 0;  // score of metric 0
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
  sum << ",frac_score_ge_110pct_of_original,control_delta_" << tuneMetric.name() << ",mean_ms,max_ms\n";

  std::printf("\n%d targets, %zu methods, enhancing the %s (adaptive method optimizes %s)\n\n", nDone, M,
              REGION == EnhanceRegion::Frame ? "whole frame" : REGION == EnhanceRegion::Window ? "box + ring window" : "box only",
              tuneMetric.name().c_str());
  std::printf("%-27s %6s |", "method (best first)", "rank");
  for (auto& mt : metrics) std::printf(" %13s", mt->name().c_str());
  std::printf(" | %7s | %8s | %8s %8s\n", "+10%", "control", "mean ms", "max ms");
  std::printf("%-27s %6s |", "", "");
  for (size_t k = 0; k < K; ++k) std::printf(" %13s", "rank / score");
  std::printf(" | %7s | %8s |\n", "(targets)", "(~0 ok)");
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
    std::printf(" | %6.1f%% | %+8.2f | %8.1f %8.1f\n", 100.0 * reach10[m] / nDone, cd, msSum[m] / nDone, msMax[m]);
    sum << ',' << double(reach10[m]) / nDone << ',' << cd << ',' << msSum[m] / nDone << ',' << msMax[m] << '\n';
  }
  std::printf("\n+10%% = share of targets whose 0-100 score is >= %.0f%% of the original's (requirement)\n", 100 * TARGET_GAIN);
  std::printf("control = mean change in %s on an empty box (%d of %d targets had room for one)\n",
              tuneMetric.name().c_str(), nCtrl, nDone);
  std::printf("results: %s/results.csv, %s/summary.csv\n", OUT_DIR.c_str(), OUT_DIR.c_str());
  return 0;
}
