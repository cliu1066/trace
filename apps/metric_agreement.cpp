// Does a cheaper visibility metric make the same decisions as the reference modified CSNR?
//
// For every scene (row of the boxes file) the whole frame is enhanced with CLAHE over a grid
// of settings (clip 1..32 on a log scale x tile grids 2/4/6/8), and every metric scores the
// target on each result. Per candidate it reports:
//   rho      Spearman rank correlation with the reference over the grid (median over scenes)
//   same     fraction of scenes where it picks the same best setting as the reference
//   loss     reference score lost by using the candidate's best setting instead of the
//            reference's (0-100 score points; mean and p90 over scenes)
//   ms       time per compute() call (mean)
// Best settings are taken among settings that pass the controller's guards (noise gain <= 3,
// saturated fraction <= 1%), as the adaptive controller would.
// Acceptance used in the plan: median rho >= 0.9 and mean loss < 2 points.
//
// Usage: metric_agreement [--images DIR] [--boxes CSV] [--max-scenes N] [--csv FILE] [--only TEXT]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common.hpp"
#include "enhance.hpp"
#include "targets.hpp"
#include "visibility.hpp"

namespace fs = std::filesystem;
using namespace trace;
using clk = std::chrono::steady_clock;

struct Scene {
  std::string name;
  cv::Mat gray;
  cv::Rect box;
  std::vector<cv::Rect> exclude;  // other people in the image
};

static std::vector<Scene> loadScenes(const std::string& dir, const std::string& csv, size_t maxScenes) {
  std::vector<Scene> out;
  std::string cachedName;
  cv::Mat cached;
  for (const Target& t : readTargets(csv)) {
    if (out.size() >= maxScenes) break;
    if (t.file != cachedName) {  // several people per image: read it once
      cached = cv::imread((fs::path(dir) / t.file).string(), cv::IMREAD_UNCHANGED);
      cachedName = t.file;
      if (!cached.empty()) cached = toGray8(cached).clone();
    }
    if (cached.empty()) {
      std::cerr << "skip: cannot read " << t.file << "\n";
      continue;
    }
    Scene s{t.file, cached, clipRect(t.box, cached.size()), t.exclude};
    if (s.box.width >= 8 && s.box.height >= 8) out.push_back(s);
  }
  return out;
}

// Average ranks (ties share the mean rank), then Pearson on the ranks.
static std::vector<double> ranks(const std::vector<double>& x) {
  std::vector<size_t> idx(x.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return x[a] < x[b]; });
  std::vector<double> r(x.size());
  for (size_t i = 0; i < idx.size();) {
    size_t j = i;
    while (j + 1 < idx.size() && x[idx[j + 1]] == x[idx[i]]) ++j;
    for (size_t k = i; k <= j; ++k) r[idx[k]] = 0.5 * double(i + j);
    i = j + 1;
  }
  return r;
}

static double spearman(const std::vector<double>& a, const std::vector<double>& b) {
  const std::vector<double> ra = ranks(a), rb = ranks(b);
  const double n = double(a.size());
  const double ma = std::accumulate(ra.begin(), ra.end(), 0.0) / n, mb = std::accumulate(rb.begin(), rb.end(), 0.0) / n;
  double sab = 0, saa = 0, sbb = 0;
  for (size_t i = 0; i < ra.size(); ++i) {
    sab += (ra[i] - ma) * (rb[i] - mb);
    saa += (ra[i] - ma) * (ra[i] - ma);
    sbb += (rb[i] - mb) * (rb[i] - mb);
  }
  return saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
}

static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p / 100.0 * double(v.size() - 1) + 0.5))];
}

int main(int argc, char** argv) {
  std::string dir = "images/people_gray", csv = "images/boxes.csv", csvOut;
  std::string only;  // keep only candidates whose label contains this (the reference is always kept)
  size_t maxScenes = static_cast<size_t>(-1);
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) {
      std::cerr << "usage: metric_agreement [--images DIR] [--boxes CSV] [--max-scenes N] [--csv FILE] [--only TEXT]\n";
      return 2;
    }
    if (a == "--images") dir = argv[++i];
    else if (a == "--boxes") csv = argv[++i];
    else if (a == "--max-scenes") maxScenes = static_cast<size_t>(std::atoi(argv[++i]));
    else if (a == "--csv") csvOut = argv[++i];
    else if (a == "--only") only = argv[++i];
    else {
      std::cerr << "unknown option " << a << "\n";
      return 2;
    }
  }

  std::vector<Scene> scenes;
  try {
    scenes = loadScenes(dir, csv, maxScenes);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  if (scenes.empty()) {
    std::cerr << "no usable scenes\n";
    return 1;
  }

  // ---- metrics: [0] is the reference -------------------------------------------------- //
  struct Cand {
    std::string label;
    std::unique_ptr<VisibilityMetric> m;
  };
  std::vector<Cand> metrics;
  auto sgw = [](bool quant, bool sep, bool pyr, int maxShort) {
    SgwParams p;
    p.quantize = quant;
    p.separable = sep;
    p.pyramid = pyr;
    p.maxBoxShort = maxShort;
    return p;
  };
  metrics.push_back({"csnr (reference)", std::make_unique<ModifiedCSNR>()});
  metrics.push_back({"csnr unquantized", std::make_unique<ModifiedCSNR>(sgw(false, false, false, 0))});
  metrics.push_back({"csnr +separable", std::make_unique<ModifiedCSNR>(sgw(false, true, false, 0))});
  metrics.push_back({"csnr +pyramid", std::make_unique<ModifiedCSNR>(sgw(false, true, true, 0))});
  {
    SgwParams p = SgwParams::fast();
    p.maxBoxLong = 0;
    metrics.push_back({"csnr fast (+box<=48)", std::make_unique<ModifiedCSNR>(p)});
  }
  metrics.push_back({"csnr fast (+box<=32)", std::make_unique<ModifiedCSNR>(sgw(false, true, true, 32))});
  for (int L : {128, 96}) {  // fast() itself uses 96
    SgwParams p = SgwParams::fast();
    p.maxBoxLong = L;
    metrics.push_back({"csnr fast (+long<=" + std::to_string(L) + ")", std::make_unique<ModifiedCSNR>(p)});
  }
  metrics.push_back({"gradient_csnr", std::make_unique<GradientCSNR>()});
  metrics.push_back({"gradient_csnr box<=48", std::make_unique<GradientCSNR>(2, 4.0, sgw(true, false, false, 48))});
  metrics.push_back({"dog_csnr", std::make_unique<DogCSNR>()});
  metrics.push_back({"hist_separability", std::make_unique<HistSeparability>()});
  if (!only.empty())
    metrics.erase(std::remove_if(metrics.begin() + 1, metrics.end(),
                                 [&](const Cand& c) { return c.label.find(only) == std::string::npos; }),
                  metrics.end());
  const size_t K = metrics.size();

  std::vector<std::pair<double, int>> grid;
  for (int t : {2, 4, 6, 8})
    for (int i = 0; i <= 10; ++i) grid.push_back({std::pow(2.0, i / 2.0), t});  // clip 1 .. 32
  const size_t G = grid.size();

  std::vector<std::vector<double>> rho(K), loss(K);
  std::vector<int> same(K, 0);
  std::vector<double> msSum(K, 0);
  size_t calls = 0;
  std::ofstream out;
  if (!csvOut.empty()) {
    out.open(csvOut);
    out << "scene,box,metric,rho,same_best,loss,best_clip,best_tile\n";
  }

  FixedClahe clahe;
  cv::Mat enh;
  for (size_t si = 0; si < scenes.size(); ++si) {
    const Scene& sc = scenes[si];
    const double n0 = std::max(noiseSigma(sc.gray(sc.box)), 1e-4);
    std::vector<std::vector<double>> val(K, std::vector<double>(G)), score(K, std::vector<double>(G));
    std::vector<bool> feasible(G);
    for (size_t g = 0; g < G; ++g) {
      clahe.setParams(grid[g].first, grid[g].second);
      clahe.apply(sc.gray, enh);
      const cv::Mat ob = enh(sc.box);
      const double ng = noiseSigma(ob) / n0;
      const double sat = (cv::countNonZero(ob <= 1) + cv::countNonZero(ob >= 254)) / double(ob.total());
      feasible[g] = ng <= 3.0 && sat <= 0.01;
      for (size_t k = 0; k < K; ++k) {
        const auto t0 = clk::now();
        const VisResult r = metrics[k].m->compute(enh, sc.box, sc.exclude);
        msSum[k] += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        val[k][g] = r.value;
        score[k][g] = r.score;
      }
      ++calls;
    }
    if (std::none_of(feasible.begin(), feasible.end(), [](bool b) { return b; })) feasible.assign(G, true);
    auto argmax = [&](const std::vector<double>& v) {
      size_t b = G;
      for (size_t g = 0; g < G; ++g)
        if (feasible[g] && (b == G || v[g] > v[b])) b = g;
      return b;
    };
    const size_t bRef = argmax(val[0]);
    for (size_t k = 0; k < K; ++k) {
      const size_t b = argmax(val[k]);
      const double r = spearman(val[0], val[k]);
      const double l = score[0][bRef] - score[0][b];
      rho[k].push_back(r);
      loss[k].push_back(l);
      same[k] += b == bRef ? 1 : 0;
      if (out)
        out << sc.name << ',' << sc.box.x << ':' << sc.box.y << ',' << metrics[k].label << ',' << r << ','
            << (b == bRef) << ',' << l << ',' << grid[b].first << ',' << grid[b].second << '\n';
    }
    std::fprintf(stderr, "\r%zu/%zu scenes", si + 1, scenes.size());
  }
  std::fprintf(stderr, "\n");

  std::printf("\nmetric agreement with the reference CSNR: %zu scenes x %zu CLAHE settings\n\n", scenes.size(), G);
  std::printf("%-24s %8s %8s %7s %9s %9s %9s %8s  %s\n", "metric", "rho med", "rho p10", "same", "loss mean",
              "loss p90", "ms/call", "speedup", "verdict");
  const double refMs = msSum[0] / double(calls);
  for (size_t k = 0; k < K; ++k) {
    const double medRho = pct(rho[k], 50), meanLoss = std::accumulate(loss[k].begin(), loss[k].end(), 0.0) / double(loss[k].size());
    const double ms = msSum[k] / double(calls);
    std::printf("%-24s %8.3f %8.3f %6.0f%% %9.2f %9.2f %9.3f %7.1fx  %s\n", metrics[k].label.c_str(), medRho,
                pct(rho[k], 10), 100.0 * same[k] / double(scenes.size()), meanLoss, pct(loss[k], 90), ms, refMs / ms,
                k == 0 ? "-" : (medRho >= 0.9 && meanLoss < 2.0 ? "PASS" : "fail"));
  }
  std::printf("\nPASS = median rho >= 0.9 and mean loss < 2 score points\n");
  if (!csvOut.empty()) std::printf("per-scene data: %s\n", csvOut.c_str());
  return 0;
}
