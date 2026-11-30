// CPU vs GPU latency profile (run it on the Jetson; scripts/profile_jetson.sh builds and runs it).
//
// Three sections, each run for every way of sharing memory between the CPU and the GPU
// (pageable+copy = what the pipeline does today, pinned+copy, mapped zero-copy, managed):
//
//   1. Moving frames and memory access. One round trip:
//        cpu write -> upload -> GPU reads every word -> GPU writes every word -> download -> cpu read
//      for the analysis windows and for whole camera frames. Nothing is computed, so this is the
//      price of getting data to and from the GPU, and of each side touching that memory.
//   2. Contrast map (the metric's heavy part) with the production CUDA kernels, split into
//        fill | upload | blur | gabor memory | gabor compute | launch+sync | download | cpu read
//      next to the CPU versions on the same window. "gabor memory" is a copy of the Gabor kernel
//      with its filter maths removed; "gabor compute" is the full kernel minus that (an estimate:
//      the two can overlap on the GPU). The means are always in device memory, as in production.
//   3. Whole metric calls (VisibilityMetric::compute) on the scored people: contrast map vs the
//      rest (masks, 8-bit to float, statistics), back to back and paced at --hz. Pacing matters:
//      the GPU and CPU lower their clocks when idle, so 30 Hz can be slower than back to back.
//
// Columns are medians (ms), so stages do not add up exactly to a total. "all" / "total" are
// medians of the measured sums; p95 and the rest are in the CSV ("gabor compute" is a difference
// of medians, so it has a single value there). In sections 1 and 2 the timed
// stages are separated by GPU syncs; the "production call" line is the same work without them.
// The CPU equivalents of "memory" and "compute" cannot be separated with timers (use perf).
//
// Usage: gpu_profile [--images DIR] [--boxes CSV] [--iters N] [--warmup N] [--hz F]
//                    [--frame WxH] [--max-scenes N] [--synthetic] [--csv FILE]
//   defaults: images/people_gray images/boxes.csv, 200 iterations, 20 warm-up, 30 Hz,
//             1440x1080, 40 scenes spread over the boxes file
//   --synthetic  use a generated frame and boxes (also the fallback when no image can be read;
//                timing hardly depends on image content, but the box sizes are made up)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common.hpp"
#include "cuda_csnr.hpp"
#include "cuda_csnr_gpu.hpp"
#include "enhance.hpp"
#include "gpu_profile.hpp"
#include "sgw_tables.hpp"
#include "targets.hpp"
#include "visibility.hpp"

namespace fs = std::filesystem;
using namespace trace;
using clk = std::chrono::steady_clock;

static double msSince(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

// ---- results ---------------------------------------------------------------- //
static double pct(std::vector<double> v, double p) {  // nearest-rank percentile
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t i = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(v.size())));
  return v[std::min(v.size() - 1, i == 0 ? 0 : i - 1)];
}

// One measured configuration: named stages, one sample per iteration.
struct Row {
  std::string section, workload, variant;
  size_t bytes = 0;  // size of the frame/window in each direction (0 = not applicable)
  std::vector<std::pair<std::string, std::vector<double>>> stages;

  void add(const std::string& stage, double ms) {
    for (auto& s : stages)
      if (s.first == stage) {
        s.second.push_back(ms);
        return;
      }
    stages.push_back({stage, {ms}});
  }
  double p(const std::string& stage, double q = 50) const {
    for (const auto& s : stages)
      if (s.first == stage) return pct(s.second, q);
    return 0;
  }
};

static void writeCsv(const std::string& path, const std::vector<Row>& rows) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << "section,workload,variant,stage,bytes,n,mean_ms,p50_ms,p95_ms,p99_ms,max_ms\n";
  for (const Row& r : rows)
    for (const auto& [stage, v] : r.stages) {
      double sum = 0;
      for (double x : v) sum += x;
      f << r.section << ',' << r.workload << ',' << r.variant << ',' << stage << ',' << r.bytes << ',' << v.size()
        << ',' << sum / static_cast<double>(v.size()) << ',' << pct(v, 50) << ',' << pct(v, 95) << ',' << pct(v, 99)
        << ',' << pct(v, 100) << '\n';
    }
}

static void printTable(const std::vector<Row>& rows, const std::vector<std::string>& cols) {
  std::printf("  %-16s", "memory");
  for (const auto& c : cols) std::printf(" %13s", c.c_str());
  std::printf("\n");
  for (const Row& r : rows) {
    std::printf("  %-16s", r.variant.c_str());
    for (const auto& c : cols) std::printf(" %13.3f", r.p(c));
    std::printf("\n");
  }
}

// ---- CPU access to a shared buffer -------------------------------------------- //
static volatile uint32_t g_sink;

static double cpuFill(void* dst, const void* src, size_t bytes) {
  const auto t = clk::now();
  std::memcpy(dst, src, bytes);
  return msSince(t);
}

static double cpuRead(const void* p, size_t bytes) {
  const uint32_t* w = static_cast<const uint32_t*>(p);
  const auto t = clk::now();
  uint32_t s = 0;
  for (size_t i = 0; i < bytes / 4; ++i) s += w[i];
  g_sink = s;
  return msSince(t);
}

// ---- metric probes -------------------------------------------------------------- //
// Any ModifiedCSNR, with contrastMap() timed and its input kept.
template <class Base>
struct Timed : Base {
  using Base::Base;
  mutable double mapMs = 0;
  mutable cv::Mat roi;
  bool keepRoi = false;
  cv::Mat contrastMap(const cv::Mat& g) const override {
    if (keepRoi) roi = g.clone();
    const auto t = clk::now();
    cv::Mat m = Base::contrastMap(g);
    mapMs = msSince(t);
    return m;
  }
};

// Opens up the CPU metric: the local-mean part on its own, and the tables the GPU uses.
struct CpuProbe : ModifiedCSNR {
  using ModifiedCSNR::ModifiedCSNR;

  // The Gaussian blurs contrastMap() does, at the same pyramid levels (pyramid not included).
  double blurMs(const cv::Mat& g) const {
    std::vector<cv::Mat> pyr{g};
    for (int l : level_)
      while (static_cast<int>(pyr.size()) <= l) {
        cv::Mat d;
        cv::pyrDown(pyr.back(), d, cv::Size(), cv::BORDER_REFLECT);
        pyr.push_back(d);
      }
    const auto t = clk::now();
    for (size_t i = 0; i < level_.size(); ++i) {
      cv::Mat mean;
      const double sd = bank_[src_[i] * static_cast<size_t>(p_.orientations)].sd;
      cv::GaussianBlur(pyr[static_cast<size_t>(level_[i])], mean, cv::Size(0, 0), 2 * sd, 0, cv::BORDER_REFLECT);
    }
    return msSince(t);
  }

  SgwTables tables() const {
    std::vector<cv::Mat> kernels;
    std::vector<double> sds;
    for (const Kernel& k : bank_) {
      kernels.push_back(k.k);
      sds.push_back(k.sd);
    }
    return buildSgwTables(kernels, sds, p_.orientations, p_.lumFloor);
  }
};

static SgwParams gpuFastParams() {  // same choice as latency --gpu --metric fast
  SgwParams p = SgwParams::fast();
  p.pyramid = false;  // CPU-only option
  return p;
}

// ---- scenes ----------------------------------------------------------------------- //
struct Scene {
  cv::Mat gray;
  cv::Rect box;
  std::vector<cv::Rect> exclude;
};

static std::vector<Scene> loadScenes(const std::string& dir, const std::string& csv, size_t maxScenes) {
  const std::vector<Target> all = readTargets(csv);
  const size_t n = std::min(maxScenes, all.size());
  std::vector<Scene> out;
  std::string cachedName;
  cv::Mat cached;
  for (size_t i = 0; i < n; ++i) {
    const Target& t = all[i * all.size() / n];  // spread over the file, not just its first images
    if (t.file != cachedName) {
      cachedName = t.file;
      cached = cv::imread((fs::path(dir) / t.file).string(), cv::IMREAD_GRAYSCALE);
    }
    if (cached.empty()) continue;
    Scene s{cached, clipRect(t.box, cached.size()), t.exclude};
    if (s.box.width >= 8 && s.box.height >= 8) out.push_back(std::move(s));
  }
  return out;
}

static std::vector<Scene> syntheticScenes(int fw, int fh) {
  cv::Mat g(fh, fw, CV_8UC1);
  cv::RNG rng(1);
  rng.fill(g, cv::RNG::NORMAL, 110, 40);
  cv::GaussianBlur(g, g, cv::Size(0, 0), 2);
  std::vector<Scene> out;
  for (int h : {60, 90, 120, 180, 300}) {
    const int w = h * 2 / 5;
    const cv::Rect b = clipRect(cv::Rect(fw / 2 - w / 2, fh / 2 - h / 2, w, h), g.size());
    if (b.width >= 8 && b.height >= 8) out.push_back({g, b, {}});
  }
  return out;
}

// ---- section 1: moving frames and memory access --------------------------------------- //
static std::vector<Row> frameRoundTrip(prof::Profiler& gpu, const std::string& name, size_t bytes, int warmup,
                                       int iters) {
  bytes = (bytes + 3) / 4 * 4;
  std::vector<uint8_t> src(bytes);
  for (size_t i = 0; i < bytes; ++i) src[i] = static_cast<uint8_t>(i * 31 + 7);
  std::vector<Row> rows;
  for (prof::Mem kind : prof::kAllMem) {
    prof::Buffer in(kind, bytes), out(kind, bytes);
    Row r{"1_frames", name, prof::memName(kind), bytes, {}};
    for (int i = -warmup; i < iters; ++i) {
      const double fill = cpuFill(in.host(), src.data(), bytes);
      auto t = clk::now();
      gpu.upload(in);
      const double up = msSince(t);
      const prof::KernelTime rd = gpu.read(in);
      const prof::KernelTime wr = gpu.write(out);
      t = clk::now();
      gpu.download(out);
      const double down = msSince(t);
      const double back = cpuRead(out.host(), bytes);
      if (i < 0) continue;
      r.add("cpu write", fill);
      r.add("upload", up);
      r.add("gpu read", rd.gpuMs);
      r.add("gpu write", wr.gpuMs);
      r.add("launch+sync", std::max(0.0, rd.wallMs + wr.wallMs - rd.gpuMs - wr.gpuMs));
      r.add("download", down);
      r.add("cpu read", back);
      r.add("total", fill + up + rd.wallMs + wr.wallMs + down + back);
    }
    rows.push_back(std::move(r));
  }

  std::printf("\n%s: %.2f MB each way\n", name.c_str(), double(bytes) / 1e6);
  printTable(rows, {"cpu write", "upload", "gpu read", "gpu write", "launch+sync", "download", "cpu read", "total"});
  std::printf("  bandwidth, GB/s (from the medians above)\n");
  for (const Row& r : rows) {
    std::printf("  %-16s", r.variant.c_str());
    for (const char* c : {"cpu write", "upload", "gpu read", "gpu write", "", "download", "cpu read"}) {
      const double ms = r.p(c);
      const bool noCopy = r.variant == "mapped" || r.variant == "managed";
      const bool isCopy = std::strcmp(c, "upload") == 0 || std::strcmp(c, "download") == 0;
      if (ms > 0 && !(noCopy && isCopy)) std::printf(" %13.1f", double(bytes) / 1e6 / ms);
      else std::printf(" %13s", "-");
    }
    std::printf("\n");
  }
  return rows;
}

// ---- section 2: contrast map ------------------------------------------------------------ //
struct MapResult {
  std::vector<Row> rows;
  double maxDiff = 0;  // profiled GPU map vs the production GPU call
  // Profiled GPU map vs the CPU with the same filters: sum |difference| / sum |CPU map|. Not the
  // maximum: in near-black areas the division by the local mean magnifies harmless rounding.
  double cpuDiff = 0;
};

static MapResult contrastMaps(const std::string& name, const cv::Mat& roi, const SgwParams& gpuParams, int warmup,
                              int iters) {
  MapResult res;
  const int W = roi.cols, H = roi.rows;
  const size_t bytes = static_cast<size_t>(W) * H * sizeof(float);
  const CpuProbe filters(gpuParams);
  const SgwTables t = filters.tables();
  prof::Profiler gpu(t.radius, t.taps, t.gaussRadius, t.gauss, t.meanOffset);
  gpu::SgwGpu production(t.radius, t.taps, t.gaussRadius, t.gauss, t.meanOffset);

  std::printf("\n%s: window %dx%d (%.0f kpx)\n", name.c_str(), W, H, W * double(H) / 1000);

  // CPU versions
  const CpuProbe cpuRef, cpuFast(SgwParams::fast());
  for (const auto& [label, m] : {std::pair<const char*, const CpuProbe*>{"CPU reference", &cpuRef},
                                 std::pair<const char*, const CpuProbe*>{"CPU fast", &cpuFast}}) {
    Row r{"2_contrast_map", name, label, bytes, {}};
    for (int i = -warmup; i < iters; ++i) {
      auto c = clk::now();
      const cv::Mat map = m->contrastMap(roi);
      const double total = msSince(c);
      const double blur = m->blurMs(roi);
      if (i < 0) continue;
      r.add("blur", blur);
      r.add("filters+rest", std::max(0.0, total - blur));
      r.add("all", total);
    }
    std::printf("  %-16s blur %.3f | filters and the rest %.3f | all %.3f ms (p95 %.3f)\n", label, r.p("blur"),
                r.p("filters+rest"), r.p("all"), r.p("all", 95));
    res.rows.push_back(std::move(r));
  }

  // The call the pipeline makes today: pageable memory, no extra syncs.
  cv::Mat expected(roi.size(), CV_32F);
  {
    Row r{"2_contrast_map", name, "GPU production call", bytes, {}};
    for (int i = -warmup; i < iters; ++i) {
      const auto c = clk::now();
      production.contrast(roi.ptr<float>(), W, H, expected.ptr<float>());
      const double ms = msSince(c);
      if (i >= 0) r.add("gpu call", ms);
    }
    std::printf("  %-16s all %.3f ms (p95 %.3f)\n\n", "GPU production", r.p("gpu call"), r.p("gpu call", 95));
    res.rows.push_back(std::move(r));
  }
  const cv::Mat cpuMap = filters.ModifiedCSNR::contrastMap(roi);

  // Same kernels, split into stages, for every kind of memory.
  std::vector<Row> split;
  for (prof::Mem kind : prof::kAllMem) {
    prof::Buffer in(kind, bytes), out(kind, bytes);
    gpu.prepare(W, H);
    Row r{"2_contrast_map", name, prof::memName(kind), bytes, {}};
    for (int i = -warmup; i < iters; ++i) {
      const double fill = cpuFill(in.host(), roi.ptr<float>(), bytes);
      const auto c = clk::now();
      gpu.upload(in);
      const double up = msSince(c);
      const prof::ContrastTime k = gpu.contrast(in, out, W, H);
      const auto d = clk::now();
      gpu.download(out);
      const double down = msSince(d);
      const double back = cpuRead(out.host(), bytes);
      if (i < 0) continue;
      r.add("fill", fill);
      r.add("upload", up);
      r.add("blur", k.blurMs);
      r.add("gabor", k.sgwMs);
      r.add("launch+sync", std::max(0.0, k.wallMs - k.blurMs - k.sgwMs));
      r.add("download", down);
      r.add("cpu read", back);
      r.add("gpu call", up + k.wallMs + down);
      r.add("all", fill + up + k.wallMs + down + back);
    }
    const cv::Mat got(H, W, CV_32F, out.host());
    res.maxDiff = std::max(res.maxDiff, cv::norm(got, expected, cv::NORM_INF));
    res.cpuDiff = std::max(res.cpuDiff, cv::norm(got, cpuMap, cv::NORM_L1) / std::max(cv::norm(cpuMap, cv::NORM_L1), 1e-9));

    // Separate loop: the extra kernel must not disturb the timings above.
    for (int i = -warmup; i < iters; ++i) {
      const double ms = gpu.sgwLoadOnly(in, out, W, H);
      if (i >= 0) r.add("gabor memory", ms);
    }
    r.add("gabor compute", std::max(0.0, r.p("gabor") - r.p("gabor memory")));
    split.push_back(std::move(r));
  }
  printTable(split, {"fill", "upload", "blur", "gabor memory", "gabor compute", "launch+sync", "download", "cpu read",
                     "gpu call", "all"});
  std::printf("  gpu call = upload to download; all = that plus the CPU filling the input and reading the result\n");
  for (Row& r : split) res.rows.push_back(std::move(r));
  return res;
}

// ---- section 3: whole metric calls ---------------------------------------------------------- //
template <class Metric>
static Row metricCalls(const std::string& label, const Metric& m, const std::vector<Scene>& scenes, double hz,
                       int warmup, int iters) {
  char pace[32];
  std::snprintf(pace, sizeof pace, hz > 0 ? "%g Hz" : "back to back", hz);
  Row r{"3_metric_call", pace, label, 0, {}};
  const auto period = std::chrono::duration_cast<clk::duration>(
      std::chrono::duration<double, std::milli>(hz > 0 ? 1000.0 / hz : 0.0));
  auto tick = clk::now();
  for (int i = -warmup; i < iters; ++i) {
    const Scene& s = scenes[static_cast<size_t>(i + warmup) % scenes.size()];
    const auto t = clk::now();
    m.compute(s.gray, s.box, s.exclude);
    const double total = msSince(t);
    if (i >= 0) {
      r.add("contrast map", m.mapMs);
      r.add("rest (CPU)", total - m.mapMs);
      r.add("total", total);
    }
    if (hz > 0) {
      tick += period;
      if (clk::now() > tick) tick = clk::now();
      else std::this_thread::sleep_until(tick);
    }
  }
  std::printf("  %-14s %-16s %13.3f %13.3f %13.3f %13.3f\n", pace, label.c_str(), r.p("contrast map"),
              r.p("rest (CPU)"), r.p("total"), r.p("total", 95));
  return r;
}

static int run(int argc, char** argv) {
  std::string dir = "images/people_gray", boxes = "images/boxes.csv", csvOut;
  int iters = 200, warmup = 20, fw = 1440, fh = 1080;
  size_t maxScenes = 40;
  double hz = 30;
  bool synthetic = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
      return argv[++i];
    };
    if (a == "--images") dir = next();
    else if (a == "--boxes") boxes = next();
    else if (a == "--iters") iters = std::max(1, std::atoi(next()));
    else if (a == "--warmup") warmup = std::max(0, std::atoi(next()));
    else if (a == "--hz") hz = std::atof(next());
    else if (a == "--max-scenes") maxScenes = static_cast<size_t>(std::max(1, std::atoi(next())));
    else if (a == "--synthetic") synthetic = true;
    else if (a == "--csv") csvOut = next();
    else if (a == "--frame") {
      if (std::sscanf(next(), "%dx%d", &fw, &fh) != 2 || fw < 64 || fh < 64)
        throw std::invalid_argument("--frame expects WxH, e.g. 1440x1080");
    } else throw std::invalid_argument("unknown option " + a);
  }
  if (!prof::Profiler::available()) throw std::runtime_error("no CUDA device found");

  std::vector<Scene> scenes;
  if (!synthetic) {
    try {
      scenes = loadScenes(dir, boxes, maxScenes);
    } catch (const std::exception& e) {
      std::cerr << e.what() << "\n";
    }
    if (scenes.empty()) std::cerr << "no readable scenes in " << dir << ": falling back to --synthetic\n";
  }
  synthetic = scenes.empty();
  if (synthetic) scenes = syntheticScenes(fw, fh);
  if (scenes.empty()) throw std::runtime_error("no usable scenes");

  const prof::DeviceInfo d = prof::Profiler::info();
  std::printf("GPU: %s | CUDA runtime %d.%d | %s | map host memory: %s | managed memory: %s (concurrent: %s)\n",
              d.name.c_str(), d.cudaVersion / 1000, d.cudaVersion / 10 % 100,
              d.integrated ? "integrated (shares DRAM with the CPU)" : "DISCRETE: not a Jetson, results will differ",
              d.canMapHost ? "yes" : "no", d.managed ? "yes" : "no", d.concurrentManaged ? "yes" : "no");
  std::printf("CPU: OpenCV %s, %d threads | %d iterations after %d warm-up | %zu scenes%s\n", CV_VERSION,
              cv::getNumThreads(), iters, warmup, scenes.size(), synthetic ? " (SYNTHETIC)" : "");
  std::printf("all times are medians in ms\n");

  // The windows the contrast map really gets: run both presets on every scene and keep them.
  Timed<ModifiedCSNR> refProbe, fastProbe(SgwParams::fast());
  refProbe.keepRoi = fastProbe.keepRoi = true;
  std::vector<cv::Mat> refRois, fastRois;
  for (const Scene& s : scenes) {
    refProbe.compute(s.gray, s.box, s.exclude);
    refRois.push_back(refProbe.roi);
    fastProbe.compute(s.gray, s.box, s.exclude);
    fastRois.push_back(fastProbe.roi);
  }
  auto byArea = [](const cv::Mat& a, const cv::Mat& b) { return a.total() < b.total(); };
  std::sort(refRois.begin(), refRois.end(), byArea);
  std::sort(fastRois.begin(), fastRois.end(), byArea);
  auto at = [](const std::vector<cv::Mat>& v, double q) { return v[static_cast<size_t>(q * double(v.size() - 1))]; };
  const cv::Mat fastMid = at(fastRois, 0.5), refMid = at(refRois, 0.5), refBig = at(refRois, 0.9);

  std::vector<Row> rows;
  auto keep = [&](std::vector<Row> more) {
    for (Row& r : more) rows.push_back(std::move(r));
  };

  std::printf("\n==== 1. moving frames and memory access (no computation) ====\n");
  {
    const SgwTables t = CpuProbe().tables();
    prof::Profiler gpu(t.radius, t.taps, t.gaussRadius, t.gauss, t.meanOffset);
    Row e{"1_frames", "empty kernel", "-", 0, {}};
    for (int i = -warmup; i < iters; ++i) {
      const prof::KernelTime k = gpu.empty();
      if (i >= 0) e.add("launch+sync", k.wallMs);
    }
    std::printf("empty kernel, launch to idle: %.3f ms (p95 %.3f): the minimum cost of any GPU call\n",
                e.p("launch+sync"), e.p("launch+sync", 95));
    rows.push_back(std::move(e));
    const size_t px = static_cast<size_t>(fw) * fh;
    keep(frameRoundTrip(gpu, "window fast (float)", fastMid.total() * sizeof(float), warmup, iters));
    keep(frameRoundTrip(gpu, "window reference (float)", refMid.total() * sizeof(float), warmup, iters));
    keep(frameRoundTrip(gpu, "camera frame (8-bit)", px, warmup, iters));
    keep(frameRoundTrip(gpu, "camera frame (float)", px * sizeof(float), warmup, iters));

    // What a GPU version of CLAHE would have to beat.
    cv::Mat frame(fh, fw, CV_8UC1), out;
    cv::RNG(2).fill(frame, cv::RNG::UNIFORM, 0, 256);
    FixedClahe clahe(2.0, 8);
    Row c{"1_frames", "camera frame (8-bit)", "CPU CLAHE", px, {}};
    for (int i = -warmup; i < iters; ++i) {
      const auto t0 = clk::now();
      clahe.apply(frame, out);
      const double ms = msSince(t0);
      if (i >= 0) c.add("total", ms);
    }
    std::printf("\nCLAHE on the CPU, camera frame: %.3f ms (p95 %.3f). Moving CLAHE to the GPU only pays off if its\n"
                "kernels plus the 8-bit camera frame's upload, download and launch+sync take less than this.\n",
                c.p("total"), c.p("total", 95));
    rows.push_back(std::move(c));
  }

  std::printf("\n==== 2. contrast map: kernel compute vs memory vs transfers ====\n");
  bool ok = true;
  for (const auto& [name, roi, params] :
       {std::make_tuple("fast metric median window", fastMid, gpuFastParams()),
        std::make_tuple("reference metric median window", refMid, SgwParams{}),
        std::make_tuple("reference metric p90 window", refBig, SgwParams{})}) {
    MapResult m = contrastMaps(name, roi, params, warmup, iters);
    const bool same = m.maxDiff <= 1e-5 && m.cpuDiff <= 1e-3;
    std::printf("  check: max difference %.2g from the production GPU call, %.2g%% average from the CPU: %s\n", m.maxDiff,
                100 * m.cpuDiff, same ? "ok" : "MISMATCH, do not trust these timings");
    ok = ok && same;
    keep(std::move(m.rows));
  }

  std::printf("\n==== 3. whole metric calls on %zu scenes ====\n", scenes.size());
  std::printf("  %-14s %-16s %13s %13s %13s %13s\n", "pace", "metric", "contrast map", "rest (CPU)", "total",
              "total p95");
  const Timed<ModifiedCSNR> cpuRef, cpuFast(SgwParams::fast());
  const Timed<ModifiedCSNRCuda> gpuRef, gpuFast(gpuFastParams());
  for (double pace : hz > 0 ? std::vector<double>{0.0, hz} : std::vector<double>{0.0}) {
    rows.push_back(metricCalls("CPU reference", cpuRef, scenes, pace, warmup, iters));
    rows.push_back(metricCalls("CPU fast", cpuFast, scenes, pace, warmup, iters));
    rows.push_back(metricCalls("GPU reference", gpuRef, scenes, pace, warmup, iters));
    rows.push_back(metricCalls("GPU fast", gpuFast, scenes, pace, warmup, iters));
  }
  std::printf("  (a frame needs two of these calls: pre and post score)\n");

  if (!csvOut.empty()) {
    writeCsv(csvOut, rows);
    std::printf("\nall stages with mean/p50/p95/p99/max: %s\n", csvOut.c_str());
  }
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "gpu_profile: " << e.what() << "\n";
    return 2;
  }
}
