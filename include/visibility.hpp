#pragma once
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "common.hpp"
#include "regions.hpp"

namespace trace {

    struct VisResult {
        double value = 0;               // metric-specific result
        double score = 0;               // scaled score (0-100)
        double targetStat = 0;          // metric-specific target statistic
        double backgroundStat = 0;      // background statistic
        double backgroundSpread = 0;    // background variation (modified CSNR only)
    };

class VisibilityMetric {
 public:
  explicit VisibilityMetric(RegionParams regions = {}) : regions_(regions) {}
  virtual ~VisibilityMetric() = default;

  virtual std::string name() const = 0;

  // frame: any gray/BGR image, 8/16-bit or float. box: target in frame coords.
  // exclude: other people in the frame; they are masked out of the background ring.
  // Non-virtual: builds the regions once, then calls evaluate().
  VisResult compute(const cv::Mat& frame, const cv::Rect& box, const std::vector<cv::Rect>& exclude = {}) const;

  const RegionParams& regionParams() const { return regions_; }

  // Frame area this metric reads for a given box: box + gap + background ring +
  // filter padding. Enhance at least this window so target and background get
  // the same treatment (see RoiEnhancer).
  cv::Rect analysisRect(cv::Size frame, const cv::Rect& box) const {
    return makeRegions(frame, box, regions_, framePadding(frame, box)).roi;
  }

 protected:
  // roi: CV_32F in [0,1], same size as the region masks.
  virtual VisResult evaluate(const cv::Mat& roi, const Regions& r) const = 0;
  virtual double toScore(double value) const = 0;
  virtual int padding() const { return 0; }  // extra context a metric's filters need (analysis px)
  // > 0: boxes whose short (long) side exceeds this are scored on a window resized so it fits.
  // The background ring scales with the long side, so maxBoxLong is what bounds the cost.
  virtual int maxBoxShort() const { return 0; }
  virtual int maxBoxLong() const { return 0; }

  RegionParams regions_;

 private:
  double analysisScale(cv::Size frame, const cv::Rect& box) const;  // <= 1
  int framePadding(cv::Size frame, const cv::Rect& box) const;      // padding() in frame px
};

// ---- luminance-distribution metric ----------------------------------------- //
// Bhattacharyya distance between the target and background-ring intensity histograms
// (0 = same distribution, 1 = disjoint). No filtering, O(pixels): the cheapest candidate.
// Sees luminance differences (a dark person on a bright wall) but not edges or texture.
class HistSeparability final : public VisibilityMetric {
 public:
  explicit HistSeparability(int bins = 64, RegionParams r = {}) : VisibilityMetric(r), bins_(bins) {}
  std::string name() const override { return "hist_separability"; }

 protected:
  VisResult evaluate(const cv::Mat& roi, const Regions& r) const override;
  double toScore(double v) const override { return 100.0 * v; }

 private:
  int bins_;
};

// ---- modified CSNR with simplified Gabor wavelets ------------------------ //
// c(p)  = max over scales/orientations |SGW * I| / local mean   (Weber edge contrast)
// E_T, E_B = mean of the strongest q-fraction of c in target / background
// ACSNR = (E_T - E_B) / sqrt(std_B(c)^2 + cObs^2)
// Score = logistic(ACSNR; d0, slope)
struct SgwParams {
  std::vector<double> omegas{kPi / 2, kPi / 4};  // envelope s.d. 2 px and 4 px
  int orientations = 4;
  double sigma = kPi;
  int levels = 3;         // quantization levels per sign
  double cObs = 0.01;     // viewer contrast floor (0 = pure ratio)
  double q = 0.25;        // upper-tail fraction for the edge statistic
  double d0 = 2.0;        // ACSNR that maps to score 50
  double slope = 1.0;     // ACSNR per e-fold of the score curve
  double lumFloor = 0.0;  // added to local mean before dividing (keeps dark noise from exploding)

  // ---- speed options (all off = the reference metric) ----
  // quantize : 3-level kernel quantization of Yao et al. (meant for multiplier-free hardware).
  //            false = exact Gabor taps; needed for `separable`.
  // separable: filter with 1-D passes (0/90 deg separable, 45/135 deg rank 2). Exact for
  //            quantize = false, 4 orientations; ignored otherwise.
  // pyramid  : compute each coarser scale (omega0 / omega = 2, 4, ...) with the finest kernels
  //            on a pyrDown image and upsample the contrast map. Same scale, ~4x cheaper per level.
  // maxBoxShort: if > 0 and the box's short side is longer, the analysis window is resized so
  //            it equals maxBoxShort before scoring. Bounds the cost and makes the score
  //            describe the target at a fixed size, whatever its distance.
  // maxBoxLong: same, on the box's long side. The ring is 0.75 x the long side, so this caps
  //            the analysis window (tall, close people otherwise get very large windows).
  bool quantize = true;
  bool separable = false;
  bool pyramid = false;
  int maxBoxShort = 0;
  int maxBoxLong = 0;

  // All speed options on (validate with apps/metric_agreement before relying on it).
  static SgwParams fast() {
    SgwParams p;
    p.quantize = false;
    p.separable = true;
    p.pyramid = true;
    p.maxBoxShort = 48;
    p.maxBoxLong = 96;  // bounds the window for tall/close people (p99 latency)
    return p;
  }
};

class ModifiedCSNR : public VisibilityMetric {
 public:
  explicit ModifiedCSNR(SgwParams p = {}, RegionParams r = {});
  // "modified_csnr", or "modified_csnr_fast" when any speed option is on.
  std::string name() const override;

  // Per-pixel SGW Weber edge contrast of a CV_32F [0,1] image (for display/debug).
  // Virtual so a GPU backend (ModifiedCSNRCuda) or a cheaper edge measure (GradientCSNR,
  // DogCSNR) can replace the heavy part; region statistics and score curve stay shared.
  virtual cv::Mat contrastMap(const cv::Mat& grayF) const;

  const SgwParams& params() const { return p_; }

 protected:
  VisResult evaluate(const cv::Mat& roi, const Regions& r) const override;
  double toScore(double v) const override;
  int padding() const override { return 3 * radius_; }
  int maxBoxShort() const override { return p_.maxBoxShort; }
  int maxBoxLong() const override { return p_.maxBoxLong; }

 protected:
  struct Kernel {
    cv::Mat k;  // CV_32F, unit response to a unit step
    double sd;  // envelope s.d. in px
  };
  // 1-D passes for the 4 orientations of one scale (separable option):
  //   r0 = sep(x0, gy), r90 = sep(gx, y90), A = sep(sx, cy), B = sep(cx, sy)
  //   r45 = (A + B) * n45, r135 = (B - A) * n135
  struct SepScale {
    cv::Mat x0, gy, gx, y90, sx, cy, cx, sy;  // CV_32F column vectors
    double n45 = 1, n135 = 1;
  };
  // |response| maximised over orientations, divided by the local mean, for scale s of the bank.
  cv::Mat scaleContrast(const cv::Mat& img, size_t s) const;

  SgwParams p_;
  std::vector<Kernel> bank_;  // for each omega, `orientations` kernels, in that order
  std::vector<SepScale> sep_;  // per omega, filled when the separable path applies
  std::vector<int> level_;     // per omega: pyramid level it is computed at (0 = full res)
  std::vector<size_t> src_;    // per omega: which scale's kernels to use at that level
  int radius_ = 0;
};

// ---- cheaper edge measures with the same statistic ------------------------------ //
// Same region statistic and score curve as ModifiedCSNR (tail means, background spread),
// with the 8 Gabor filters replaced. Candidates for the per-frame control loop; validate
// with apps/metric_agreement. The score curve (d0, slope) was set for the Gabor version,
// so compare these by rank, not by absolute score.

// Scharr gradient magnitude / local mean, at `levels` pyramid levels (full, half, ...).
class GradientCSNR : public ModifiedCSNR {
 public:
  explicit GradientCSNR(int levels = 2, double meanSigma = 4.0, SgwParams p = {}, RegionParams r = {});
  std::string name() const override { return "gradient_csnr"; }
  cv::Mat contrastMap(const cv::Mat& grayF) const override;

 protected:
  int padding() const override;

 private:
  int levels_;
  double meanSigma_;
};

// Band-limited contrast (after Peli 1990): |G_s - G_2s| / G_4s for each s in `sigmas`,
// normalised so an ideal unit step gives 1.
class DogCSNR : public ModifiedCSNR {
 public:
  explicit DogCSNR(std::vector<double> sigmas = {1.0, 2.0}, SgwParams p = {}, RegionParams r = {});
  std::string name() const override { return "dog_csnr"; }
  cv::Mat contrastMap(const cv::Mat& grayF) const override;

 protected:
  int padding() const override;

 private:
  std::vector<double> sigmas_, gain_;
};

}  // namespace trace
