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
  // Non-virtual: builds the regions once, then calls evaluate().
  VisResult compute(const cv::Mat& frame, const cv::Rect& box) const;

  const RegionParams& regionParams() const { return regions_; }

  // Frame area this metric reads for a given box: box + gap + background ring +
  // filter padding. Enhance at least this window so target and background get
  // the same treatment (see RoiEnhancer).
  cv::Rect analysisRect(cv::Size frame, const cv::Rect& box) const {
    return makeRegions(frame, box, regions_, padding()).roi;
  }

 protected:
  // roi: CV_32F in [0,1], same size as the region masks.
  virtual VisResult evaluate(const cv::Mat& roi, const Regions& r) const = 0;
  virtual double toScore(double value) const = 0;
  virtual int padding() const { return 0; }  // extra context a metric's filters need

  RegionParams regions_;
};

// ---- simple luminance metrics ------------------------------------------- //
// Score = 100 * v / (v + halfScore): halfScore is the value that maps to 50.
class WeberContrast final : public VisibilityMetric {
 public:
  explicit WeberContrast(double halfScore = 0.10, RegionParams r = {})
      : VisibilityMetric(r), half_(halfScore) {}
  std::string name() const override { return "weber"; }

 protected:
  VisResult evaluate(const cv::Mat& roi, const Regions& r) const override;
  double toScore(double v) const override { return 100.0 * v / (v + half_); }

 private:
  double half_;
};

class MichelsonContrast final : public VisibilityMetric {
 public:
  explicit MichelsonContrast(double halfScore = 0.05, RegionParams r = {})
      : VisibilityMetric(r), half_(halfScore) {}
  std::string name() const override { return "michelson"; }

 protected:
  VisResult evaluate(const cv::Mat& roi, const Regions& r) const override;
  double toScore(double v) const override { return 100.0 * v / (v + half_); }

 private:
  double half_;
};

class RmsContrast final : public VisibilityMetric {
 public:
  explicit RmsContrast(double halfScore = 0.10, RegionParams r = {})
      : VisibilityMetric(r), half_(halfScore) {}
  std::string name() const override { return "rms"; }

 protected:
  VisResult evaluate(const cv::Mat& roi, const Regions& r) const override;
  double toScore(double v) const override { return 100.0 * v / (v + half_); }

 private:
  double half_;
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
};

class ModifiedCSNR final : public VisibilityMetric {
 public:
  explicit ModifiedCSNR(SgwParams p = {}, RegionParams r = {});
  std::string name() const override { return "modified_csnr"; }

  // Per-pixel SGW Weber edge contrast of a CV_32F [0,1] image (for display/debug).
  cv::Mat contrastMap(const cv::Mat& grayF) const;

 protected:
  VisResult evaluate(const cv::Mat& roi, const Regions& r) const override;
  double toScore(double v) const override;
  int padding() const override { return 3 * radius_; }

 private:
  struct Kernel {
    cv::Mat k;  // CV_32F, unit response to a unit step
    double sd;  // envelope s.d. in px
  };
  SgwParams p_;
  std::vector<Kernel> bank_;
  int radius_ = 0;
};

}  // namespace trace
