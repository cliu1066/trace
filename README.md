# Target Recognition via Adaptive Contrast Enhancement (TRACE)
The goal of the project is to apply adaptive contrast enhancement methods to improve the visibility of a target in video imagery under various illumination conditions, target-background contrast levels, and environmental conditions. The end result of the project is a real-time system that can improve target visibility by 10% per frame.

Visibility and contrast enhancement algorithms are written in C++ 17 and built with CMake. The end goal is to run all software on an NVIDIA Jetson Orin Nano, and some modules will be converted to CUDA to allow for software acceleration.

## Repo Structure
```
trace/
├── README.md               this file
├── CMakeLists.txt          build instructions for CMake
├── apps/
│   └── benchmark.cpp       benchmark test program
├── build/                  CMake build files
├── images/                 test images
│   ├── people/             
│   ├── people_annotated/   
│   └── boxes.csv
├── include/                class declarations / headers
│   ├── adaptive_clahe.hpp
│   ├── common.hpp
│   ├── enhance.hpp
│   ├── regions.hpp
│   └── visibility.hpp
├── results/
│   ├── montages/
│   ├── results.csv
│   └── summary.csv
├── src/                    class implementations
└── parse_annotations.py
```

## Tool Installation
```bash
sudo apt update
sudo apt install -y build-essential cmake git libopencv-dev python3 python3-pip pytheon3-venv
```
Setup Python (neede for script to convert annotations to csv file)
```bash
python3 -m venv ~/trace-env
source ~/trace-env/bin/activate
pip install pillow opencv-python numpy
deactivate
```

### Clone this repo
```bash
git clone https://github.com/cliu1066/trace.git
cd trace
```

### Test images: phone photos with automatic person detection
The test photos (JPEG and HEIC, taken with a phone) are in `images/people/`. The outputs generated from them (`images/people_gray/`, `images/review/`, `images/boxes_review.csv`) are gitignored and can be regenerated. The ExDark set used earlier is no longer used. Its numbers are kept in `results/archive_exdark/`, and `scripts/parse_annotations.py` remains only for annotated datasets.

```bash
source ~/trace-env/bin/activate
pip install pillow pillow-heif ultralytics opencv-python   # CPU-only torch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python3 scripts/prepare_images.py      # images/people -> images/people_gray (upright, gray, long side 1440 px)
python3 scripts/detect_people.py       # -> images/boxes.csv + images/boxes_review.csv + images/review/*.jpg
deactivate
```
`detect_people.py` scores a person only when two YOLO models agree with confidence of at least 0.5. The person must also be at least 40 px tall, away from the frame edge, and at most 30% covered by other people, and their CSNR background ring must lie mostly inside the frame. Every other detected person is **masked out of the background ring**, so crowds don't count as background. A target is dropped if less than half its ring is left after masking. Look through the contact sheets in `images/review/` before testing: green = scored (cyan = its background ring, shaded = people masked out), yellow = flagged (not scored, still masked), red = dropped. The label on each box gives the reason.

`images/boxes.csv` has the columns `filename,x,y,w,h,target`. `target=1` rows are scored. `target=0` rows are other people, used only for masking. A file without the `target` column scores every row (`include/targets.hpp`).

Most of the photos are portrait. `prepare_images.py` keeps the whole photo (portrait becomes 1080x1440, the same pixel count as a camera frame), and `latency --frame 1440x1080` pads a portrait frame to 1080x1440 (the same frame turned sideways). `--mode crop` gives exact 1440x1080 frames but cuts off the top and bottom of portrait photos.

### Build the C++ code
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Run the benchmark
```bash
./build/benchmark
```
Results will populate into the 'results/' folder, and a ranking table will display in the terminal.

### Example results output
```
method (best first)           rank | modified_csnr         weber     michelson           rms |  control |  mean ms   max ms
                                   |  rank / score  rank / score  rank / score  rank / score |  (~0 ok) |
agcwd                         4.74 |    7.3 /   23    4.1 /   72    4.1 /   72    3.5 /   90 |    +0.00 |      2.0      5.9
original                      5.00 |    7.6 /   23    4.0 /   72    4.0 /   72    4.5 /   90 |    +0.00 |      1.7      5.1
wgif_detail                   5.11 |    8.4 /   21    4.4 /   72    4.4 /   72    3.3 /   90 |    -0.03 |      3.5     11.3
gdgif_detail                  5.32 |    8.7 /   21    4.2 /   72    4.2 /   72    4.2 /   90 |    -0.03 |      4.5     18.9
adaptive_gdgif_base+clahe     5.76 |    3.1 /   30    6.6 /   67    6.6 /   67    6.8 /   89 |    +0.21 |    959.8   2874.5
adaptive_agcwd+clahe          6.02 |    5.3 /   27    6.4 /   68    6.4 /   69    6.0 /   89 |    +0.11 |    848.3   2262.6
adaptive_clahe                6.28 |    3.8 /   28    6.9 /   66    6.9 /   67    7.5 /   89 |    +0.19 |    841.0   2327.5
gdgif_base+clahe              6.62 |    7.2 /   23    6.7 /   68    6.8 /   68    5.7 /   89 |    +0.01 |      5.2     22.2
agcwd+clahe                   7.13 |    7.5 /   23    7.3 /   67    7.3 /   68    6.5 /   89 |    +0.02 |      2.5     10.9
fixed_clahe                   7.44 |    7.9 /   22    7.3 /   67    7.3 /   68    7.3 /   89 |    +0.01 |      2.5     13.1
msr                           9.06 |    4.8 /   32    9.8 /   48    9.8 /   49   11.8 /   80 |    +0.05 |      7.1     18.8
msr+clahe                     9.53 |    6.5 /   24   10.3 /   45   10.3 /   46   10.9 /   82 |    +0.01 |      8.0     22.7
```

## Algorithms
 
All enhancers are classes in `include/trace/enhance.hpp` (and `adaptive_clahe.hpp`). Methods compared by default, defined in `benchmark.cpp`:
 
| Label | What it is | Cost |
|---|---|---|
| `original` | No enhancement (baseline) | none |
| `fixed_clahe` | **CLAHE** (Contrast Limited Adaptive Histogram Equalization): equalizes contrast in small tiles, with a clip limit to stop noise blow-up. Fixed clip 2.0, 8x8 tiles | fast |
| `agcwd` | **Adaptive Gamma Correction with Weighting Distribution**: picks a brightness curve from the image's histogram, mainly lifting dark images | fast |
| `msr` | **Multi-Scale Retinex**: removes slowly varying lighting and keeps local detail (scales 8, 30, 100 px) | medium |
| `wgif_detail` | **Weighted Guided Image Filter** detail boost: splits the image into a smooth base and a detail layer, then amplifies detail without halos around edges | medium |
| `gdgif_detail` | **Gradient-Domain Guided Filter** detail boost: same idea with a gradient-aware filter | medium |
| `agcwd+clahe` | AGCWD followed by CLAHE (a `Pipeline`) | fast |
| `msr+clahe` | MSR followed by CLAHE | medium |
| `gdgif_base+clahe` | Guided-filter base layer, then CLAHE | medium |
| `adaptive_clahe` | **Adaptive CLAHE**: searches for the best clip limit and tile size by maximizing the visibility score | **slow** |
| `adaptive_agcwd+clahe` | Adaptive CLAHE after AGCWD | **slow** |
| `adaptive_gdgif_base+clahe` | Adaptive CLAHE after the guided-filter base | **slow** |
 
Notes:
 
- **Pipeline** chains any enhancers in order, so new combinations take one line.
- **Adaptive CLAHE search.** Scans clip limits 1-32 on a coarse log scale for each tile size
  (2, 4, 6, 8), then refines with a golden-section search. It rejects settings that amplify noise
  more than 3x or clip more than 1% of pixels, and prefers the smallest clip limit when scores tie.
  The search is too slow to run on every frame. In the real system it would run every N frames,
  with the chosen parameters reused in between (`prepare()` tunes, `process()` applies).
- **Enhance the window, not just the box.** Methods are applied to the target box plus its background
  ring, then blended back with a feathered edge. Enhancing only the box raises every score even when
  the box is empty, which is why the `control` column exists.

## Visibility metrics
 
All metrics are classes in `include/trace/visibility.hpp`. Each returns a raw value and a 0-100 score.
 
| Name | What it measures |
|---|---|
| `modified_csnr` | Altered **Contrast Signal-to-Noise Ratio**. Uses simplified Gabor wavelets (SGW, 4 orientations, 2 scales) to measure Weber-style local edge contrast. Compares the strongest edges inside the target to the background ring, divided by the background's spread and a viewer contrast floor. The raw value is mapped to 0-100 with a logistic curve. Based on the CSNR of Yao, Lin, Ong and Lu (ICIP 2005) |
| `weber` | Weber contrast: (target mean - background mean) / background mean |
| `michelson` | Michelson contrast: (max - min) / (max + min) between target and background means |
| `rms` | RMS contrast difference between target and background |
 
### Speed options and cheaper metrics
The reference CSNR is too slow for the CPU at 30 Hz. All `SgwParams` speed options are off by default, and `SgwParams::fast()` turns them all on:

| Option | What it does | Effect |
|---|---|---|
| `quantize = false` | exact Gabor taps instead of the 3-level quantized ones | needed for `separable`; same ranking |
| `separable` | 1-D passes (0/90 deg separable, 45/135 deg rank 2) | identical result, ~4-7x faster |
| `pyramid` | coarse scale = fine kernels on a `pyrDown` image | ~1.7x more |
| `maxBoxShort = 48` | scores a resized window when the box's short side is larger | changes absolute scores, so recalibrate `d0`/`slope` |
| `maxBoxLong = 96` | same, on the long side. The ring is 0.75 x the long side, so this bounds the window for tall, close people | p99 on the phone photos: 29.8 -> about 12-15 ms; agreement ρ 0.978 |

Alternatives with the same statistic: `GradientCSNR` (Scharr), `DogCSNR` (band-pass), and `HistSeparability` (histogram distance). Check any of them against the reference with:
```bash
./build/metric_agreement --images images/people_gray --boxes images/boxes.csv --csv results/agreement.csv
./build/latency --frame 1440x1080 --metric fast                 # fast CSNR as the reported and control metric
./build/latency --metric csnr --control fast --pre-every 10     # hybrid: fast control loop, reference score
./build/metric_agreement --only fast                            # only the candidates whose label contains "fast"
```

The modified CSNR's tunable parameters (`SgwParams` in `visibility.hpp`) include the contrast
floor `cObs`, the edge statistic fraction `q`, and the score curve (`d0`, `slope`). These were set
on test scenes and **should be recalibrated on frames from the real camera**.
 
## How scoring works
 
```
+--------------------------------------+
|   background ring                    |
|    +-----------------------------+   |
|    |  gap (ignored)              |   |
|    |   +---------------------+   |   |
|    |   |   target box        |   |   |
|    |   +---------------------+   |   |
|    +-----------------------------+   |
+--------------------------------------+
```
 
- The score compares the **target box** to the **background ring** around it. The thin **gap**
  between them is ignored so that the person's blurry outline doesn't count as background.
- Gap width is the larger of 4 px and 10% of the box's short side. Ring width is 75% of the box's
  long side. Both can be overridden through `RegionParams`.
- Other people in the frame are removed from the ring (each box grown by its own gap). Pass them
  as the `exclude` list of `VisibilityMetric::compute`, or `AdaptiveClahe::setExclusions`.
- Enhancement is applied to the box plus ring window. Scoring is done on the box and ring of the
  result.

## Checking visibility results per person
`latency --csv FILE` writes one row per frame with the person's box (`scene,x,y,w,h,frame,...`). After each person it adds a `best` row: the score at the best setting the controller accepted. The last frame can be a trial of a neighbouring setting, so the `best` row is the converged result.

The summary splits people by starting score (`--visible-score`, default 50, the midpoint of the score curve). People below it must gain +10%. People already at or above it can hardly gain (above about 91, +10% is impossible), so they only must not get worse (`--no-harm`, default 0.95).

```bash
./build/latency --metric fast --frame 1440x1080 --csv results/latency_people_fast.csv
python3 scripts/visibility_report.py --csv results/latency_people_fast.csv
```
`scripts/visibility_report.py` sorts every scored person into one of three folders in `results/visibility_report/`:
- `fail_10pct/`: enhanced, but the score rose by less than 10%.
- `pass_through/`: not enhanced, because no CLAHE setting beat the original. Before and after are the same.
- `pass_10pct/`: enhanced, and the score rose by at least 10%.

Each person has their own JPG (`<image>_person<N>.jpg`): the whole image before and after with the target boxed, the visibility scores, and a close-up. Images are never combined into a montage. A photo with several scored people has one JPG per person, because each person gets their own CLAHE setting, and those JPGs can be in different folders. `frames/<image>.jpg` shows which person is which number, and `people.csv` lists everyone with the path of their JPG.

The folders don't use the starting score. Each JPG and `people.csv` also say whether the person met the requirement above, so an already-visible person can be in `fail_10pct/` or `pass_through/` and still meet it. Use the same `--frame` as the `latency` run (default `1440x1080`, or `none`): padding moves the CLAHE tiles, which changes the "after" image. Each run replaces the JPGs in these folders.

**Pass-through.** CLAHE has no "off" setting: even clip 1.0 changes the image, and on these photos it lowered the median person's score by 8%. So the controller also gets the score of the original frame (`AdaptiveClahe::observeOriginal`; in `latency` this is the pre score, so it costs nothing). While no setting found so far beats the original by `minGain`, `bypassing()` is true and the original frame is shown. The search keeps scoring enhanced frames underneath, so it switches enhancement back on when a setting helps. On the phone photos, 126 of 211 people end showing the original. No already-visible person gets worse (68/68, up from 38/68), and 55 of 143 people who need help reach +10%. `latency --no-bypass` restores the old behaviour. The CSV has a `bypass` column, and the report puts those people in `pass_through/`.

`detect_people.py --max-h N` drops people taller than N px (close to the camera). It is off by default: the `maxBoxLong` cap bounds their cost without dropping them.

## Profiling CPU vs GPU on the Jetson
```bash
scripts/profile_jetson.sh                # clocks as in normal use
scripts/profile_jetson.sh --max-clocks   # clocks locked at maximum, restored afterwards (sudo)
```
The script builds `gpu_profile` in `build-profile/` and writes `report.txt`, `profile.csv` and `system.txt` (power mode, clocks, versions) to `results/profile/<time>/`. Other options go to `gpu_profile` (`--iters N`, `--hz F`, `--synthetic`, ...). It uses `images/people_gray`, which is gitignored: run `prepare_images.py` on the Jetson or copy the folder over. Without it, the profile uses a generated frame with made-up box sizes.

1. **Moving frames and memory access:** a round trip with no computation, for the metric windows and whole camera frames, plus CPU CLAHE for comparison.
2. **Contrast map:** upload, blur, Gabor memory access, Gabor compute, launch + sync and download, next to the CPU reference and CPU fast versions. It checks the output against the production GPU call and the CPU.
3. **Whole metric calls:** CPU and GPU, back to back and at 30 Hz.

Sections 1 and 2 compare four ways to share memory: pageable + copy (what the pipeline does now), pinned + copy, mapped (zero-copy) and managed. "Gabor memory" is the Gabor kernel with its filter maths removed, and "Gabor compute" is the full kernel minus that, so the split is an estimate.
