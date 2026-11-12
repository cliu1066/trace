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

### Import dataset with annotations
The current project uses the "People" folder from the ExDARK (https://github.com/cs-chan/Exclusively-Dark-Image-Dataset)

### Run the Python script to populate bounding box csv file
```bash
source ~/trace-env/bin/activate
python3 parse_annotations.py
deactivate
```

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
- Enhancement is applied to the box plus ring window. Scoring is done on the box and ring of the
  result.