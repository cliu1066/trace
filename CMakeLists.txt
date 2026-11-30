cmake_minimum_required(VERSION 3.16)
project(trace LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs photo)

# Library: visibility metrics + contrast enhancers (used by the benchmark and later the Qt app)
add_library(trace
  src/common.cpp
  src/regions.cpp
  src/visibility.cpp
  src/enhance.cpp
  src/adaptive_clahe.cpp
  src/targets.cpp)
target_include_directories(trace PUBLIC include ${OpenCV_INCLUDE_DIRS} PRIVATE include)
target_link_libraries(trace PUBLIC ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(trace PRIVATE /W4)
else()
  target_compile_options(trace PRIVATE -Wall -Wextra)
endif()

# Benchmark: runs every method x metric on a folder of images
add_executable(benchmark apps/benchmark.cpp)
target_link_libraries(benchmark PRIVATE trace)

# Latency test: pre score + enhancement + post score per frame (for the Jetson)
add_executable(latency apps/latency.cpp)
target_link_libraries(latency PRIVATE trace)

# Metric agreement: do the fast / alternative metrics pick the same CLAHE settings as the reference?
add_executable(metric_agreement apps/metric_agreement.cpp)
target_link_libraries(metric_agreement PRIVATE trace)

# ---- optional CUDA backend for the contrast map (Jetson GPU) ----------------------------
# cmake -S . -B build -DCMAKE_BUILD_TYPE=Release            (auto-enabled when nvcc is found)
# cmake -S . -B build -DTRACE_CUDA=OFF                      (CPU only)
# Name of the main library target above (yours may be called `trace`; change it here).
set(TRACE_LIB trace)
option(TRACE_CUDA "Build the CUDA contrast-map backend" ON)
if(TRACE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 87)  # Jetson Orin (Nano / NX / AGX)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(trace_cuda STATIC src/cuda_csnr.cpp src/cuda_csnr_kernels.cu)
    target_include_directories(trace_cuda PUBLIC include ${OpenCV_INCLUDE_DIRS})
    target_compile_features(trace_cuda PUBLIC cxx_std_17)
    target_link_libraries(trace_cuda PUBLIC ${TRACE_LIB} CUDA::cudart)
    target_compile_definitions(trace_cuda PUBLIC TRACE_HAVE_CUDA)
    target_link_libraries(latency PRIVATE trace_cuda)
    add_executable(cuda_check apps/cuda_check.cpp)
    target_link_libraries(cuda_check PRIVATE trace_cuda)
    # CPU vs GPU profile. gpu_profile_kernels.cu includes cuda_csnr_kernels.cu to time the production
    # kernels, so this target compiles the CUDA sources itself and must not link trace_cuda.
    add_executable(gpu_profile apps/gpu_profile.cpp apps/gpu_profile_kernels.cu src/cuda_csnr.cpp)
    target_compile_features(gpu_profile PRIVATE cxx_std_17)
    target_link_libraries(gpu_profile PRIVATE ${TRACE_LIB} CUDA::cudart)
    message(STATUS "TRACE: CUDA backend enabled (arch ${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(STATUS "TRACE: nvcc not found, building CPU only")
  endif()
endif()