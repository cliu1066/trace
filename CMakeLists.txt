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
  src/adaptive_clahe.cpp)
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
