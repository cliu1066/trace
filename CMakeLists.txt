cmake_minimum_required(VERSION 3.16)
project(27064_TRACE LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs photo)

# Library: visibility metrics + contrast enhancers (used by the benchmark and later the Qt app)
add_library(27064_TRACE
  src/common.cpp
  src/regions.cpp
  src/visibility.cpp
  src/enhance.cpp
  src/guided_filter.cpp
  src/adaptive_clahe.cpp)
target_include_directories(27064_TRACE PUBLIC include ${OpenCV_INCLUDE_DIRS} PRIVATE include)
target_link_libraries(27064_TRACE PUBLIC ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(27064_TRACE PRIVATE /W4)
else()
  target_compile_options(27064_TRACE PRIVATE -Wall -Wextra)
endif()

# Benchmark: runs every method x metric on a folder of images
add_executable(benchmark apps/benchmark.cpp)
target_link_libraries(benchmark PRIVATE 27064_TRACE)
