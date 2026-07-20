cmake_minimum_required(VERSION 3.24)
project(ByteFlow LANGUAGES CXX)

# C++ Standard configuration
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA configuration (Optional)
option(ENABLE_CUDA "Enable CUDA support" ON)
if(ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_80") # Default target Ampere
        add_compile_definitions(BYTEFLOW_USE_CUDA)
        message(STATUS "CUDA Enabled: Building with GPU support.")
    else()
        set(ENABLE_CUDA OFF)
        message(WARNING "CUDA compiler not found. Building CPU-only.")
    endif()
endif()

# Build options
option(BUILD_TESTS "Build unit tests" ON)
option(BUILD_BENCHMARKS "Build benchmarks" ON)

# Find Dependencies
find_package(OpenBLAS)
if(OpenBLAS_FOUND)
    include_directories(${OpenBLAS_INCLUDE_DIR})
    add_compile_definitions(BYTEFLOW_USE_OPENBLAS)
    message(STATUS "OpenBLAS found. Using OpenBLAS for CPU operations.")
else()
    add_compile_definitions(BYTEFLOW_USE_FALLBACK_BLAS)
    message(WARNING "OpenBLAS not found. Using custom fallback CPU operators.")
endif()

# Include Directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Add subdirectories
add_subdirectory(src)

if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
