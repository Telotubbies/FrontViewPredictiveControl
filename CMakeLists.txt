cmake_minimum_required(VERSION 3.21)

project(FrontViewPredictiveControl
    VERSION 0.1.0
    DESCRIPTION "C++20 compute libraries and C ABI bindings for FrontViewPredictiveControl ADAS"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Shared strict warning & C++20 target options
add_library(adas_compile_options INTERFACE)
target_compile_features(adas_compile_options INTERFACE cxx_std_20)
if(MSVC)
    target_compile_options(adas_compile_options INTERFACE /W4 /WX)
else()
    target_compile_options(adas_compile_options INTERFACE -Wall -Wextra -Werror)
endif()

include(CTest)
enable_testing()

add_subdirectory(cpp/adas_core)
add_subdirectory(cpp/adas_safety)
add_subdirectory(cpp/adas_control)
add_subdirectory(cpp/adas_bindings)
