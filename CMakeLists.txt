cmake_minimum_required(VERSION 3.21)
project(optlib VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(optlib_core STATIC
  cpp/src/math.cpp
  cpp/src/rng.cpp
  cpp/src/black_scholes.cpp
  cpp/src/monte_carlo.cpp
  cpp/src/binomial.cpp
  cpp/src/finite_difference.cpp
  cpp/src/implied_vol.cpp
  cpp/src/realized_vol.cpp
)
add_library(optlib::optlib ALIAS optlib_core)
target_include_directories(optlib_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>)
target_compile_features(optlib_core PUBLIC cxx_std_23)
if(MSVC)
  target_compile_options(optlib_core PRIVATE /W4 /permissive-)
else()
  target_compile_options(optlib_core PRIVATE -Wall -Wextra)
endif()

if(SKBUILD)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core bindings/module.cpp)
  target_link_libraries(_core PRIVATE optlib_core)
  install(TARGETS _core DESTINATION optlib)
endif()

option(OPTLIB_BUILD_TESTS "Build C++ tests" OFF)
if(OPTLIB_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG v2.4.12)
  FetchContent_MakeAvailable(doctest)
  enable_testing()
  add_executable(optlib_tests
    cpp/tests/test_main.cpp
    cpp/tests/test_math.cpp
    cpp/tests/test_black_scholes.cpp
    cpp/tests/test_monte_carlo.cpp
    cpp/tests/test_binomial.cpp
    cpp/tests/test_finite_difference.cpp
    cpp/tests/test_implied_vol.cpp
    cpp/tests/test_realized_vol.cpp
  )
  target_link_libraries(optlib_tests PRIVATE optlib_core doctest::doctest)
  target_compile_definitions(optlib_tests PRIVATE DOCTEST_CONFIG_USE_STD_HEADERS)
  if(MSVC)
    target_compile_options(optlib_tests PRIVATE /W4 /permissive-)
  else()
    target_compile_options(optlib_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME optlib_tests COMMAND optlib_tests)
endif()
