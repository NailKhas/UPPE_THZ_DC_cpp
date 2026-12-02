cmake_minimum_required(VERSION 3.21)
project(uppe_thz_dc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(UPPE_BACKEND "MKL" CACHE STRING "Numerical backend: MKL or FFTW_OPENBLAS")
set_property(CACHE UPPE_BACKEND PROPERTY STRINGS MKL FFTW_OPENBLAS)
option(UPPE_NATIVE "Optimize for the CPU of the build machine" ON)
option(UPPE_BUILD_TESTS "Build unit tests" ON)
set(UPPE_FOCUS_CM "75.0" CACHE STRING "Focal distance in cm (compile-time constant c::focus)")
set(UPPE_ZSIC_CM "56.25" CACHE STRING "Start distance of the propagation in cm (compile-time constant c::zsic)")

# Checks that ${var} is a positive number and sets ${out} to it as a C++ double literal.
function(uppe_double_literal var out)
  set(v "${${var}}")
  if(NOT v MATCHES "^[0-9]+(\\.[0-9]*)?$" OR v MATCHES "^0*(\\.0*)?$")
    message(FATAL_ERROR "${var} must be a positive number, got '${v}'")
  endif()
  if(NOT v MATCHES "\\.")
    set(v "${v}.")
  endif()
  set(${out} "${v}0" PARENT_SCOPE)
endfunction()
uppe_double_literal(UPPE_FOCUS_CM _uppe_focus_literal)
uppe_double_literal(UPPE_ZSIC_CM _uppe_zsic_literal)
message(STATUS "Focal distance: ${UPPE_FOCUS_CM} cm, start distance zsic: ${UPPE_ZSIC_CM} cm")

set(UPPE_DC_PROFILE "WINDOW" CACHE STRING
    "External DC field along z: WINDOW (10 kV/cm for 71 <= z < 76.1 cm), CONST (10 kV/cm), SIGMOID_WINDOW, SUPERGAUSS, SINE or SINE_Z0")
set_property(CACHE UPPE_DC_PROFILE PROPERTY STRINGS WINDOW CONST SIGMOID_WINDOW SUPERGAUSS SINE SINE_Z0)
if(UPPE_DC_PROFILE STREQUAL "WINDOW")
  set(_uppe_dc_profile_id 4)
elseif(UPPE_DC_PROFILE STREQUAL "CONST")
  set(_uppe_dc_profile_id 0)
elseif(UPPE_DC_PROFILE STREQUAL "SIGMOID_WINDOW")
  set(_uppe_dc_profile_id 1)
elseif(UPPE_DC_PROFILE STREQUAL "SUPERGAUSS")
  set(_uppe_dc_profile_id 2)
elseif(UPPE_DC_PROFILE STREQUAL "SINE")
  set(_uppe_dc_profile_id 3)
elseif(UPPE_DC_PROFILE STREQUAL "SINE_Z0")
  set(_uppe_dc_profile_id 5)
else()
  message(FATAL_ERROR "Unknown UPPE_DC_PROFILE '${UPPE_DC_PROFILE}' (use WINDOW, CONST, SIGMOID_WINDOW, SUPERGAUSS, SINE or SINE_Z0)")
endif()
message(STATUS "External DC field profile: ${UPPE_DC_PROFILE}")

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(uppe_core STATIC
  src/affinity.cpp
  src/blas.cpp
  src/checkpoint.cpp
  src/fft.cpp
  src/first_step.cpp
  src/grids.cpp
  src/hankel.cpp
  src/kw_output.cpp
  src/nonlinear.cpp
  src/output.cpp
  src/physics.cpp
  src/propagation.cpp
  src/radial_adaptation.cpp
  src/simulation.cpp
)
target_include_directories(uppe_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(uppe_core PUBLIC OpenMP::OpenMP_CXX)
target_compile_definitions(uppe_core PUBLIC UPPE_FOCUS_CM=${_uppe_focus_literal} UPPE_ZSIC_CM=${_uppe_zsic_literal}
                                             UPPE_DC_PROFILE=${_uppe_dc_profile_id})
# The program has to run on Windows Server 2012 R2 (Windows 8.1): the Windows headers hide newer APIs.
if(WIN32)
  target_compile_definitions(uppe_core PUBLIC _WIN32_WINNT=0x0603 WINVER=0x0603)
endif()

# The port follows the Fortran operation order and IEEE semantics, so value-changing
# floating-point optimizations (-ffast-math, /fp:fast, icx default -fp-model=fast) must stay off.
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(uppe_core PUBLIC /fp:precise)
    if(UPPE_NATIVE)
      target_compile_options(uppe_core PUBLIC /QxHost)
    endif()
  else()
    target_compile_options(uppe_core PUBLIC -fp-model=precise)
    if(UPPE_NATIVE)
      target_compile_options(uppe_core PUBLIC -xHost)
    endif()
  endif()
elseif(MSVC)
  target_compile_options(uppe_core PUBLIC /fp:precise /W3)
  if(UPPE_NATIVE)
    target_compile_options(uppe_core PUBLIC /arch:AVX2)
  endif()
else()
  target_compile_options(uppe_core PUBLIC -fno-fast-math -fno-math-errno -Wall -Wextra)
  if(UPPE_NATIVE)
    target_compile_options(uppe_core PUBLIC -march=native)
  endif()
endif()

if(UPPE_BACKEND STREQUAL "MKL")
  # Our own OpenMP loops call BLAS/FFT from many threads, so MKL itself must be sequential.
  if(NOT DEFINED MKL_THREADING)
    set(MKL_THREADING sequential)
  endif()
  if(NOT DEFINED MKL_INTERFACE)
    set(MKL_INTERFACE lp64)
  endif()
  find_package(MKL CONFIG REQUIRED)
  target_link_libraries(uppe_core PUBLIC MKL::MKL)
  target_compile_definitions(uppe_core PUBLIC UPPE_USE_MKL)
elseif(UPPE_BACKEND STREQUAL "FFTW_OPENBLAS")
  find_package(PkgConfig QUIET)

  set(_uppe_fftw_found FALSE)
  find_package(FFTW3 CONFIG QUIET)
  if(TARGET FFTW3::fftw3)
    target_link_libraries(uppe_core PUBLIC FFTW3::fftw3)
    set(_uppe_fftw_found TRUE)
  elseif(PKG_CONFIG_FOUND)
    pkg_check_modules(UPPE_FFTW3 QUIET IMPORTED_TARGET fftw3)
    if(UPPE_FFTW3_FOUND)
      target_link_libraries(uppe_core PUBLIC PkgConfig::UPPE_FFTW3)
      set(_uppe_fftw_found TRUE)
    endif()
  endif()
  if(NOT _uppe_fftw_found)
    find_path(FFTW3_INCLUDE_DIR fftw3.h)
    find_library(FFTW3_LIBRARY NAMES fftw3 libfftw3-3 fftw3-3)
    if(NOT FFTW3_INCLUDE_DIR OR NOT FFTW3_LIBRARY)
      message(FATAL_ERROR "FFTW3 (double precision) not found")
    endif()
    target_include_directories(uppe_core PUBLIC ${FFTW3_INCLUDE_DIR})
    target_link_libraries(uppe_core PUBLIC ${FFTW3_LIBRARY})
  endif()

  set(_uppe_blas_found FALSE)
  find_package(OpenBLAS CONFIG QUIET)
  if(TARGET OpenBLAS::OpenBLAS)
    target_link_libraries(uppe_core PUBLIC OpenBLAS::OpenBLAS)
    set(_uppe_blas_found TRUE)
  elseif(PKG_CONFIG_FOUND)
    pkg_check_modules(UPPE_OPENBLAS QUIET IMPORTED_TARGET openblas)
    if(UPPE_OPENBLAS_FOUND)
      target_link_libraries(uppe_core PUBLIC PkgConfig::UPPE_OPENBLAS)
      set(_uppe_blas_found TRUE)
    endif()
  endif()
  if(NOT _uppe_blas_found)
    find_path(OPENBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
    find_library(OPENBLAS_LIBRARY NAMES openblas libopenblas)
    if(NOT OPENBLAS_INCLUDE_DIR OR NOT OPENBLAS_LIBRARY)
      message(FATAL_ERROR "OpenBLAS not found")
    endif()
    target_include_directories(uppe_core PUBLIC ${OPENBLAS_INCLUDE_DIR})
    target_link_libraries(uppe_core PUBLIC ${OPENBLAS_LIBRARY})
  endif()
  target_compile_definitions(uppe_core PUBLIC UPPE_USE_OPENBLAS)
else()
  message(FATAL_ERROR "Unknown UPPE_BACKEND '${UPPE_BACKEND}' (use MKL or FFTW_OPENBLAS)")
endif()

add_executable(uppe_thz_dc src/main.cpp)
target_link_libraries(uppe_thz_dc PRIVATE uppe_core)

if(UPPE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
