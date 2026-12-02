cmake_minimum_required(VERSION 3.21)
project(uppe_viewer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)

add_library(view_series STATIC series.cpp)
target_include_directories(view_series PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(view_series PUBLIC _WIN32_WINNT=0x0603 WINVER=0x0603 UNICODE _UNICODE NOMINMAX)

add_executable(uppe_view WIN32 winmain.cpp)
target_link_libraries(uppe_view PRIVATE view_series user32 gdi32)

add_executable(test_view_series test_series.cpp)
target_link_libraries(test_view_series PRIVATE view_series)
target_compile_definitions(test_view_series PRIVATE _CRT_SECURE_NO_WARNINGS)

if(MSVC)
  foreach(target view_series uppe_view test_view_series)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /fp:precise)
  endforeach()
else()
  message(FATAL_ERROR "The lightweight viewer currently targets Win32/MSVC")
endif()

enable_testing()
add_test(NAME view_series COMMAND test_view_series)
add_test(NAME view_self_check COMMAND uppe_view --self-check)
