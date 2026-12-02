set(UPPE_TESTS
  test_bessel
  test_fft
  test_hankel
  test_propagation
  test_nonlinear
  test_dc_profile
  test_first_step
  test_kw_output
  test_simulation_smoke
  test_checkpoint
  test_nl_rows
  test_radial_adaptation
  test_radial_remesh
  test_adaptive_simulation
)

foreach(t IN LISTS UPPE_TESTS)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE uppe_core)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()

# Manual production-size timing used to validate the 6000 -> 4000 -> 3000 Hankel cost.
add_executable(bench_radial_hankel bench_radial_hankel.cpp)
target_link_libraries(bench_radial_hankel PRIVATE uppe_core)

add_test(NAME bessel COMMAND test_bessel)
add_test(NAME fft COMMAND test_fft)
add_test(NAME hankel COMMAND test_hankel)
add_test(NAME propagation COMMAND test_propagation)
add_test(NAME nonlinear COMMAND test_nonlinear)
add_test(NAME dc_profile COMMAND test_dc_profile)
add_test(NAME first_step COMMAND test_first_step)
add_test(NAME kw_output COMMAND test_kw_output)
# The data directory is passed relative to the working directory, so non-ASCII
# source paths never go through the command line.
add_test(NAME simulation_smoke COMMAND test_simulation_smoke data WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(simulation_smoke PROPERTIES TIMEOUT 1800)
add_test(NAME checkpoint COMMAND test_checkpoint data WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(checkpoint PROPERTIES TIMEOUT 1800)
add_test(NAME nl_rows COMMAND test_nl_rows data WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(nl_rows PROPERTIES TIMEOUT 1800)
add_test(NAME radial_adaptation COMMAND test_radial_adaptation)
add_test(NAME radial_remesh COMMAND test_radial_remesh)
add_test(NAME adaptive_simulation COMMAND test_adaptive_simulation data WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(adaptive_simulation PROPERTIES TIMEOUT 1800)
