cmake_minimum_required(VERSION 3.18)
project(neon_photometry_core LANGUAGES CXX)

add_library(neon_photometry_core SHARED src/photometry_core.cpp)
target_compile_features(neon_photometry_core PRIVATE cxx_std_17)

if(MSVC)
  target_compile_options(neon_photometry_core PRIVATE /O2 /W4)
else()
  target_compile_options(neon_photometry_core PRIVATE -O3 -Wall -Wextra)
endif()

add_custom_command(
  TARGET neon_photometry_core
  POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_SOURCE_DIR}/../native"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:neon_photometry_core>"
          "${CMAKE_SOURCE_DIR}/../native/$<TARGET_FILE_NAME:neon_photometry_core>"
)
