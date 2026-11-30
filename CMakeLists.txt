cmake_minimum_required(VERSION 3.18)
project(lab_core LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Python (the venv interpreter is passed via -DPython_EXECUTABLE=...)
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

# Locate nanobind via the venv's Python
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE nb_result
)
if(NOT nb_result EQUAL 0)
  message(FATAL_ERROR "Could not find nanobind cmake dir. Run: .venv/bin/pip install nanobind")
endif()
find_package(nanobind CONFIG REQUIRED)

# Build the extension
nanobind_add_module(_core NB_STATIC cpp/src/bindings.cpp)
target_include_directories(_core PRIVATE cpp/include)
target_compile_options(_core PRIVATE -Wall -Wextra)

option(LAB_NATIVE_MARCH "Enable -march=native (non-portable)" OFF)
if(LAB_NATIVE_MARCH)
  target_compile_options(_core PRIVATE -march=native)
endif()

# Optional: threads
find_package(Threads)
if(Threads_FOUND)
  target_link_libraries(_core PRIVATE Threads::Threads)
endif()

install(TARGETS _core LIBRARY DESTINATION lab)
