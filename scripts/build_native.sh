#!/usr/bin/env bash
# Build the optional C++ accelerator for Linux or WSL (native/libneon_photometry_core.so).
# The Windows build_native.cmd produces a .dll, which a Linux server cannot load.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v g++ >/dev/null 2>&1; then
  echo "No C++ compiler found. Install one with:" >&2
  echo "  sudo apt update && sudo apt install -y build-essential cmake" >&2
  exit 1
fi

if command -v cmake >/dev/null 2>&1; then
  cmake -S "$PROJECT_ROOT/cpp" -B "$PROJECT_ROOT/build/linux" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$PROJECT_ROOT/build/linux"
else
  mkdir -p "$PROJECT_ROOT/native"
  g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC \
    "$PROJECT_ROOT/cpp/src/photometry_core.cpp" \
    -o "$PROJECT_ROOT/native/libneon_photometry_core.so"
fi

test -f "$PROJECT_ROOT/native/libneon_photometry_core.so"
echo "Native accelerator ready: $PROJECT_ROOT/native/libneon_photometry_core.so"
echo "Restart the server to load it."
