#!/usr/bin/env bash
# One Linux build-toolchain contract for tests, release, and GPU builds:
# use GCC 14 where the distro carries it (Ubuntu 24.04+) so pinned llama.cpp
# does not depend on GCC 15's transitive includes; older Ubuntu images keep
# their working distro compiler.
set -euo pipefail
sudo apt-get update
if apt-cache show g++-14 >/dev/null 2>&1; then
  sudo apt-get install -y build-essential cmake gcc-14 g++-14
  echo "CC=gcc-14" >> "$GITHUB_ENV"
  echo "CXX=g++-14" >> "$GITHUB_ENV"
else
  sudo apt-get install -y build-essential cmake
fi
