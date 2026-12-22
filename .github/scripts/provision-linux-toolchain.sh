#!/usr/bin/env bash
# Install the Linux build prerequisites (CMake and a C++ toolchain) shared
# by tests, release, and GPU builds.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y build-essential cmake
