#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/.." && pwd)"
out_dir="${1:-$project_dir/build}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then architectures=("$@"); else architectures=(sm_86 sm_89 sm_100 sm_120); fi
if [[ -n "${NVCC:-}" ]]; then nvcc_bin="$NVCC"
elif command -v nvcc >/dev/null 2>&1; then nvcc_bin=nvcc
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then nvcc_bin=/usr/local/cuda/bin/nvcc
else printf 'nvcc not found; set NVCC.\n' >&2; exit 127; fi
include_args=()
if [[ -n "${BOOST_ROOT:-}" ]]; then
    test -f "$BOOST_ROOT/boost/multiprecision/cpp_int.hpp" || { printf 'Invalid BOOST_ROOT.\n' >&2; exit 2; }
    boost_path="$(cd -- "$BOOST_ROOT" && pwd)"
    boost_relative="$(realpath --relative-to="$project_dir/src" "$boost_path")"
    include_args=("-I$boost_relative")
fi
mkdir -p "$out_dir"
out_dir="$(cd -- "$out_dir" && pwd)"
cd "$project_dir/src"
boost_version="$(printf '#include <boost/version.hpp>\n' | "${CXX:-c++}" "${include_args[@]}" -dM -E -x c++ - | awk '$2 == "BOOST_VERSION" {print $3}')"
if [[ ! "$boost_version" =~ ^[0-9]+$ ]] || (( boost_version < 108300 )); then
    printf 'Boost 1.83 or newer is required; set BOOST_ROOT.\n' >&2
    exit 2
fi
for arch in "${architectures[@]}"; do
    [[ "$arch" =~ ^sm_[0-9]+$ ]] || { printf 'Invalid CUDA architecture: %s\n' "$arch" >&2; exit 2; }
    "$nvcc_bin" -O3 -std=c++17 --threads 1 "-arch=$arch" --default-stream per-thread \
        "${include_args[@]}" cuda_backend.cu main.cpp -o "$out_dir/CudaPrimeProver_$arch"
done
