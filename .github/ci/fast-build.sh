#!/usr/bin/env bash
# Run in the Linux build image, from the project root.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")/../.." && pwd)
cache="$here/.ci-cache"
jobs=${BUILD_JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || exit 2

# The driver has no dependency on the app or the model. Invalidate it on
# changes to the build recipe, compiler, SDK, Mesa or driver patches.
fingerprint() {
    {
        clang --version
        "${LLVM_CONFIG:-llvm-config}" --version
        meson --version
        ccache --version
        sha256sum "$0" "$1"
        for item in patches/mesa/*.patch patches/sdk/*.patch docker/Dockerfile docker/packages.txt; do
            if [[ -f $item ]]; then sha256sum "$item"; fi
        done
    } | sha256sum | cut -d' ' -f1
}

check_driver() {
    local dir=$1 meta="$1/PROVENANCE.txt" archive="$1/lib/libvulkan_radeon.ps5.a" expected
    [[ -s $meta && -s $archive && -s $dir/include/vulkan/vulkan.h ]] || return 1
    grep -Fxq "revision: $revision" "$meta" || return 1
    grep -Fxq "sdk: $sdk" "$meta" || return 1
    expected=$(sed -n 's/^archive sha256: //p' "$meta")
    [[ $expected =~ ^[0-9a-f]{64}$ ]] || return 1
    printf '%s  %s\n' "$expected" "$archive" | sha256sum --check --status
}

case "$1" in
  key)
    fingerprint "$2"
    ;;
  radv)
    vk=$2
    revision=$3
    sdk=$(cat "$vk/.deps/native/ps5-payload-sdk/.ps5-sdk-revision")
    dir="$vk/.deps/native/radv-release"
    saved="$cache/radv"
    if [[ -s $saved/files.sha256 ]] && check_driver "$saved" && (cd "$saved" && sha256sum --check --status files.sha256); then
        mkdir -p "$dir"
        cp -a "$saved/." "$dir/"
        echo "RADV cache verified: $revision"
    else
        echo "Compiling RADV: $revision"
        # Do not let the upstream timestamp shortcut accept an incomplete driver.
        rm -f "$dir/PROVENANCE.txt"
    fi
    mkdir -p "$cache/bin"
    printf '#!/bin/sh\nexec "%s" -j "%s" "$@"\n' "$(command -v ninja)" "$jobs" > "$cache/bin/ninja-limit"
    chmod +x "$cache/bin/ninja-limit"
    (cd "$vk" && NINJA="$cache/bin/ninja-limit" PS5_MESA_REVISION="$revision" CCACHE_DISABLE=1 bash tools/build-radv.sh release)
    check_driver "$dir" || { echo 'RADV validation failed' >&2; exit 1; }
    rm -rf -- "$saved"
    mkdir -p "$saved"
    cp -a "$dir/." "$saved/"
    (cd "$saved" && find include lib PROVENANCE.txt -type f -print0 | sort -z | xargs -0 sha256sum > files.sha256)
    ;;
  title)
    export CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
    export CCACHE_DIR="$cache/objects" CCACHE_MAXSIZE=650M CCACHE_COMPILERCHECK=content
    mkdir -p "$cache/bin" "$CCACHE_DIR"
    # Inject after the platform wrapper has supplied its target and SDK arguments.
    # This covers CMake/Ninja and the app sources compiled by hand.
    for compiler in clang clang++; do
        printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$(command -v ccache)" "$(command -v "$compiler")" > "$cache/bin/$compiler"
        chmod +x "$cache/bin/$compiler"
    done
    export PS5_CLANG_C="$cache/bin/clang" PS5_CLANG_CXX="$cache/bin/clang++"
    ccache --zero-stats
    trap 'ccache --show-stats || true' EXIT
    bash scripts/build-app.sh
    ;;
  *) exit 2 ;;
esac
