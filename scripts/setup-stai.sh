#!/bin/sh
set -eu

license_url=https://raw.githubusercontent.com/STMicroelectronics/meta-st-x-linux-ai/cd2e2a0bca6e66b79b40f11b74436e81e7f02562/recipes-frameworks/stai-mpu/files/stai-mpu/LICENSE
if [ "$#" -ne 1 ] || [ "$1" != "--accept-st-license" ]; then
    echo "Review the ST license: $license_url" >&2
    echo "Then run: sh scripts/setup-stai.sh --accept-st-license" >&2
    exit 2
fi
if [ "$(uname -m)" != "aarch64" ]; then
    echo "The supplied STAI headers target the STM32MP2 ARM64 runtime." >&2
    exit 1
fi
if [ ! -f /usr/lib/libstai_mpu.so.6.2.0 ] || [ ! -f /usr/lib/libstai_mpu_ovx.so.6 ]; then
    echo "Install the compatible STAI MPU 6.2.0 and OpenVX runtime packages first." >&2
    exit 1
fi

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
deps="$root/dependencies"
dest="$deps/stai-mpu-6.2.0"
headers="stai_mpu_network.h stai_mpu_wrapper.h stai_mpu_tensor.h stai_mpu_types.h stai_mpu_utils.h"
if [ -e "$dest" ]; then
    if [ ! -s "$dest/LICENSE" ]; then
        echo "Incomplete STAI directory: $dest; inspect it before retrying." >&2
        exit 1
    fi
    for file in $headers; do
        if [ ! -s "$dest/include/$file" ]; then
            echo "Incomplete STAI directory: $dest; inspect it before retrying." >&2
            exit 1
        fi
    done
    echo "STAI development files already present: $dest"
    exit 0
fi

mkdir -p "$deps"
tmp=$(mktemp -d "$deps/.stai-download.XXXXXX")
cleanup() {
    for file in $headers; do rm -f -- "$tmp/include/$file"; done
    rm -f -- "$tmp/LICENSE"
    rmdir "$tmp/include" 2>/dev/null || true
    rmdir "$tmp" 2>/dev/null || true
}
trap cleanup EXIT HUP INT TERM
mkdir "$tmp/include"
curl -fsSL --retry 2 "$license_url" -o "$tmp/LICENSE"
url=https://raw.githubusercontent.com/STMicroelectronics/meta-st-x-linux-ai/cd2e2a0bca6e66b79b40f11b74436e81e7f02562/recipes-frameworks/stai-mpu/files/stai-mpu/aarch64-npu/include
for file in $headers; do
    curl -fsSL --retry 2 "$url/$file" -o "$tmp/include/$file"
done
if [ -e "$dest" ]; then
    echo "STAI directory appeared during download: $dest; inspect it before retrying." >&2
    exit 1
fi
mv "$tmp" "$dest"
trap - EXIT HUP INT TERM
echo "STAI development files installed: $dest"
echo "Run: sh scripts/setup.sh"
