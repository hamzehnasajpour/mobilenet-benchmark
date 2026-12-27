#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
deps="$root/dependencies"
build="$root/build-edge-ai"
opencv_prefix="$deps/opencv-linux-4.10.0"
opencv_cmake=
stai_root=${STAI_MPU_ROOT:-}
if [ -z "$stai_root" ] && [ -f "$deps/stai-mpu-6.2.0/include/stai_mpu_network.h" ]; then
    stai_root="$deps/stai-mpu-6.2.0"
fi
install_system=0
build_opencv=0
jobs=${BUILD_JOBS:-2}

usage() {
    echo "Usage: sh scripts/setup.sh [--install-system] [--build-opencv]"
    echo "  --install-system  Install system packages using apt-get."
    echo "  --build-opencv    Build a minimal static OpenCV from source."
    echo "Set BUILD_JOBS to control build parallelism (default: 2)."
    echo "Set STAI_MPU_ROOT to a compatible STAI development header directory."
}

for arg in "$@"; do
    case "$arg" in
        --install-system) install_system=1 ;;
        --build-opencv) build_opencv=1 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

case "$jobs" in
    ''|*[!0-9]*|0) echo "BUILD_JOBS must be a positive integer" >&2; exit 2 ;;
esac

if [ "$install_system" -eq 1 ]; then
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "apt-get is unavailable; install the required development packages manually." >&2
        exit 1
    fi
    if [ "$(id -u)" -eq 0 ]; then
        as_root() { "$@"; }
    elif command -v sudo >/dev/null 2>&1; then
        as_root() { sudo "$@"; }
    else
        echo "Package installation requires root or sudo." >&2
        exit 1
    fi
    as_root apt-get update
    if grep -q '^ID=openstlinux' /etc/os-release; then
        as_root apt-get install -y --no-install-recommends --no-upgrade \
            gcc g++ binutils gcc-symlinks g++-symlinks cmake ninja curl unzip
    else
        as_root apt-get install -y --no-install-recommends --no-upgrade \
            gcc g++ cmake ninja-build libopencv-dev libssl-dev curl unzip
    fi
fi

for tool in cmake ctest ninja gcc g++ curl tar unzip; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Missing required tool: $tool. Install it or use --install-system." >&2
        exit 1
    fi
done

mkdir -p "$deps" "$root/datasets" "$root/models/ssd_mobilenet_v2"
temp_file=
cleanup() {
    if [ -n "$temp_file" ]; then rm -f -- "$temp_file"; fi
}
trap cleanup EXIT HUP INT TERM

download() {
    temp_file=$(mktemp "$deps/.download.XXXXXX")
    curl -fL --retry 2 -o "$temp_file" "$1"
}

case "$(uname -m)" in
    x86_64) ort_arch=x64 ;;
    aarch64|arm64) ort_arch=aarch64 ;;
    *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac
ort_name="onnxruntime-linux-$ort_arch-1.32.0"
ort_dir="$deps/$ort_name"
ort_cmake="$ort_dir/lib/cmake/onnxruntime"
if [ ! -f "$ort_cmake/onnxruntimeConfig.cmake" ]; then
    if [ -e "$ort_dir" ]; then
        echo "Incomplete ONNX Runtime directory: $ort_dir; inspect it before retrying." >&2
        exit 1
    fi
    download "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/$ort_name.tgz"
    tar -xzf "$temp_file" -C "$deps"
    rm -f -- "$temp_file"
    temp_file=
fi

model="$root/models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx"
board_model=/usr/local/x-linux-ai/object-detection/models/coco_ssd_mobilenet/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx
if [ ! -f "$model" ]; then
    if [ -f "$board_model" ]; then
        cp -- "$board_model" "$model"
    else
        echo "Model missing: copy the ONNX model to $model" >&2
        exit 1
    fi
fi

# Keep the board's compiled STAI artifact beside the ONNX reference model so
# --backend auto can discover both without hard-coded board paths.
npu_model="$root/models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb"
board_npu_model=/usr/local/x-linux-ai/object-detection/models/coco_ssd_mobilenet/ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb
if [ ! -f "$npu_model" ] && [ -f "$board_npu_model" ]; then
    cp -- "$board_npu_model" "$npu_model"
fi
if [ ! -f "$npu_model" ]; then
    echo "STAI NBG model not found at $npu_model; CPU benchmark will still be available." >&2
fi

dataset="$root/datasets/coco128/images/train2017"
if [ ! -d "$dataset" ]; then
    if [ -e "$root/datasets/coco128" ]; then
        echo "Incomplete dataset directory: $root/datasets/coco128; inspect it before retrying." >&2
        exit 1
    fi
    download "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
    unzip -q "$temp_file" -d "$root/datasets"
    rm -f -- "$temp_file"
    temp_file=
fi

find_opencv_config() {
    opencv_cmake=
    for candidate in "$opencv_prefix/lib/cmake/opencv4" "$opencv_prefix/lib64/cmake/opencv4"; do
        if [ -f "$candidate/OpenCVConfig.cmake" ]; then
            opencv_cmake=$candidate
            break
        fi
    done
}
find_opencv_config

if [ "$build_opencv" -eq 1 ] && [ -z "$opencv_cmake" ]; then
    opencv_source="$deps/opencv-4.10.0"
    if [ ! -f "$opencv_source/CMakeLists.txt" ]; then
        if [ -e "$opencv_source" ]; then
            echo "Incomplete OpenCV source directory: $opencv_source; inspect it before retrying." >&2
            exit 1
        fi
        download "https://github.com/opencv/opencv/archive/refs/tags/4.10.0.tar.gz"
        tar -xzf "$temp_file" -C "$deps"
        rm -f -- "$temp_file"
        temp_file=
    fi
    cmake -S "$opencv_source" -B "$deps/opencv-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$opencv_prefix" \
        -DBUILD_LIST=core,imgproc,imgcodecs -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
        -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF \
        -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
        -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF -DWITH_IPP=OFF -DWITH_OPENCL=OFF \
        -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENEXR=OFF \
        -DWITH_JASPER=OFF -DWITH_AVIF=OFF -DWITH_OPENJPEG=OFF
    cmake --build "$deps/opencv-build" --target install --parallel "$jobs"
    find_opencv_config
    if [ -z "$opencv_cmake" ]; then
        echo "OpenCV installation did not provide a CMake package in $opencv_prefix" >&2
        exit 1
    fi
fi

if [ -n "$opencv_cmake" ]; then
    cmake -S "$root" -B "$build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DSTAI_MPU_ROOT=$stai_root" \
        "-DONNXRUNTIME_ROOT=$ort_dir" "-DOpenCV_DIR=$opencv_cmake"
else
    cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        "-DSTAI_MPU_ROOT=$stai_root" "-DONNXRUNTIME_ROOT=$ort_dir"
fi
cmake --build "$build" --parallel "$jobs"
ctest --test-dir "$build" --output-on-failure
"$build/edge-ai-benchmark" --check-dependencies --model "$model" --dataset "$dataset"
echo "Setup complete. Run: sh scripts/run.sh"
