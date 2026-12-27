# Edge AI Benchmark: Project Guide

This document describes the project as tested on 27 December 2026. Start with
the [README](README.md) for a shorter setup guide. Commands below are run from
the project root unless stated otherwise.

> **Status: detector prototype; CPU/NPU model equivalence is not established.**
> Both backends retrieve and decode all three SSD outputs. The supplied ONNX
> and NBG models fail the 0.05 absolute numerical comparison on the tested
> board. Do not compare their timings as equivalent-model scores. NPU
> per-operator placement and preprocessing accuracy are unverified.

## 1. Goal and current scope

The goal is a portable C++17 benchmarking scaffold for edge AI, starting with
ONNX Runtime on a Windows or Linux CPU and STAI MPU on the STM32MP2.
It loads images, prepares tensors, invokes an inference backend, measures
latency, and exports results. Version: 0.1.0.

| Capability | Current state |
| --- | --- |
| Windows x86-64 CPU | ONNX Runtime CPU integration tested |
| Linux ARM64 CPU on STM32MP2 | Native build and ONNX Runtime CPU smoke test passed |
| Linux x86-64 | Setup script supports x86-64; no result recorded here |
| STAI MPU/NPU | OpenVX NPU engine ran the NBG model; operator placement is unverified |
| Detection output | Three SSD outputs, confidence filtering, decoding and class-agnostic NMS |
| Camera, accuracy and power measurement | Not implemented |
| Model compatibility | ONNX and NBG outputs failed the numerical comparison; preprocessing and accuracy remain unverified |

The ONNX CPU backend uses `.onnx`; the STAI NPU backend uses `.nb`. The
included `.tflite` is not used by either backend.

## 2. Quick start

### Windows

Install CMake, Ninja, a 64-bit MinGW-w64 C/C++ toolchain, curl and tar; make
them available on `PATH`. PowerShell's `Expand-Archive` is also required. The
Windows script uses the x64 ONNX Runtime package and a MinGW-compatible OpenCV.

Ensure this model file exists:

```text
models\ssd_mobilenet_v2\ssd_mobilenet_v2_fpnlite_10_256_int8.onnx
```

Then run:

```powershell
# Build OpenCV if a compatible package is not already available.
.\scripts\setup.ps1 -BuildOpenCV
.\scripts\run.ps1
```

If compatible OpenCV is already installed in
`dependencies\opencv-mingw-4.10.0`, omit `-BuildOpenCV`. For another compatible
installation, use `.\scripts\setup.ps1 -OpenCVDir C:\path\to\opencv`; add
`-SharedOpenCV` for shared libraries and put their DLLs on `PATH`. Use
`-Jobs 2` to control parallelism. OpenCV and the application must use compatible
compilers: MSVC-built C++ OpenCV libraries are not interchangeable with MinGW.

### Linux and STM32MP2

On Debian/Ubuntu or OpenSTLinux with an `apt-get` feed:

```sh
sh scripts/setup.sh --install-system
sh scripts/run.sh
```

The tested OpenSTLinux feed did not provide OpenCV development packages. On
that image, build a minimal OpenCV locally:

```sh
BUILD_JOBS=2 sh scripts/setup.sh --install-system --build-opencv
sh scripts/run.sh
```

For the NPU, review the [STAI license](https://raw.githubusercontent.com/STMicroelectronics/meta-st-x-linux-ai/cd2e2a0bca6e66b79b40f11b74436e81e7f02562/recipes-frameworks/stai-mpu/files/stai-mpu/LICENSE).
With STAI MPU 6.2.0 and its OpenVX plugin installed on ARM64, explicitly accept
it to download the matching official development headers, then rebuild:

```sh
sh scripts/setup-stai.sh --accept-st-license
sh scripts/setup.sh
sh scripts/run.sh
```

For another compatible development installation, set `STAI_MPU_ROOT` before
running setup. An incompatible header/library ABI must not be used.

`--install-system` needs root or `sudo` and installs system packages. Omit it
when the required tools and libraries are already installed. An OpenCV source
build requires several hundred MB and can take considerable time. On other
distributions install the prerequisites using the distribution's package
manager, then run `sh scripts/setup.sh`; use `--build-opencv` if necessary.

### Setup and run behavior

Setup downloads missing ONNX Runtime 1.32.0 and COCO128 files, optionally builds
OpenCV 4.10.0, configures `build-edge-ai`, builds, runs CTest, and checks
dependencies and paths. It requires internet access for missing downloads.
Incomplete pre-existing dependency or dataset directories may require manual
inspection. The scripts do not download the ONNX model.

The Linux script copies the ONNX model and, when present, the matching NBG
model from the following board model directory if they are missing in the project:

```text
/usr/local/x-linux-ai/object-detection/models/coco_ssd_mobilenet/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx
```

Otherwise supply the model yourself at the project path shown above. The
scripts expect COCO128 images in `datasets/coco128/images/train2017`. The run
scripts default to automatic backend selection, full detection, five warm-up
and ten measured iterations per image, one thread, and a timestamped output
directory. Windows and Linux use the same defaults.

## 3. Requirements and dependencies

| Requirement | Purpose |
| --- | --- |
| CMake 3.16+, CTest and Ninja | Configuration, build and tests |
| C++17 compiler | Application build; tested with GCC/MinGW |
| ONNX Runtime C++ headers and library | ONNX CPU inference; setup selects version 1.32.0 for Windows x64 or Linux x86-64/ARM64 |
| OpenCV core, imgproc and imgcodecs | Decode, resize and prepare image inputs |
| OpenSSL Crypto development library | Optional; Windows BCrypt or Linux kernel hashing is used when OpenSSL is absent |
| Model and image dataset | Required for inference; use compatible model and image inputs |
| curl, tar and archive extraction tools | Setup downloads and extracts dependencies and data |

On Linux, runtime binaries must be compatible with the target C library and
loader. The Linux script passes `ONNXRUNTIME_ROOT` to CMake for direct header and
library discovery; this avoids incorrect `lib64` references in the tested
ARM64 runtime package. Windows setup uses the runtime CMake package. The
Windows build copies `onnxruntime.dll` beside the executable. A missing shared
library can stop the executable before its dependency check runs.

Model SHA-256 uses the available provider. If hashing fails, the process returns
nonzero and records an empty hash. Optional libraries being absent do not
necessarily stop CMake from building the application: consult the configure
output and `--check-dependencies` before running inference.

## 4. Commands

The setup and run scripts above are the recommended entry points. To change the
smoke test parameters:

```powershell
.\scripts\run.ps1 -Warmup 5 -Iterations 10
.\scripts\run.ps1 -Model C:\path\to\model.onnx -Dataset C:\path\to\images -Output C:\path\to\results
.\scripts\run.ps1 -Backend onnx-cpu
```

```sh
sh scripts/run.sh --warmup 5 --iterations 10
sh scripts/run.sh --model /path/to/model.onnx --dataset /path/to/images --output /path/to/results
sh scripts/run.sh --backend onnx-cpu
sh scripts/run.sh --backend stai-npu --model models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb
sh scripts/setup.sh --help
```

Example paths must be replaced with actual paths. Linux `run.sh` appends
application options after its defaults. The Windows script exposes the
parameters shown above; use the executable directly for other options.
Automatic mode writes under `onnx-cpu` and `stai-npu` subdirectories; manual
mode writes directly in the output directory. Existing result files are
overwritten. Automatic mode compares both backends when available; on a
mismatch it still writes results and returns exit code 7.

To re-run tests or inspect the application after setup:

```powershell
cmake --build .\build-edge-ai
ctest --test-dir .\build-edge-ai --output-on-failure
.\build-edge-ai\edge-ai-benchmark.exe --list-backends
.\build-edge-ai\edge-ai-benchmark.exe --system-info
.\build-edge-ai\edge-ai-benchmark.exe --check-dependencies --model .\models\ssd_mobilenet_v2\ssd_mobilenet_v2_fpnlite_10_256_int8.onnx --dataset .\datasets\coco128\images\train2017
```

```sh
cmake --build build-edge-ai
ctest --test-dir build-edge-ai --output-on-failure
./build-edge-ai/edge-ai-benchmark --list-backends
./build-edge-ai/edge-ai-benchmark --system-info
./build-edge-ai/edge-ai-benchmark --check-dependencies --model models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx --dataset datasets/coco128/images/train2017
```

The dependency check verifies compiled features, model readability, and the
presence of filenames with supported image extensions. It does **not** load
the model, verify tensor compatibility, or decode the images.

### Application options and defaults

Run the executable with `--help` to display the current option list.

| Option | Meaning | Application default |
| --- | --- | --- |
| `--model <path>` | ONNX model, or NBG for manual STAI | Required for a benchmark |
| `--backend <auto\|onnx-cpu\|stai-npu>` | Select backends | `auto` |
| `--npu-model <path>` | NBG model in auto mode | The expected `.nb` file beside the ONNX model |
| `--dataset <directory>` | Non-recursive image directory | `./images` |
| `--output <directory>` | Export directory | `./results` |
| `--warmup <count>` | Inferences on the first image before measurement | 50 |
| `--iterations <count>` | Measured inferences **per image** | 500 |
| `--threads <count>` | ONNX intra-op threads | 1; STAI adapter currently requires 1 |
| `--mode <inference\|full>` | Measurement mode | `full`; `inference` skips SSD postprocessing |
| `--input-type <uint8\|int8>` | Tensor data type | `uint8` |
| `--layout <nhwc\|nchw>` | Tensor layout | `nhwc` |
| `--quant-scale <scale>` | INT8 quantization scale, must be positive | 1 |
| `--zero-point <integer>` | INT8 quantization zero point | 0 |
| `--bgr` | Use BGR instead of RGB | RGB |
| `--list-backends`, `--system-info`, `--check-dependencies` | Diagnostics | Off |
| `--verbose` | Enable verbose logging | Off |

The scripts default to five warm-ups and ten measured iterations per image.
Iterations are repeated for **every** image. Choose a tensor type, layout and
quantization matching the model; options alone do not establish correctness.

## 5. Implementation

### Flow

1. The CLI parses options, prints system information, initializes the selected
   backend and lists supported files in the dataset directory.
2. The image loader uses OpenCV to decode JPEG, PNG or BMP into RGB.
   Preprocessing resizes to a fixed 256 x 256 image, optionally changes RGB to
   BGR, creates a UINT8 or INT8 tensor, and arranges NHWC or NCHW data. UINT8
   pixels are copied directly; INT8 uses `round(pixel / scale + zero_point)`
   clamped to the INT8 range.
3. Warm-up uses the first sorted image and is excluded from statistics. For
   each image and measured iteration, the engine loads and preprocesses one
   image, executes inference, and in `full` mode postprocesses detections. A failed warm-up or inference
   prevents successful export. Later image load/preprocessing failures are
   counted and the engine can continue with other images.
4. The ONNX adapter uses the requested CPU thread count and graph optimizations.
   The STAI adapter requires an NBG model and checks that STAI selected the
   OpenVX NPU engine. Both return all three float outputs to shared SSD
   decoding, confidence filtering and class-agnostic NMS.
5. In automatic mode, when CPU and NPU are both available, the application
   compares every output element and final detections with an absolute
   tolerance of 0.05, stopping at the first mismatch. This is dataset-specific
   numerical evidence, not proof of graph identity or correct preprocessing.
6. The exporter writes aggregate and per-image results as CSV and JSON.

Preprocessing is configurable but model-specific normalization, quantization,
outputs and detection accuracy must be checked independently. The warm-up
image must itself be readable; the application does not search for an alternate
first image if it fails.

### Source layout

| Path | Responsibility |
| --- | --- |
| [src/main.cpp](src/main.cpp) | CLI, dependency checks and orchestration |
| [include/edge_ai](include/edge_ai) | Backend, tensor, benchmark and utility interfaces |
| [src/inference](src/inference) | ONNX CPU and optional STAI OpenVX NPU adapters |
| [src/image](src/image) | Image loading and preprocessing |
| [src/benchmark](src/benchmark) | Warm-up, timed loop, validation, SSD postprocessing and statistics |
| [src/results](src/results) | CSV and JSON export |
| [src/system](src/system) | System metadata, process metrics and model hash |
| [scripts](scripts) | Windows and Linux setup/run helpers |
| [tests](tests) | Statistics, dependency and optional ONNX discovery checks |
| [cmake/toolchains](cmake/toolchains) | AArch64 cross-toolchain template; cross-build not validated here |

## 6. Measurements and output

Inference time uses a steady clock around each backend call, including adapter
work. Aggregate statistics include minimum, maximum, arithmetic mean, median,
P90/P95/P99 (linear interpolation) and population standard deviation.
Inference FPS is `1000 / mean inference milliseconds`.

Each end-to-end sample starts before image loading and includes preprocessing,
one inference and, in `full` mode, SSD postprocessing. End-to-end FPS is
`1000 / mean end-to-end milliseconds`. Per-image values average its iterations.
Inference-only time includes all output retrieval and copying. The measured
pipeline excludes model initialization, warm-up, validation and export.

`benchmark.json` contains schema version 2, run and input metadata, stage
statistics, throughput, validation status, model hash, memory, process CPU use
and per-image measurements and detections.
`benchmark.csv` contains an aggregate row followed by a separate per-image
table. `model_sha256` is empty if all available hash providers fail.
`peak_ram_bytes` is the operating system's process peak, or null if unavailable;
in automatic mode it can include all initialized backends and validation.
Process CPU use averages the measured engine loop; 100% is one logical core.
GPU and NPU utilization are explicitly null because a verified per-device
sampling source has not been implemented.

## 7. Recorded verification and sample results

These are historical single runs of the **old first-output-only code**, not
comparable to the current full-output implementation and not hardware scores.
The raw local `results` directories are ignored and may not exist in a fresh
clone. The model SHA-256 was unavailable in those old runs.

| Item | STM32MP2 board | Windows x86-64 |
| --- | --- | --- |
| Recorded UTC | 2026-12-27 11:16:42 | 2026-12-27 11:24:54 |
| Environment | OpenSTLinux 5.0.15, ARM64, GCC 13.4.0, 2 logical CPUs | GCC 13.2.0, 12 logical CPUs |
| Images / load failures | 128 / 0 | 128 / 0 |
| Warm-up / iterations per image | 1 / 1 | 5 / 10 |
| Mean inference / median | 508.779 / 508.680 ms | 19.703 / 17.347 ms |
| P95 / P99 | 509.753 / 510.806 ms | 31.852 / 43.356 ms |
| Inference FPS | 1.965 | 50.753 |
| End-to-end FPS | 1.877 | 5.005 |

The board setup completed with four CTest checks passing. Windows standard
package discovery passed three tests; a direct-root configuration also passed
four. A test count can vary with the CMake features configured. The tests
cover selected statistics and failure behavior, dependency checks, and
conditional backend/root discovery; they do not prove model accuracy or
comprehensive benchmark correctness.

New full-output 128-image runs are documented separately for
[Windows CPU](benchmark-records/2026-12-27-windows-cpu-full.md),
[STM32MP2 CPU](benchmark-records/2026-12-27-stm32mp2-cpu-full.md), and
[STM32MP2 NPU](benchmark-records/2026-12-27-stm32mp2-npu-full.md). The NBG
failed equivalence validation, so those NPU timings are not comparable scores.

## 8. Troubleshooting

- **`onnx-cpu [not compiled]`:** Install/extract compatible ONNX Runtime,
  reconfigure and rebuild. Run `--list-backends` again; a successful build
  alone does not mean the backend was compiled.
- **Model file missing:** Copy the ONNX file to the expected location or pass
  `--model`. The setup scripts do not fetch it.
- **Dataset directory missing or empty:** Use
  `datasets/coco128/images/train2017` or pass a directory containing supported
  images directly; scanning is not recursive.
- **OpenCV unavailable or image decode fails:** Install/build a compatible
  OpenCV with core, imgproc and imgcodecs, reconfigure and rebuild. Confirm
  the image is readable and that any shared libraries can be loaded.
- **SHA-256 unavailable:** Check the Linux kernel hash API or Windows BCrypt;
  alternatively install a compatible OpenSSL development package and
  reconfigure. The application reports failure if the model cannot be hashed.
- **Automatic mode exits 7:** Inspect both result files' `model_equivalence` and
  `validation_detail`; the supplied ONNX and NBG models currently mismatch.
- **Different compiler or CMake generator in an existing build:** Use a fresh
  build directory rather than switching the existing cache in place.
- **Incomplete downloads:** Inspect the named dependency/dataset directory
  before retrying. Do not blindly overwrite existing files.
- **Memory unavailable or unexpectedly high:** The peak is process-wide and
  includes other initialized backends. Use a separate profiler for isolation.

## 9. Repository and future work

The repository allowlists source, tests, scripts, documentation and build
configuration while ignoring new top-level dependency, build, data and result
files. **Git ignore rules do not untrack files already committed**: the
repository currently tracks model and dataset files. Review their size,
licensing and distribution rights before publishing; do not assume `.gitignore`
removed them from the index or history. Review `git status` and staged changes
before committing. No credentials or board connection details are needed in
the project documentation.

Future work includes resolving the ONNX/NBG output mismatch, validating
preprocessing and accuracy against a reference dataset, proving actual NPU
operator placement, investigating GPU execution modes, adding verified
accelerator utilization sources, and conducting repeatable controlled trials.
