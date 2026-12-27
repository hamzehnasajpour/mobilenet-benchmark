# Cross-Platform Edge AI Benchmark

C++17 detector benchmark for Windows/Linux CPUs and the STM32MP2 STAI NPU engine.

For the complete project guide, including architecture, commands, results, and
limitations, see [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

> **Do not compare the supplied CPU and NPU models yet.** Both run, but their
> outputs failed the numerical equivalence check on the tested board. NPU
> operator placement and model-specific preprocessing are not fully verified.
> GPU-only and GPU+NPU inference are not implemented.

## Quick start: Windows

Run PowerShell from the project directory. Install CMake, Ninja, and a 64-bit
MinGW-w64 C/C++ compiler first, and add the compiler and Ninja to `PATH`.

1. Copy `ssd_mobilenet_v2_fpnlite_10_256_int8.onnx` into
   `models\ssd_mobilenet_v2`. See [Model and dataset](#model-and-dataset).
2. Prepare dependencies, build, and test:

   ```powershell
   .\scripts\setup.ps1
   ```

   If a compatible OpenCV C++ package is not already available in
   `dependencies\opencv-mingw-4.10.0`, build one with:

   ```powershell
   .\scripts\setup.ps1 -BuildOpenCV
   ```

3. Run a short full-detector test:

   ```powershell
   .\scripts\run.ps1
   ```

The setup script downloads missing ONNX Runtime and COCO128 files, builds the
application in `build-edge-ai`, runs the tests, and checks the model and dataset.
It does not install system tools. OpenCV must use the same compiler as the
application; MinGW and MSVC C++ libraries are not interchangeable.

## Quick start: Linux and STM32MP2

Run from the project directory. On Debian/Ubuntu or OpenSTLinux with an
`apt-get` package feed, prepare system packages, build, and test:

```sh
sh scripts/setup.sh --install-system
sh scripts/run.sh
```

On the tested OpenSTLinux image, OpenCV development packages are not available
from the configured feed. Build a minimal OpenCV from source instead:

```sh
sh scripts/setup.sh --install-system --build-opencv
sh scripts/run.sh
```

For the tested STM32MP2 NPU image, install the matching STAI 6.2.0 development
headers before running setup. Review the [ST license](https://raw.githubusercontent.com/STMicroelectronics/meta-st-x-linux-ai/cd2e2a0bca6e66b79b40f11b74436e81e7f02562/recipes-frameworks/stai-mpu/files/stai-mpu/LICENSE),
then explicitly accept it:

```sh
sh scripts/setup-stai.sh --accept-st-license
sh scripts/setup.sh
sh scripts/run.sh
```

The STAI setup script requires the board's compatible STAI 6.2.0 and OpenVX
runtime libraries. It downloads the official headers and license to ignored
`dependencies/stai-mpu-6.2.0`. If OpenCV is not yet available, use
`sh scripts/setup.sh --build-opencv` instead. For other STAI installations,
set `STAI_MPU_ROOT` to a matching development root before setup.

`--install-system` runs `apt-get update` and installs development packages using
root or `sudo`; omit it if the tools are already installed. OpenCV source builds
need several hundred MB of free space and can take a long time on the board.
Set `BUILD_JOBS` to change the default of two parallel jobs:

```sh
BUILD_JOBS=2 sh scripts/setup.sh --build-opencv
```

On other distributions, install CMake, Ninja, GCC/G++, curl, tar, unzip, and
OpenCV development files using the distribution's package manager, then run
`sh scripts/setup.sh`. The script downloads the appropriate x86-64 or ARM64 ONNX
Runtime package. The prebuilt runtime must be compatible with the target's C
library; otherwise use a compatible runtime build.

## Results and options

The run scripts use Release builds, perform five warm-up inferences and ten
measured inferences per image, and create a timestamped directory under `results`.
The Windows and Linux scripts use the same defaults and single-thread setting.
Automatic mode runs the compiled CPU backend and, when available, the STAI NPU
backend. It checks outputs against the CPU on the dataset, stopping validation
at the first mismatch. A mismatch returns exit code 7 **after** writing results;
do not use those results as equivalent-model scores. Windows examples:

```powershell
.\scripts\run.ps1 -Warmup 5 -Iterations 10
.\scripts\run.ps1 -Dataset C:\path\to\images -Output C:\path\to\results
.\scripts\run.ps1 -Backend onnx-cpu
```

Linux examples:

```sh
sh scripts/run.sh --warmup 5 --iterations 10
sh scripts/run.sh --dataset /path/to/images --output /path/to/results
sh scripts/run.sh --backend onnx-cpu
sh scripts/run.sh --backend stai-npu --model models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb
```

Replace example paths with actual paths. Automatic mode writes
`onnx-cpu/benchmark.csv`, `onnx-cpu/benchmark.json` and, when selected,
corresponding files in `stai-npu/`. Manual mode writes the files directly in
the output directory. Existing files of those names are **overwritten**.
Manually recorded smoke-test summaries are kept in
[benchmark-records](benchmark-records); the run scripts do not update them.
For future records, note the machine, model hash, dataset, software versions,
and run settings. Check the files for private paths before sharing them.

## Model and dataset

If the ONNX model is missing, supply it separately. On the STM32MP2 board it is
located at:

```text
/usr/local/x-linux-ai/object-detection/models/coco_ssd_mobilenet/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx
```

The Linux setup script copies it into
`models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx` if it is
missing and the board copy exists. On Windows or other machines, copy the file
there yourself. For example, with SSH access to the board:

```sh
scp user@BOARD:/usr/local/x-linux-ai/object-detection/models/coco_ssd_mobilenet/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx models/ssd_mobilenet_v2/
```

Replace `user@BOARD` with the actual SSH login. Setup downloads COCO128 when
`datasets/coco128` is absent. If an incomplete dependency or dataset directory
already exists, inspect it rather than relying on setup to overwrite it. The
application scans only the specified image directory, not subdirectories.
Automatic NPU selection looks for
`ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb` alongside the ONNX model.
On the STM32MP2, `scripts/setup.sh` copies that NBG file from the standard
X-LINUX-AI model directory when it is present. If it is stored elsewhere, use
`--npu-model /path/to/model.nb` (or `-NpuModel` in PowerShell). When selecting
`--backend stai-npu` directly, `--npu-model` overrides `--model`; otherwise
`--model` is treated as the NBG path.

### Compare result files from different machines

Copy the resulting `benchmark.json` files from each machine into one folder,
then run the comparison utility (Python 3, no third-party packages required):

```sh
python3 scripts/compare-results.py \
  results/stm32-cpu/benchmark.json \
  results/stm32-npu/benchmark.json \
  results/windows-cpu/benchmark.json \
  --output results/comparison.md
```

The report includes latency, FPS, relative speed and configuration warnings.
A speed ratio is descriptive, not proof of equivalent model accuracy. In
particular, the current ONNX and NBG files failed numerical output validation
on the recorded STM32MP2 run; resolve that before treating CPU-vs-NPU ratios as
an apples-to-apples model benchmark.

## Dependency details and troubleshooting

- Linux: `sh scripts/setup.sh --help` lists the setup options. The script can
  install packages on Debian/Ubuntu and OpenSTLinux, or use tools you installed
  yourself. `--build-opencv` builds OpenCV 4.10.0 (core, imgproc, imgcodecs)
  under `dependencies`; it does not replace system OpenCV.
- Windows: `.\scripts\setup.ps1 -BuildOpenCV` downloads and builds the same
  OpenCV modules using MinGW. Pass `-OpenCVDir C:\path\to\opencv` for a
  compatible existing package; add `-SharedOpenCV` for shared rather than static
  libraries. Ensure shared OpenCV DLLs are on `PATH`. `-Jobs 2` controls build
  parallelism.
- Both scripts use ONNX Runtime 1.32.0. On Windows, CMake copies
  `onnxruntime.dll` beside the executable. On Linux, ensure the runtime library
  is discoverable by the loader. A missing shared library can prevent the
  application from starting before it can display a dependency check.
  The Linux script passes `ONNXRUNTIME_ROOT` to CMake to discover headers and
  libraries directly; this also works around incorrect `lib64` paths in the
  ARM64 package's CMake metadata.
- `--check-dependencies --model <file> --dataset <directory>` checks compiled
  features, whether the model is readable, and whether supported filename
  extensions exist. It does not validate the model or decode images.
- The application computes model SHA-256 using OpenSSL when available, Windows
  BCrypt otherwise on Windows, or the Linux kernel hash API on Linux. If hashing
  is unavailable, the result records an empty hash and the run reports failure.
- If an existing build directory uses another compiler or CMake generator, use a
  fresh build directory rather than switching compilers in that directory.

## Implementation and measurement limitations

- The CPU and NBG models are distinct quantized artifacts. Their first tested
  image failed the fixed absolute output tolerance of 0.05; do not treat their
  results as equivalent until the model mismatch is resolved.
- STAI confirms the OpenVX NPU engine, but per-operator placement is not
  verified. GPU-only and GPU+NPU execution are explicitly unsupported.
- All three SSD outputs are decoded, confidence-filtered and passed through
  class-agnostic NMS. The default thresholds are 0.5 and 0.45. Accuracy,
  model-specific normalization, and cross-backend equivalence remain unverified.
- Inference timing includes fetching all outputs; end-to-end timing measures one
  image load, preprocessing, inference and postprocessing per iteration.
- GPU/NPU utilization is unavailable. CPU utilization is the average for the
  whole process during a run, with 100% representing one busy core. Peak RAM is
  process-wide and may include all initialized backends.
- Default warm-up and iteration counts are 5 and 10; iterations are repeated
  for **each** image. For a quick smoke test, explicitly use 1 and 1.
