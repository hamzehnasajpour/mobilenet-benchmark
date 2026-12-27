param(
    [switch]$BuildOpenCV,
    [switch]$SharedOpenCV,
    [string]$OpenCVDir = "",
    [ValidateRange(1, 64)][int]$Jobs = 2
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$deps = Join-Path $root "dependencies"
$build = Join-Path $root "build-edge-ai"
$opencvPrefix = Join-Path $deps "opencv-mingw-4.10.0"

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable failed with exit code $LASTEXITCODE"
    }
}

function Download-Archive {
    param([string]$Url, [string]$Suffix)
    $path = Join-Path $deps (".download-" + [guid]::NewGuid().ToString("N") + $Suffix)
    try {
        Invoke-Checked "curl.exe" @("-fLsS", "--retry", "2", "-o", $path, $Url)
        return $path
    } catch {
        Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
        throw
    }
}

$cmake = "C:\Program Files\CMake\bin\cmake.exe"
if (-not (Test-Path -LiteralPath $cmake -PathType Leaf)) {
    $cmakeCommand = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if (-not $cmakeCommand) { throw "CMake not found. Install CMake and add it to PATH." }
    $cmake = $cmakeCommand.Source
}
$ctest = Join-Path (Split-Path -Parent $cmake) "ctest.exe"
foreach ($tool in @("gcc.exe", "g++.exe", "ninja.exe", "curl.exe", "tar.exe")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Missing $tool. Install a MinGW-w64 compiler, Ninja, curl and tar, then add them to PATH."
    }
}
if (-not (Test-Path -LiteralPath $ctest -PathType Leaf)) {
    throw "CTest not found beside CMake: $ctest"
}

$datasetRoot = Join-Path $root "datasets"
$modelDir = Join-Path $root "models\ssd_mobilenet_v2"
New-Item -ItemType Directory -Force -Path $deps, $datasetRoot, $modelDir | Out-Null
$ortRoot = Join-Path $deps "onnxruntime-win-x64-1.32.0"
if (-not (Test-Path -LiteralPath $ortRoot)) {
    $archive = Download-Archive "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip" ".zip"
    try {
        Expand-Archive -LiteralPath $archive -DestinationPath $deps
    } finally {
        Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
    }
}
$ortConfig = Get-ChildItem -LiteralPath $ortRoot -Filter "onnxruntimeConfig.cmake" -File -Recurse |
    Select-Object -First 1
if (-not $ortConfig) { throw "ONNX Runtime CMake package not found in $ortRoot" }

$model = Join-Path $modelDir "ssd_mobilenet_v2_fpnlite_10_256_int8.onnx"
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "Model missing: copy the ONNX model to $model"
}

$dataset = Join-Path $datasetRoot "coco128\images\train2017"
if (-not (Test-Path -LiteralPath $dataset -PathType Container)) {
    $cocoRoot = Join-Path $datasetRoot "coco128"
    if (Test-Path -LiteralPath $cocoRoot) {
        throw "Incomplete dataset directory: $cocoRoot; inspect it before retrying."
    }
    $archive = Download-Archive "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip" ".zip"
    try {
        Expand-Archive -LiteralPath $archive -DestinationPath $datasetRoot
    } finally {
        Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
    }
}

if ($BuildOpenCV) {
    if ($OpenCVDir -or $SharedOpenCV) {
        throw "Use -BuildOpenCV without -OpenCVDir or -SharedOpenCV."
    }
    $OpenCVDir = $opencvPrefix
    if (-not (Test-Path -LiteralPath (Join-Path $opencvPrefix "OpenCVConfig.cmake") -PathType Leaf)) {
        $source = Join-Path $deps "opencv-4.10.0"
        if (-not (Test-Path -LiteralPath (Join-Path $source "CMakeLists.txt") -PathType Leaf)) {
            if (Test-Path -LiteralPath $source) {
                throw "Incomplete OpenCV source directory: $source; inspect it before retrying."
            }
            $archive = Download-Archive "https://github.com/opencv/opencv/archive/refs/tags/4.10.0.tar.gz" ".tar.gz"
            try {
                Invoke-Checked "tar.exe" @("-xzf", $archive, "-C", $deps)
            } finally {
                Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
            }
        }
        $opencvBuild = Join-Path $deps "opencv-build-windows"
        Invoke-Checked $cmake @(
            "-S", $source, "-B", $opencvBuild, "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_INSTALL_PREFIX=$opencvPrefix",
            "-DBUILD_LIST=core,imgproc,imgcodecs", "-DBUILD_SHARED_LIBS=OFF",
            "-DBUILD_TESTS=OFF", "-DBUILD_PERF_TESTS=OFF", "-DBUILD_EXAMPLES=OFF",
            "-DBUILD_opencv_apps=OFF", "-DBUILD_JAVA=OFF",
            "-DBUILD_JPEG=ON", "-DBUILD_PNG=ON", "-DBUILD_ZLIB=ON",
            "-DWITH_PROTOBUF=OFF", "-DWITH_ADE=OFF", "-DWITH_IPP=OFF", "-DWITH_OPENCL=OFF",
            "-DWITH_TIFF=OFF", "-DWITH_WEBP=OFF", "-DWITH_OPENEXR=OFF",
            "-DWITH_JASPER=OFF", "-DWITH_AVIF=OFF", "-DWITH_OPENJPEG=OFF"
        )
        Invoke-Checked $cmake @("--build", $opencvBuild, "--target", "install", "--parallel", "$Jobs")
    }
} elseif (-not $OpenCVDir) {
    $OpenCVDir = $opencvPrefix
}
if (-not (Test-Path -LiteralPath $OpenCVDir -PathType Container)) {
    throw "OpenCV not found at $OpenCVDir. Run setup.ps1 -BuildOpenCV or pass -OpenCVDir."
}

$opencvStatic = "ON"
if ($SharedOpenCV) { $opencvStatic = "OFF" }
Invoke-Checked $cmake @(
    "-S", $root, "-B", $build, "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
    "-Donnxruntime_DIR=$($ortConfig.Directory.FullName)",
    "-DOpenCV_DIR=$OpenCVDir", "-DOpenCV_STATIC=$opencvStatic"
)
Invoke-Checked $cmake @("--build", $build, "--parallel", "$Jobs")
Invoke-Checked $ctest @("--test-dir", $build, "--output-on-failure")
$exe = Join-Path $build "edge-ai-benchmark.exe"
Invoke-Checked $exe @("--check-dependencies", "--model", $model, "--dataset", $dataset)
Write-Host "Setup complete. Run: .\scripts\run.ps1"
