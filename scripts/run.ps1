param(
    [ValidateRange(0, 1000000)][int]$Warmup = 5,
    [ValidateRange(1, 1000000)][int]$Iterations = 10,
    [string]$Model = "",
    [string]$Dataset = "",
    [string]$Output = "",
    [ValidateSet("auto", "onnx-cpu", "stai-npu")][string]$Backend = "auto",
    [string]$NpuModel = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "build-edge-ai\edge-ai-benchmark.exe"
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw "Executable not found: $exe. Run .\scripts\setup.ps1 first."
}
if (-not $Model) {
    $Model = Join-Path $root "models\ssd_mobilenet_v2\ssd_mobilenet_v2_fpnlite_10_256_int8.onnx"
}
if (-not $Dataset) {
    $Dataset = Join-Path $root "datasets\coco128\images\train2017"
}
if (-not $Output) {
    $Output = Join-Path $root ("results\smoke-" + (Get-Date -Format "yyyyMMdd-HHmmss") + "-$PID")
}
Write-Host "Output directory: $Output"
$arguments = @("--model", $Model, "--dataset", $Dataset, "--backend", $Backend,
    "--warmup", "$Warmup", "--iterations", "$Iterations", "--threads", "1",
    "--mode", "full", "--input-type", "uint8", "--layout", "nhwc", "--output", $Output)
if ($NpuModel) { $arguments += @("--npu-model", $NpuModel) }
& $exe @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
