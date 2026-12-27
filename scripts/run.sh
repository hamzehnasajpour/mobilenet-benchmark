#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exe="$root/build-edge-ai/edge-ai-benchmark"
if [ ! -x "$exe" ]; then
    echo "Executable not found: $exe. Run sh scripts/setup.sh first." >&2
    exit 1
fi
output="$root/results/smoke-$(date +%Y%m%d-%H%M%S)-$$"
echo "Default output directory: $output (use --output to override)"
exec "$exe" \
    --model "$root/models/ssd_mobilenet_v2/ssd_mobilenet_v2_fpnlite_10_256_int8.onnx" \
    --dataset "$root/datasets/coco128/images/train2017" \
    --backend auto --warmup 5 --iterations 10 --threads 1 --mode full \
    --input-type uint8 --layout nhwc --output "$output" "$@"
