# STM32MP2 CPU: full detector smoke test

- Recorded UTC: 2026-12-27 12:43:41; one run, not a performance guarantee.
- OpenSTLinux 5.0.15, ARM64, GCC 13.4.0, 2 logical CPUs; ONNX Runtime 1.32.0.
- Model: `ssd_mobilenet_v2_fpnlite_10_256_int8.onnx`
- SHA-256: `18f7a27f0ebd2e2133f37a7ee01b6d04e9ad234a8fda456105a276f5abbcd022`
- COCO128: 128 images, zero load failures; 1 warm-up, 1 iteration per image, 1 thread.
- Full mode; 256x256 RGB, UINT8 NHWC. Model preprocessing accuracy is unverified.

| Metric | Result |
| --- | ---: |
| Mean / median inference | 510.324 / 510.097 ms |
| P95 / P99 inference | 511.161 / 514.185 ms |
| Inference FPS | 1.960 |
| Mean end-to-end | 535.558 ms |
| End-to-end FPS | 1.867 |
| Process CPU utilization | 99.292% |
| Process peak RAM | 105,082,880 bytes |

Automatic validation against the NBG model stopped on the first image because
outputs differed by more than 0.05; both results were exported and the process
returned exit code 7. These timings cannot establish a CPU/NPU score.
Peak RAM is process-wide and includes initialized backends and validation.
The [Windows CPU run](2026-12-27-windows-cpu-full.md) used the same ONNX model
and settings, but cross-platform outputs were not checked.

Board raw results: `results/auto-validation-final-20261227-124231-2613/onnx-cpu`.
Raw result directories are ignored by Git and may not exist on another machine.
