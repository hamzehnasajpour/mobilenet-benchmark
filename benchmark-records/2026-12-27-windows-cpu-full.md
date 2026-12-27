# Windows CPU: full detector smoke test

- Recorded UTC: 2026-12-27 12:47:08; one run, not a performance guarantee.
- Windows x86-64, GCC 13.2.0, 12 logical CPUs; ONNX Runtime 1.32.0.
- Model: `ssd_mobilenet_v2_fpnlite_10_256_int8.onnx`
- SHA-256: `18f7a27f0ebd2e2133f37a7ee01b6d04e9ad234a8fda456105a276f5abbcd022`
- COCO128: 128 images, zero load failures; 1 warm-up, 1 iteration per image, 1 thread.
- Full mode; 256x256 RGB, UINT8 NHWC. Model preprocessing accuracy is unverified.

| Metric | Result |
| --- | ---: |
| Mean / median inference | 22.883 / 22.532 ms |
| P95 / P99 inference | 27.863 / 31.210 ms |
| Inference FPS | 43.700 |
| Mean end-to-end | 26.246 ms |
| End-to-end FPS | 38.102 |
| Process CPU utilization | 99.160% |
| Process peak RAM | 84,385,792 bytes |

This run used the same ONNX model and settings as the
[board CPU run](2026-12-27-stm32mp2-cpu-full.md), but cross-platform output
equivalence was not checked. The [board NPU model](2026-12-27-stm32mp2-npu-full.md)
failed equivalence validation and its timing is not a comparable score.
Raw local results are ignored by Git and can be regenerated with
`.\scripts\run.ps1`; inspect them for private paths before sharing.
