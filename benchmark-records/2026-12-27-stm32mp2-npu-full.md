# STM32MP2 NPU: full detector smoke test

**Not a comparable CPU/NPU score:** the supplied NBG and ONNX models failed
numerical equivalence validation on the first image. STAI selected its OpenVX
NPU engine, but per-operator placement and preprocessing accuracy are unverified.

- Recorded UTC: 2026-12-27 12:43:49; one run, not a performance guarantee.
- OpenSTLinux 5.0.15, ARM64, GCC 13.4.0, 2 logical CPUs; STAI MPU 6.2.0.
- Model: `ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb`
- SHA-256: `75936acc7fdec3e7d94728fd5260c81bc4a3523c04ba4cf249e68546dbb92cd1`
- COCO128: 128 images, zero load failures; 1 warm-up, 1 iteration per image.
- Full mode; 256x256 RGB, UINT8 NHWC. NBG input metadata reports scale
  approximately 0.007843 and zero point 127.

| Metric | Result |
| --- | ---: |
| Mean / median inference | 41.157 / 41.017 ms |
| P95 / P99 inference | 42.630 / 43.592 ms |
| Inference FPS | 24.297 |
| Mean end-to-end | 63.833 ms |
| End-to-end FPS | 15.666 |
| Process CPU utilization | 60.722% |
| Process peak RAM | 105,635,840 bytes |

The first mismatch was output 0, value 17901: 0.941406 versus 0.882812
(absolute tolerance 0.05). Both backends still ran, exported results, and the
process returned exit code 7. Peak RAM includes all initialized backends and
validation; GPU/NPU utilization is unavailable.

Board raw results: `results/auto-validation-final-20261227-124231-2613/stai-npu`.
Raw result directories are ignored by Git and may not exist on another machine.
