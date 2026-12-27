# Windows CPU smoke test

Recorded from the console output supplied on 27 December 2026.

> Smoke-test timings only: this implementation requests only the first of the
> model's three outputs, discards it, and does not implement detector
> postprocessing. These numbers are not a complete detector benchmark or a
> reliable basis for hardware comparison.

## Configuration

| Item | Value |
| --- | --- |
| Platform / architecture | Windows / x86-64 |
| CPU model / logical cores | Not reported (`Windows CPU`) / 12 |
| Compiler | GCC 13.2.0 |
| Application | 0.1.0 |
| Backend / device | ONNX Runtime CPU / CPU |
| Model | `ssd_mobilenet_v2_fpnlite_10_256_int8.onnx` |
| Model SHA-256 | Unavailable: OpenSSL support not compiled in |
| Dataset | COCO128 default image directory |
| Input | 256 x 256, RGB, UINT8, NHWC, scale 1, zero-point 0 |
| Warm-up / measured iterations | 1 warm-up; 1 inference per image (script defaults) |
| Command | `.\scripts\run.ps1` |

## Result

| Measurement | Value |
| --- | ---: |
| Images processed | 128 |
| Load failures | 0 |
| Average inference | 19.7192 ms |
| Median inference | 16.6961 ms |
| P95 inference | 38.1823 ms |
| P99 inference | 59.7517 ms |
| Inference FPS | 50.7119 |
| End-to-end FPS | 44.385 |

The program wrote `benchmark.csv` and `benchmark.json` to the run's timestamped
`results` directory. The script does not copy those files into this record.
