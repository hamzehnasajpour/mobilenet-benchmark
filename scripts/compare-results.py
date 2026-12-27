#!/usr/bin/env python3
"""Compare exported edge-ai-benchmark JSON results from different machines."""
import argparse
import json
import math
import sys
from pathlib import Path


def load_result(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    required = ("platform", "architecture", "backend", "inference", "end_to_end")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path}: missing fields: {', '.join(missing)}")
    data["_source"] = str(path)
    return data


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def compatibility(results):
    keys = ["measurement_mode", "num_images", "warmup_iterations", "benchmark_iterations"]
    keys += ["dataset_name"]
    input_keys = ("width", "height", "layout", "data_type", "color_order")
    mismatches = []
    for key in keys:
        vals = {str(r.get(key)) for r in results}
        if len(vals) > 1:
            mismatches.append(f"{key} differs ({', '.join(sorted(vals))})")
    inputs = [r.get("input", {}) for r in results]
    for key in input_keys:
        vals = {str(i.get(key)) for i in inputs}
        if len(vals) > 1:
            mismatches.append(f"input.{key} differs ({', '.join(sorted(vals))})")
    hashes = {r.get("model_sha256") for r in results if r.get("model_sha256")}
    if len(hashes) > 1:
        mismatches.append("model SHA-256 differs; confirm that compiled accelerator model is equivalent")
    states = {r.get("model_equivalence", "unverified") for r in results}
    if any(s not in ("matched_on_dataset", "not_required") for s in states):
        mismatches.append("model equivalence is not validated for every backend")
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Paths to benchmark.json files")
    parser.add_argument("--output", type=Path, help="Write Markdown report to this path")
    args = parser.parse_args()
    if len(args.results) < 2:
        parser.error("provide at least two benchmark.json files")
    try:
        results = [load_result(p) for p in args.results]
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    issues = compatibility(results)
    baseline = results[0].get("inference", {}).get("mean_ms")
    lines = ["# Edge AI benchmark comparison", "",
             "> Ratios are descriptive only. Read the comparability warnings before drawing conclusions.", "",
             "| Platform | Backend | Model | Mean inference (ms) | Median (ms) | P95 (ms) | Inference FPS | End-to-end FPS | Relative speed |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        inf = r.get("inference", {})
        mean = inf.get("mean_ms")
        ratio = baseline / mean if baseline and mean else None
        lines.append("| {platform} ({arch}) | {backend} | {model} | {mean} | {median} | {p95} | {fps} | {e2e} | {ratio}x |".format(
            platform=r.get("platform", "?"), arch=r.get("architecture", "?"),
            backend=r.get("backend", "?"), model=r.get("model_name", "?"),
            mean=fmt(mean), median=fmt(inf.get("median_ms")), p95=fmt(inf.get("p95_ms")),
            fps=fmt(r.get("inference_fps")), e2e=fmt(r.get("end_to_end_fps")),
            ratio=fmt(ratio)))
    lines += ["", "## Comparability"]
    if issues:
        lines.append("**Not a controlled comparison yet:**")
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("The recorded configuration fields match. This still does not prove equal numerical accuracy or identical runtime behavior.")
    lines += ["", "## Sources"]
    lines.extend(f"- `{r['_source']}` — {r.get('timestamp', 'timestamp unavailable')}" for r in results)
    report = "\n".join(lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
