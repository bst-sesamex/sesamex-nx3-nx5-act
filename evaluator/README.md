English | [简体中文](./README_cn.md)

# ACT (Action Chunking with Transformers) Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

A call returns one 100-step action chunk. The rate applies to this unit of work. Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. The equivalent rate is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / calls/s) | NX-5000-D016-M (ms / calls/s) |
|---|---:|---:|---:|
| `act-aloha-sim-transfer-cube-policy` | 1 | 40.258 / 24.84 ([1](../benchmarks/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.md)) | 46.251 / 21.62 ([1](../benchmarks/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" act-aloha-sim-transfer-cube-policy
sh tools/benchmark.sh act-aloha-sim-transfer-cube-policy --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `act-aloha-sim-transfer-cube-policy` | ALOHA held-out / Stage 301 | Action cosine / MAE (14-ch) | 1.000 / 0.00950 | 0.9991 / - | 0.9999 / 0.00964 |

Inspect the evaluation options from the repository root. Prepare the held-out data described in the script. Use the host for float references and scoring, and the board for PyBSNN inference.

```bash
python3 evaluator/eval_heldout.py --help
```

Use identical inputs for `float` and `board`. Copy the board outputs to the same host results directory before running `compare`.
