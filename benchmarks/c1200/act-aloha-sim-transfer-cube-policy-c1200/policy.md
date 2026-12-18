# ACT (Action Chunking with Transformers) · `act-aloha-sim-transfer-cube-policy-c1200`

Robotic policy · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `act-aloha-sim-transfer-cube-policy`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **46.251 ms** (rounds: 46.236, 46.251, 46.251 ms, 20 inferences per round) |
| Equivalent rate | **21.62 FPS** |
| Probe latency | 46.249 ms |
| NPU memory | 115.0 MiB (weights 53.9 MiB, internal 60.3 MiB, I/O 0.9 MiB) |
| Stability | 108 inferences in 5.01 s, 0 failures |
| Model UID | `0x2b0108d0` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `image` | 1x3x480x640 | INT8 | DEFAULT | WHD |
| input `state` | 1x1x1x14 | INT8 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/act-aloha-sim-transfer-cube-policy-c1200/`, compiled from [`conversion/configs/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.yaml`](../../../conversion/configs/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `act-aloha-sim-transfer-cube-policy.ModelGraph.bin` | 956 | `f9ef23176b457dc52b9d4fe55d436f53023bafb7ce84b459cae17baf96b4a0ad` |
| `act-aloha-sim-transfer-cube-policy.ModelGraph.bin.txt` | 16,843 | `27d02ec520cde34ff90cb09409f83cdf9ec8cfaddb2ea5577e81dd30488d2325` |
| `act-aloha-sim-transfer-cube-policy.meta` | 2,138 | `8e3aafb3b5b5dd30fd05659318f45d9a8726412fc35c3ca4f3dcd57faca480f1` |
| `act-aloha-sim-transfer-cube-policy.sdag.bin` | 139,520 | `b98940bda185fe27373b92a7791ae335927188a96edeedaf4474d1bf3b0cf543` |
| `weights.bin` | 56,506,496 | `2d1b8bce3395eaa3b99301fb5cb4da976d5939f63b6f9935b1e052494e5f4c0d` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 act-aloha-sim-transfer-cube-policy
sh tools/benchmark.sh act-aloha-sim-transfer-cube-policy --chip c1200
```
