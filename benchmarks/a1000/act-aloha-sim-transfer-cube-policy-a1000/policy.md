# ACT (Action Chunking with Transformers) · `act-aloha-sim-transfer-cube-policy-a1000`

Robotic policy · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `act-aloha-sim-transfer-cube-policy`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **40.258 ms** (rounds: 40.259, 40.258, 40.253 ms, 20 inferences per round) |
| Equivalent rate | **24.84 FPS** |
| Probe latency | 40.291 ms |
| NPU memory | 83.1 MiB (weights 33.9 MiB, internal 48.3 MiB, I/O 0.9 MiB) |
| Stability | 124 inferences in 5.02 s, 0 failures |
| Model UID | `0xa61e6b64` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `image` | 1x3x480x640 | INT8 | DEFAULT | WHD |
| input `state` | 1x14x1x1 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/act-aloha-sim-transfer-cube-policy-a1000/`, compiled from [`conversion/configs/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.yaml`](../../../conversion/configs/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `act-aloha-sim-transfer-cube-policy.ModelGraph.bin` | 860 | `516a4f4f51368e7a31b2f295ee7119f85b7e5a597b12d1fee7ed0de1113dca93` |
| `act-aloha-sim-transfer-cube-policy.ModelGraph.bin.txt` | 15,068 | `b33e2a8b4ae6adb6b73f8e84997d0bb1a5057b7172d96e6e0c88d4f2b13c402e` |
| `act-aloha-sim-transfer-cube-policy.meta` | 2,127 | `e5706d6ce48fc1725cce03e45d8bfe85dd0add86fc854b7ad4bed524dc918c49` |
| `act-aloha-sim-transfer-cube-policy.sdag.bin` | 140,544 | `0d6e97033065e18f5a6c54a61b5f0b3aa5635dbba8033b2a43914ff28860cee1` |
| `weights.bin` | 35,544,704 | `0b4f36dede5b82178c0fd4a89c09f36dbfb5833e317126554c2320d02829cc28` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 act-aloha-sim-transfer-cube-policy
sh tools/benchmark.sh act-aloha-sim-transfer-cube-policy --chip a1000
```
