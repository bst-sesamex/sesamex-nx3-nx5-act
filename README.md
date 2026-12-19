English | [简体中文](./README_cn.md)

# ACT (Action Chunking with Transformers)

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

Robotic imitation learning policy ACT (`lerobot/act_aloha_sim_transfer_cube_human`), mapping a 640x480 camera frame and 14-dim joint state to a 100x14 action chunk. Models are compiled with BSTNNX 8.3.1 for both platforms. This repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: Robotic manipulation policy
- **Paper / Reference**: https://arxiv.org/abs/2304.13705
- **Upstream**: [huggingface/lerobot](https://github.com/huggingface/lerobot)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0

Training code is not part of this repository.

### Deployment notes

- Inputs: 640x480 RGB image + 14-dim normalized joint state vector (see `.meta` for quantization scales).
- Output: `[1, 100, 14]` action chunk; denormalization runs on CPU.

## Supported models

| Model | Task | Input | Parts | NX-3000-D008-M (calls/s) | NX-5000-D016-M (calls/s) |
|-|-|-|-:|-:|-:|
| `act-aloha-sim-transfer-cube-policy` | Robotic policy | 1x3x480x640 | 1 | [24.84](benchmarks/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.md) | [21.62](benchmarks/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.md) |

Each call returns one 100-step action chunk. The rate does not represent the control frequency.

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. The equivalent rate is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. [Method](./evaluator/README.md)

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `act-aloha-sim-transfer-cube-policy` | ALOHA held-out / Stage 301 | Action cosine / MAE (14-ch) | 1.000 / 0.00950 | 0.9991 / - | 0.9999 / 0.00964 |

For the evaluation method, see [evaluator/README.md](./evaluator/README.md).

## Model packages

| Platform | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `act-aloha-sim-transfer-cube-policy` | `act-aloha-sim-transfer-cube-policy-a1000` | 34.0 MiB | [1](conversion/configs/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.yaml) | [1](benchmarks/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.md) |
| NX-5000-D016-M | `act-aloha-sim-transfer-cube-policy` | `act-aloha-sim-transfer-cube-policy-c1200` | 54.0 MiB | [1](conversion/configs/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.yaml) | [1](benchmarks/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export assets and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp*,python}/          # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
└── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

Start at the repository root on the board. The C++ demo requires CMake, a C++17 compiler and development files for OpenCV, libbsnnrt and libbsrpc. The build directory uses the chip suffix expected by the launcher. Use `CHIP=a1000` on NX-3000-D008-M or `CHIP=c1200` on NX-5000-D016-M.

```bash
# On the board, from the repository root (use --chip a1000 on NX-3000-D008-M where supported)
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" act-aloha-sim-transfer-cube-policy
sh tools/run.sh act-aloha-sim-transfer-cube-policy --chip "$CHIP"
sh tools/benchmark.sh act-aloha-sim-transfer-cube-policy --chip "$CHIP"

# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Policy implementation and weights | [huggingface/lerobot (ACT)](https://github.com/huggingface/lerobot) | Apache-2.0 |
| Original ACT paper code | [tonyzhaozh/act](https://github.com/tonyzhaozh/act) | MIT |
