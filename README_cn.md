[English](./README.md) | 简体中文

# ACT（Action Chunking with Transformers）

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

机器人模仿学习策略模型 ACT（LeRobot `act_aloha_sim_transfer_cube_human`），输入 640x480 相机图像与 14 维关节状态，输出 100x14 动作块。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：机器人操作策略
- **论文 / 参考**：https://arxiv.org/abs/2304.13705
- **上游实现**：[huggingface/lerobot](https://github.com/huggingface/lerobot)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0

训练代码不包含在本仓库中。

### 部署说明

- 输入：640x480 RGB 相机图像 + 14 维归一化关节状态向量（量化缩放见 `.meta`）。
- 输出：`[1, 100, 14]` 动作块；反归一化在 CPU 上完成。

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (次/秒) | NX-5000-D016-M (次/秒) |
|-|-|-|-:|-:|-:|
| `act-aloha-sim-transfer-cube-policy` | 具身/运控策略 | 1x3x480x640 | 1 | [24.84](benchmarks/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.md) | [21.62](benchmarks/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.md) |

每次返回一个 100 步动作块，折算速率不代表控制频率。

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。每秒折算次数为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `act-aloha-sim-transfer-cube-policy` | ALOHA held-out / Stage 301 | Action cosine / MAE (14-ch) | 1.000 / 0.00950 | 0.9991 / - | 0.9999 / 0.00964 |

评测方法见 [evaluator/README_cn.md](./evaluator/README_cn.md)。

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `act-aloha-sim-transfer-cube-policy` | `act-aloha-sim-transfer-cube-policy-a1000` | 34.0 MiB | [1](conversion/configs/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.yaml) | [1](benchmarks/a1000/act-aloha-sim-transfer-cube-policy-a1000/policy.md) |
| NX-5000-D016-M | `act-aloha-sim-transfer-cube-policy` | `act-aloha-sim-transfer-cube-policy-c1200` | 54.0 MiB | [1](conversion/configs/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.yaml) | [1](benchmarks/c1200/act-aloha-sim-transfer-cube-policy-c1200/policy.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 浮点资产与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp*,python}/          # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
└── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

在目标板从仓库根目录执行。C++ 示例需要 CMake、C++17 编译器及 OpenCV、libbsnnrt 和 libbsrpc 开发文件。构建目录与启动脚本使用相同的芯片后缀。NX-3000-D008-M 上设 `CHIP=a1000`，NX-5000-D016-M 上设 `CHIP=c1200`。

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" act-aloha-sim-transfer-cube-policy
sh tools/run.sh act-aloha-sim-transfer-cube-policy --chip "$CHIP"
sh tools/benchmark.sh act-aloha-sim-transfer-cube-policy --chip "$CHIP"

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

自行编译模型请参考 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库中的代码与文档遵循 MIT 许可，见 [LICENSE](./LICENSE)。

模型衍生自以下第三方项目与数据集，使用和分发编译后的模型同样须遵守其对应许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| Policy implementation and weights | [huggingface/lerobot (ACT)](https://github.com/huggingface/lerobot) | Apache-2.0 |
| Original ACT paper code | [tonyzhaozh/act](https://github.com/tonyzhaozh/act) | MIT |
