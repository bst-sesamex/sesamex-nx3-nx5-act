"""ACT (ALOHA sim transfer cube) policy demo with PyBSNN.

Usage (on board): python3 pybsnn_demo.py [model_dir] [image.png] [state.txt] [output.jpg]
Defaults: ../../model/c1200/act-aloha-sim-transfer-cube-policy-c1200, ../../test_data/sample_0.png,
../../test_data/sample_0_state.txt (14 raw joint positions), pybsnn_result.jpg.
CPU: image/state normalisation + int8 quantisation, action de-normalisation (see act_common.py).
The model returns the 100-step x 14-DoF action chunk; the first 5 steps are printed.
"""
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

from act_common import ActCpu, draw_result


def detect_chip():
    """自动检测板端芯片型号（a1000 或 c1200）。"""
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible", "/etc/os-release"):
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in text:
                return "a1000"
            if "c1200" in text:
                return "c1200"
        except OSError:
            pass
    return "c1200"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    td = os.path.join(here, "../../test_data")
    chip = detect_chip()
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, f"../../model/{chip}/act-aloha-sim-transfer-cube-policy-{chip}")
    img_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(td, "sample_0.png")
    state_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(td, "sample_0_state.txt")
    out_path = sys.argv[4] if len(sys.argv) > 4 else os.path.join(here, "pybsnn_result.jpg")

    cpu = ActCpu(model_dir, os.path.join(td, "norm_stats.txt"))
    model = BSNNLite(model_dir)
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    state = np.loadtxt(state_path, dtype=np.float32)

    t0 = time.perf_counter()
    x_img, x_state = cpu.prep_image(img), cpu.prep_state(state)
    t1 = time.perf_counter()
    model.inference([x_img, x_state])  # warm-up
    t2 = time.perf_counter()
    outputs = model.inference([x_img, x_state])
    t3 = time.perf_counter()
    actions = cpu.post_action(outputs[0])
    t4 = time.perf_counter()

    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    print("action chunk", actions.shape, "(first 5 steps, raw joint targets):")
    print(actions[:5])
    print(f"preprocess {1e3 * (t1 - t0):.2f} ms, inference {1e3 * (t3 - t2):.2f} ms, postprocess {1e3 * (t4 - t3):.2f} ms")
    cv2.imwrite(out_path, draw_result(img, actions))
    print("result:", out_path)


if __name__ == "__main__":
    main()
