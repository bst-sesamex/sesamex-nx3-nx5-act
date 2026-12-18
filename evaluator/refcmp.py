"""Reference consistency check (on board): run the packaged input/ through PyBSNN and compare with ref_output/.

Usage: python3 refcmp.py <model_dir> <perf_test_config_dir>
  <perf_test_config_dir> is the 1500_UserlandStage/*.perf_test_config folder produced by bstnnx_run
  (contains input/*.bin and ref_output/*.bin).
Prints max / mean abs difference in int16 codes and the number of differing elements.
"""
import glob
import os
import sys

import numpy as np
from pybsnn import BSNNLite

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../runtime/python"))
from act_common import read_meta  # noqa: E402


def main():
    model_dir, cfg = sys.argv[1], sys.argv[2]
    tin, tout = read_meta(model_dir)
    scale = float(tout["action"]["dequant_scale"][0])
    # input files are named by DMA tensor name; map through the .meta ("name" field)
    ins = []
    for t in ("image", "state"):
        f = glob.glob(os.path.join(cfg, "input", tin[t]["name"] + "_*.bin"))[0]
        ins.append(np.fromfile(f, dtype=np.uint8))
    ref = np.fromfile(glob.glob(os.path.join(cfg, "ref_output", "*action*.bin"))[0], dtype=np.int16)
    out = np.asarray(BSNNLite(model_dir).inference(ins)[0], dtype=np.float32).reshape(-1)
    codes = np.rint(out / scale).astype(np.int32)
    print("ref elements:", ref.size, "board elements:", codes.size)
    if codes.size != ref.size:  # padded rows (pitch 16 vs 14): compare the valid columns only
        codes = codes.reshape(100, -1)[:, :14].reshape(-1)
        ref = ref.reshape(100, -1)[:, :14].reshape(-1) if ref.size % 100 == 0 else ref
    d = np.abs(codes - ref.astype(np.int32))
    print(f"max |diff| {int(d.max())} codes, mean {d.mean():.4f}, differing elements {int((d > 0).sum())}/{d.size}")


if __name__ == "__main__":
    main()
