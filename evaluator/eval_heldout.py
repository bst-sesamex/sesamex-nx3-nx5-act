"""Held-out evaluation of the ACT policy: float ONNX vs on-board quantised model vs dataset ground truth.

Data: output of conversion/prepare_data.py (<data>/heldout/frames/NNN.png + heldout.npz). The 100 held-out
frames (global frame n % 92 == 46) are disjoint from the 100 calibration frames (n % 92 == 0).
Ground truth = the dataset's recorded 100-step action chunk starting at that frame (only frames whose chunk
lies inside one episode are used for the GT metrics). All errors are in raw units (rad for the 12 arm
joints; the two gripper channels, index 6 and 13, are normalised gripper positions, not rad).

Sub-commands
  float   (host, onnxruntime)  float ONNX actions + three "fake-quantised input" variants that isolate the effect
                               of the INT8 state / image input quantisation (no board needed)
  board   (board, pybsnn)      actions of the compiled C1200 package
  compare (any)                metrics tables from the saved .npy files

  python3 eval_heldout.py float   --data DATA --onnx model.onnx --out OUT
  python3 eval_heldout.py board   --data DATA --model-dir model/c1200/act-...-c1200 --out OUT
  python3 eval_heldout.py compare --data DATA --out OUT
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../runtime/python"))
from act_common import ActCpu, load_norm_stats, quantize  # noqa: E402

NORM = os.path.join(HERE, "../test_data/norm_stats.txt")
GRIPPER = [6, 13]


def load_frames(data):
    import cv2
    h = np.load(os.path.join(data, "heldout/heldout.npz"))
    imgs = [cv2.imread(os.path.join(data, f"heldout/frames/{i:03d}.png")) for i in range(len(h["n"]))]
    return imgs, h


def cmd_float(a):
    import onnxruntime as ort
    imgs, h = load_frames(a.data)
    ns = load_norm_stats(NORM)
    s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    res = {k: [] for k in ("float", "fq_state", "fq_image", "fq_both")}
    for img, st in zip(imgs, h["state"]):
        rgb = img[:, :, ::-1].astype(np.float32) / 255
        x = ((rgb.transpose(2, 0, 1) - ns["image_mean"][:, None, None]) / ns["image_std"][:, None, None])[None].astype(np.float32)
        z = ((st - ns["state_mean"]) / (ns["state_std"] + 1e-8))[None].astype(np.float32)
        xq = (quantize(x, a.s_img).astype(np.float32) * a.s_img)
        zq = (quantize(z, a.s_state).astype(np.float32) * a.s_state)
        for k, (xi, zi) in {"float": (x, z), "fq_state": (x, zq), "fq_image": (xq, z), "fq_both": (xq, zq)}.items():
            o = s.run(None, {"image": xi, "state": zi})[0][0]
            res[k].append(o * ns["action_std"] + ns["action_mean"])
    os.makedirs(a.out, exist_ok=True)
    for k, v in res.items():
        np.save(os.path.join(a.out, f"actions_{k}.npy"), np.stack(v).astype(np.float32))
    print("saved float / fq_state / fq_image / fq_both actions:", np.stack(res["float"]).shape)


def cmd_board(a):
    import cv2  # noqa: F401
    from pybsnn import BSNNLite
    imgs, h = load_frames(a.data)
    cpu = ActCpu(a.model_dir, NORM)
    model = BSNNLite(a.model_dir)
    acts, t_inf = [], []
    for i, (img, st) in enumerate(zip(imgs, h["state"])):
        xi, xs = cpu.prep_image(img), cpu.prep_state(st)
        t0 = time.perf_counter()
        out = model.inference([xi, xs])
        t_inf.append((time.perf_counter() - t0) * 1e3)
        acts.append(cpu.post_action(out[0]))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "actions_board.npy"), np.stack(acts).astype(np.float32))
    print(f"saved board actions {np.stack(acts).shape}; python inference median {np.median(t_inf[3:]):.1f} ms")


def stats(err):
    """err: [N,100,14] signed error."""
    e = np.abs(err)
    arm = [j for j in range(14) if j not in GRIPPER]
    return {"mean_abs_all14": float(e.mean()), "max_abs_all14": float(e.max()),
            "mean_abs_arm12": float(e[:, :, arm].mean()), "max_abs_arm12": float(e[:, :, arm].max()),
            "mean_abs_gripper2": float(e[:, :, GRIPPER].mean()), "max_abs_gripper2": float(e[:, :, GRIPPER].max()),
            "mean_abs_per_joint": [float(x) for x in e.mean((0, 1))]}


def cmd_compare(a):
    h = np.load(os.path.join(a.data, "heldout/heldout.npz"))
    valid = h["valid"]
    gt = h["gt_chunk"]
    names = [k for k in ("float", "fq_state", "fq_image", "fq_both", "board")
             if os.path.exists(os.path.join(a.out, f"actions_{k}.npy"))]
    A = {k: np.load(os.path.join(a.out, f"actions_{k}.npy")) for k in names}
    out = {"frames": int(len(valid)), "frames_with_gt": int(valid.sum()), "vs_float": {}, "vs_gt": {}}
    for k in names:
        if k != "float":
            out["vs_float"][k] = stats(A[k] - A["float"])
    for k in names:
        out["vs_gt"][k] = stats(A[k][valid] - gt[valid])
    # extra: cosine of the flattened normalised chunk (board vs float)
    if "board" in A:
        a_, b_ = A["board"].reshape(len(valid), -1), A["float"].reshape(len(valid), -1)
        out["cosine_board_vs_float_mean"] = float(np.mean(np.sum(a_ * b_, 1) / (np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1))))
    json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(f"held-out frames: {out['frames']}, with full GT chunk: {out['frames_with_gt']}")
    for title, key in (("vs float ONNX (same inputs)", "vs_float"), ("vs dataset ground truth", "vs_gt")):
        print(f"\n{title}\n| variant | mean abs all14 | max abs all14 | mean abs arm12 (rad) | max abs arm12 (rad) | mean abs gripper2 |\n|---|---|---|---|---|---|")
        for k, v in out[key].items():
            print(f"| {k} | {v['mean_abs_all14']:.5f} | {v['max_abs_all14']:.5f} | {v['mean_abs_arm12']:.5f} | {v['max_abs_arm12']:.5f} | {v['mean_abs_gripper2']:.5f} |")
    if "cosine_board_vs_float_mean" in out:
        print("\nmean cosine (board vs float, whole chunk):", f"{out['cosine_board_vs_float_mean']:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("float")
    f.add_argument("--data", required=True)
    f.add_argument("--onnx", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--s-img", type=float, default=0.03125, help="input scale of image in the .meta")
    f.add_argument("--s-state", type=float, default=0.0625, help="input scale of state in the .meta")
    f.set_defaults(fn=cmd_float)
    b = sub.add_parser("board")
    b.add_argument("--data", required=True)
    b.add_argument("--model-dir", required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(fn=cmd_board)
    c = sub.add_parser("compare")
    c.add_argument("--data", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    args.fn(args)
