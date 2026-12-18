"""Shared CPU pre/post-processing for the ACT policy (numpy + cv2 only).

Model I/O (C1200 package, see the .meta):
  image  INT8  WHD [640,480,3]  planar RGB (C,H,W memory order), scale from .meta (2^-5)
  state  INT8  WHD [14] (pitch 16), scale from .meta (2^-4)
  action INT16 WHD [14,100] (pitch 16) -> PyBSNN returns dequantised float32
CPU steps: BGR->RGB, /255, ImageNet mean/std, int8 quantisation (image LUT / state);
           action de-normalisation  a * action_std + action_mean.
"""
import glob
import json
import os

import cv2
import numpy as np

CHUNK, ADIM = 100, 14
IMG_W, IMG_H = 640, 480


def load_norm_stats(path):
    """norm_stats.txt: one line per array: <name> <v0> <v1> ..."""
    d = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if p:
                d[p[0]] = np.array([float(x) for x in p[1:]], dtype=np.float32)
    return d


def read_meta(model_dir):
    meta = glob.glob(os.path.join(model_dir, "*.meta"))
    if not meta:
        raise FileNotFoundError(f"no .meta in {model_dir}")
    with open(meta[0], "r", encoding="utf-8") as f:
        info = json.load(f)
    tin = {t["tensor_name"]: t for k, t in info["in_tensors"].items() if k.startswith("tensor_")}
    tout = {t["tensor_name"]: t for k, t in info["out_tensors"].items() if k.startswith("tensor_")}
    return tin, tout


def quantize(x, scale, lo=-128, hi=127):
    """Same rounding as the C++ runtime: clip(floor(x / s + 0.5))."""
    return np.clip(np.floor(x / scale + 0.5), lo, hi).astype(np.int8)


class ActCpu:
    def __init__(self, model_dir, norm_path):
        self.tin, self.tout = read_meta(model_dir)
        for n in ("image", "state"):
            if self.tin[n]["dtype"] != "INT8":
                raise RuntimeError(f"unexpected {n} dtype {self.tin[n]['dtype']}")
        self.s_img = float(self.tin["image"]["dequant_scale"][0])
        self.s_state = float(self.tin["state"]["dequant_scale"][0])
        ns = load_norm_stats(norm_path)
        self.im_mean, self.im_std = ns["image_mean"], ns["image_std"]
        self.st_mean, self.st_std = ns["state_mean"], ns["state_std"]
        self.a_mean, self.a_std = ns["action_mean"], ns["action_std"]
        # uint8 pixel -> int8 code per RGB channel
        v = np.arange(256, dtype=np.float32)[None, :] / 255.0
        self.lut = quantize((v - self.im_mean[:, None]) / self.im_std[:, None], self.s_img).view(np.uint8)  # [3,256]
        self.state_pitch = int(self.tin["state"]["Dim"]["pitch"][0])

    def prep_image(self, bgr):
        if bgr.shape[:2] != (IMG_H, IMG_W):
            bgr = cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        rgb = bgr[:, :, ::-1]
        return np.ascontiguousarray(np.stack([self.lut[c][rgb[:, :, c]] for c in range(3)], 0)).reshape(-1)

    def prep_state(self, state):
        q = quantize((np.asarray(state, np.float32) - self.st_mean) / (self.st_std + 1e-8), self.s_state)
        out = np.zeros(self.state_pitch, np.int8)
        out[:ADIM] = q
        return out.view(np.uint8)

    def post_action(self, out):
        a = np.asarray(out, np.float32).reshape(CHUNK, -1)[:, :ADIM]
        return a * self.a_std + self.a_mean  # [100,14] raw joint targets


def draw_result(bgr, actions, title=""):
    """Frame on top, the 14 action curves (per-joint min-max scaled) below."""
    h = 300
    plot = np.full((h, bgr.shape[1], 3), 255, np.uint8)
    rng = np.random.RandomState(1)
    cols = [tuple(int(c) for c in rng.randint(0, 200, 3)) for _ in range(ADIM)]
    for j in range(ADIM):
        y = actions[:, j]
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        pts = np.stack([np.linspace(10, plot.shape[1] - 10, CHUNK), h - 20 - y * (h - 50)], 1).astype(np.int32)
        cv2.polylines(plot, [pts.reshape(-1, 1, 2)], False, cols[j], 1, cv2.LINE_AA)
    cv2.putText(plot, f"action chunk {CHUNK}x{ADIM} (per-joint scaled) {title}", (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bgr, plot])
