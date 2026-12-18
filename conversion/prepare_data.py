"""Build calibration .npy files and a held-out evaluation set for ACT (ALOHA sim transfer cube).

Inputs (from the public dataset lerobot/aloha_sim_transfer_cube_human, LeRobot v3 layout):
  --video   videos/observation.images.top/chunk-000/file-000.mp4   (AV1, 640x480, 50 fps)
  --parquet data/chunk-000/file-000.parquet                        (first 9200 frames, state + action)
Needs: ffmpeg (AV1 decode), numpy, pandas, pyarrow, opencv-python.

Frame split (global frame index n < 9200, both sets are disjoint):
  calibration : n % 92 == 0   -> 100 frames  -> <out>/calib/{image,state}/NNN.npy  (normalised model inputs)
  held-out    : n % 92 == 46  -> 100 frames  -> <out>/heldout/frames/NNN.png, <out>/heldout/heldout.npz
heldout.npz: n, state (raw, 14), gt_chunk (100x14 raw dataset actions, valid only if the whole chunk lies
inside one episode; `valid` marks those), episode.
Normalisation: image (x/255 - mean) / std, state (s - mean) / std, ImageNet stats from norm_stats.npz.
"""
import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np
import pandas as pd

CHUNK = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--norm", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "norm_stats.npz"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ns = np.load(a.norm)
    df = pd.read_parquet(a.parquet)
    state = np.stack(df["observation.state"].values).astype(np.float32)
    action = np.stack(df["action"].values).astype(np.float32)
    ep = df["episode_index"].values
    n_all = len(df)  # 9200
    cal_n = [n for n in range(0, n_all, 92)][:100]
    ho_n = [n for n in range(46, n_all, 92)][:100]

    with tempfile.TemporaryDirectory() as tmp:
        # every 46th frame: even multiples are calibration (n % 92 == 0), odd ones held-out (n % 92 == 46)
        sel = "(not(mod(n\\,46)))*lt(n\\,%d)" % n_all
        subprocess.check_call(["ffmpeg", "-v", "error", "-i", a.video, "-vf", f"select='{sel}'",
                               "-vsync", "0", os.path.join(tmp, "f_%05d.png")])
        files = sorted(os.listdir(tmp))
        idx = [46 * i for i in range(len(files))]  # frame numbers of the extracted files
        pos = dict(zip(idx, files))
        os.makedirs(os.path.join(a.out, "calib/image"), exist_ok=True)
        os.makedirs(os.path.join(a.out, "calib/state"), exist_ok=True)
        os.makedirs(os.path.join(a.out, "heldout/frames"), exist_ok=True)
        im_m = ns["image_mean"].reshape(3, 1, 1)
        im_s = ns["image_std"].reshape(3, 1, 1)
        for i, n in enumerate(cal_n):
            rgb = cv2.cvtColor(cv2.imread(os.path.join(tmp, pos[n])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            x = ((rgb.transpose(2, 0, 1) - im_m) / im_s).astype(np.float32)[None]
            s = ((state[n] - ns["state_mean"]) / (ns["state_std"] + 1e-8)).astype(np.float32)[None]
            np.save(os.path.join(a.out, f"calib/image/{i:03d}.npy"), x)
            np.save(os.path.join(a.out, f"calib/state/{i:03d}.npy"), s)
        valid, gt = [], []
        for i, n in enumerate(ho_n):
            cv2.imwrite(os.path.join(a.out, f"heldout/frames/{i:03d}.png"), cv2.imread(os.path.join(tmp, pos[n])))
            ok = n + CHUNK <= n_all and ep[n + CHUNK - 1] == ep[n]
            valid.append(ok)
            gt.append(action[n:n + CHUNK] if ok else np.zeros((CHUNK, 14), np.float32))
        np.savez(os.path.join(a.out, "heldout/heldout.npz"), n=np.array(ho_n), state=state[ho_n],
                 gt_chunk=np.stack(gt), valid=np.array(valid), episode=ep[ho_n])
    print("calibration frames:", len(cal_n), "held-out frames:", len(ho_n), "with full GT chunk:", int(sum(valid)))


if __name__ == "__main__":
    main()
