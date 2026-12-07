#!/usr/bin/env python3
"""
One-time depth calibration for each camera: a single scale factor that maps Depth Anything 3's metric estimate to
true depth, fitted on calibration scenes and checked on separate test scenes.

    python scripts/calibrate_depth.py            # writes configs/depth_calibration.json

Calibration scenes (seeds 100-104) are never used in experiments (seeds 0-9). Each scene is measured with the arm at
its start pose and 0.35 / 0.22 / 0.12 m above the can. Accuracy is reported on the can in test scenes (seeds 0, 1).
"""

import json
import os
import sys

import numpy as np

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import vlm_rollout_robocasa as R  # noqa: E402  (sets up oopsieverse)
from robosuite.utils import camera_utils as CU  # noqa: E402
from envs.registry import EnvironmentRegistry  # noqa: E402
from depth_estimator import CALIBRATION_FILE, DepthEstimator  # noqa: E402

CAMS = ["robot0_agentview_right", "robot0_eye_in_hand"]
HEIGHTS = (None, 0.35, 0.22, 0.12)
CAL_SEEDS, TEST_SEEDS = (100, 101, 102, 103, 104), (0, 1)


def collect(cfg, depth, seeds):
    data = {c: [] for c in CAMS}
    for seed in seeds:
        env, obs = R.make_env(cfg, cfg.camera_name, seed)
        ex = R.Executor(env, cfg.camera_name, None)
        ex.obs = obs
        can = ex.obj_pos("can")
        for h in HEIGHTS:
            if h is not None:
                ex.move(can + [0, 0, h], 0.8)
            for c in CAMS:
                img = env.sim.render(camera_name=c, width=R.IMG_W, height=R.IMG_H)[::-1].copy()
                _, d = env.sim.render(camera_name=c, width=R.IMG_W, height=R.IMG_H, depth=True)
                true = CU.get_real_depth_map(env.sim, d)[::-1]
                est = depth.predict(img, CU.get_camera_intrinsic_matrix(env.sim, c, R.IMG_H, R.IMG_W))
                x, y = ex.project_to_pixel(ex.obj_world_pos("can"), c)
                on_can = None
                if 5 <= x < R.IMG_W - 5 and 5 <= y < R.IMG_H - 5:
                    on_can = (float(np.median(est[y - 3:y + 4, x - 3:x + 4])),
                              float(np.median(true[y - 3:y + 4, x - 3:x + 4])))
                data[c].append((est, true, on_can))
        env.close()
    return data


def main():
    cfg = EnvironmentRegistry.get("place_between")
    depth = DepthEstimator(calibrated=False)
    cal, test = collect(cfg, depth, CAL_SEEDS), collect(cfg, depth, TEST_SEEDS)
    out = {"model": depth.model_id, "calibration_seeds": list(CAL_SEEDS), "test_seeds": list(TEST_SEEDS),
           "cameras": {}}
    for c in CAMS:
        E = np.concatenate([e.ravel() for e, _, _ in cal[c]])
        T = np.concatenate([t.ravel() for _, t, _ in cal[c]])
        keep = T < 3.0
        scale = float(np.median(T[keep] / E[keep]))
        pairs = [p for _, _, p in test[c] if p]
        raw = [abs(e - t) for e, t in pairs]
        fixed = [abs(scale * e - t) for e, t in pairs]
        out["cameras"][c] = {"scale": scale,
                             "test_error_on_can_cm": {"raw_median": float(np.median(raw) * 100),
                                                      "calibrated_median": float(np.median(fixed) * 100),
                                                      "calibrated_max": float(np.max(fixed) * 100),
                                                      "n": len(fixed)}}
        print(c, json.dumps(out["cameras"][c]))
    os.makedirs(os.path.dirname(CALIBRATION_FILE), exist_ok=True)
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", CALIBRATION_FILE)


if __name__ == "__main__":
    main()
