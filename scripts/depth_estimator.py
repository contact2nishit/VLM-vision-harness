"""
Metric depth from a single RGB image with Depth Anything 3 (DA3METRIC-LARGE, Apache 2.0).

The network predicts a canonical depth; metric depth in meters is focal * output / 300, with focal the camera's
focal length in pixels (from the DA3 README). On these simulator images that estimate has a consistent per-camera
scale error (side camera ~13% too near), so each camera gets a one-time scale calibration fitted on scenes that are
never used in experiments (scripts/calibrate_depth.py -> configs/depth_calibration.json). Only the camera intrinsics
and that calibration are used, which a real calibrated camera would also have.
"""

import json
import os

import cv2
import numpy as np
import torch

os.environ.setdefault("DA3_LOG_LEVEL", "WARN")  # DA3 logs every forward pass at INFO

MODEL_ID = "depth-anything/DA3METRIC-LARGE"
CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "configs", "depth_calibration.json")


class DepthEstimator:
    def __init__(self, model_id=MODEL_ID, device=None, calibrated=True):
        from depth_anything_3.api import DepthAnything3  # installed from externals/Depth-Anything-3
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DepthAnything3.from_pretrained(model_id).to(self.device).eval()
        self.calibration = {}
        if calibrated:
            with open(CALIBRATION_FILE) as f:
                self.calibration = json.load(f)["cameras"]

    @torch.no_grad()
    def predict(self, img, K, camera=None):
        """RGB image (H, W, 3) and 3x3 intrinsics in pixels -> depth map in meters, (H, W)."""
        h, w = img.shape[:2]
        raw = self.model.inference([np.ascontiguousarray(img)]).depth[0]
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
        focal = 0.5 * (K[0, 0] + K[1, 1])
        scale = self.calibration.get(camera, {}).get("scale", 1.0)
        return (scale * focal * raw / 300.0).astype(np.float32)
