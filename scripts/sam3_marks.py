"""
Numbered object marks for VLM prompting (Set-of-Mark style), from SAM 3.

SAM 3 is prompted with a fixed, task-agnostic list of kitchen nouns; the resulting masks are de-duplicated,
filtered, numbered left to right and drawn on the image. The VLM only ever sees the numbers, never SAM's labels.
"""

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

VOCAB = ("can", "glass", "cup", "mug", "bottle", "bowl", "plate", "egg", "fruit", "box", "jar", "plant",
         "utensil", "object")
SCORE_THRESHOLD = 0.4
DEDUP_IOU = 0.6
MIN_AREA_PX = 40
MAX_AREA_FRAC = 0.08  # drops the robot arm, counters, walls


class MarkSegmenter:
    def __init__(self, model_id="facebook/sam3", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = Sam3Processor.from_pretrained(model_id)
        self.model = Sam3Model.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.dtype = dtype

    @torch.no_grad()
    def segment(self, img):
        """RGB image -> list of boolean masks, numbered left to right (mark k = masks[k - 1])."""
        h, w = img.shape[:2]
        img_inputs = self.processor(images=Image.fromarray(img), return_tensors="pt").to(self.device)
        # Encode the image once and reuse it for every noun (a batch of 14 images does not fit in 6 GB).
        vision_embeds = self.model.get_vision_features(pixel_values=img_inputs["pixel_values"].to(self.dtype))
        results = []
        for noun in VOCAB:
            text_inputs = self.processor(text=noun, return_tensors="pt").to(self.device)
            outputs = self.model(vision_embeds=vision_embeds, input_ids=text_inputs["input_ids"],
                                 attention_mask=text_inputs["attention_mask"])
            results += self.processor.post_process_instance_segmentation(
                outputs, threshold=SCORE_THRESHOLD, mask_threshold=0.5,
                target_sizes=img_inputs.get("original_sizes").tolist())

        cands = []
        for r in results:
            for m, s in zip(r["masks"].cpu().numpy().astype(bool), r["scores"].cpu().numpy()):
                area = int(m.sum())
                if MIN_AREA_PX <= area <= MAX_AREA_FRAC * h * w:
                    cands.append((float(s), m))

        # Greedy de-duplication: the same object is usually found by several nouns.
        kept = []
        for s, m in sorted(cands, key=lambda c: -c[0]):
            if all(_overlap(m, k) < DEDUP_IOU for k in kept):
                kept.append(m)
        return sorted(kept, key=lambda m: np.argwhere(m)[:, 1].mean())


def _overlap(a, b):
    """Intersection over the smaller mask, so a part inside a whole counts as a duplicate."""
    inter = np.logical_and(a, b).sum()
    return inter / max(1, min(a.sum(), b.sum()))


class MarkTracker:
    """
    Keeps each mark number attached to the same physical object, across turns and across cameras.

    Every mask is reduced to one 3D point (median of its depth-backprojected pixels, robot base frame). A point
    takes the number of the nearest known object within MATCH_XY horizontally (and MATCH_Z vertically); otherwise
    it becomes a new object with the next unused number. Numbers are never reused. Objects near the fingertips
    are assumed to move with the hand while the gripper is closed, so a carried object keeps its number.
    """

    MATCH_XY = 0.08      # same object if the horizontal distance is below this (m); objects here are >= ~10 cm apart
    MATCH_Z = 0.20       # ... and the vertical distance below this (side and wrist views see different parts)
    CARRY_RADIUS = 0.12  # objects this close to the fingertips move with a closed gripper

    def __init__(self):
        self.tracks = {}  # number -> last 3D point (base frame)
        self.next_id = 1
        self.prev_eef = None

    def update(self, observations, eef, holding):
        """observations: list of (key, 3D point). Returns {key: number}; several keys may share a number."""
        eef = np.asarray(eef, dtype=float)
        carried = set()
        if self.prev_eef is not None and holding:
            shift = eef - self.prev_eef
            for k, p in self.tracks.items():
                if np.linalg.norm(p - self.prev_eef) < self.CARRY_RADIUS:
                    self.tracks[k] = p + shift
                    carried.add(k)
        self.prev_eef = eef

        def nearest(p, tracks):
            best, best_d = None, self.MATCH_XY
            for k, q in tracks.items():
                # A carried object is only re-found at the hand; otherwise an object the carried one bumped into,
                # now lying where the hand is predicted to be, would steal its number.
                if k in carried and np.linalg.norm(p - eef) > self.CARRY_RADIUS:
                    continue
                d = np.linalg.norm(p[:2] - q[:2])
                if d < best_d and abs(p[2] - q[2]) < self.MATCH_Z:
                    best, best_d = k, d
            return best, best_d

        # Most confident matches first, so a nearby newcomer cannot steal an existing number.
        order = sorted(observations, key=lambda o: nearest(o[1], self.tracks)[1])
        assigned, seen = {}, {}
        for key, p in order:
            p = np.asarray(p, dtype=float)
            k, _ = nearest(p, self.tracks)
            if k is None:  # first time this object is seen
                k = self.next_id
                self.next_id += 1
                self.tracks[k] = p
            assigned[key] = k
            seen.setdefault(k, []).append(p)
        for k, pts in seen.items():
            self.tracks[k] = np.mean(pts, axis=0)
        return assigned


def draw_marks(img, masks, labels=None):
    """Outline each mask and label it with its number (labels, or 1-based position)."""
    labels = list(labels) if labels is not None else list(range(1, len(masks) + 1))
    vis = np.ascontiguousarray(img.copy())
    for m in masks:
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 0), 2)
    for k, m in zip(labels, masks):
        # Label just above the object so it does not hide small objects like an egg.
        ys, xs = np.nonzero(m)
        label = str(k)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cx = int(np.clip(xs.mean(), tw // 2 + 4, vis.shape[1] - tw // 2 - 5))
        cy = int(ys.min()) - th // 2 - 8
        if cy - th // 2 - 4 < 0:  # no room above: put it below instead
            cy = int(ys.max()) + th // 2 + 8
        cv2.rectangle(vis, (cx - tw // 2 - 4, cy - th // 2 - 4), (cx + tw // 2 + 4, cy + th // 2 + 4), (0, 0, 0), -1)
        cv2.putText(vis, label, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return vis
