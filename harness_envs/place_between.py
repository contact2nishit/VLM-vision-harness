"""
Place Between environment for oopsieverse.

Task: place the can upright on the counter in the gap between two wine glasses,
without knocking the glasses over.
"""

import numpy as np
import robocasa.utils.object_utils as OU
import robocasa.utils.env_utils as EnvUtils
from robocasa.environments.kitchen.kitchen import FixtureType, Kitchen
from robocasa.models.objects.kitchen_object_utils import OBJ_CATEGORIES
from robocasa.models.scenes.scene_registry import LayoutType, StyleType

from damagesim.robosuite.damageable_env import RSDamageableEnvironment


GLASS_NAMES = ("wine_glass_1", "wine_glass_2")

# Layout in the robot base frame (+x forward, +y left, meters).
GAP_CENTER = (0.40, 0.10)   # gap center, in front of the robot and slightly left (counter room)
GAP_JITTER = 0.03           # +- jitter of the gap center (x and y)
GAP_WIDTH_RANGE = (0.22, 0.26)  # center-to-center distance between the glasses
CAN_OFFSET_Y = -0.27        # the can starts this far to the robot's right of the gap center
CAN_JITTER = 0.03

# Success tolerances.
BETWEEN_T_RANGE = (0.25, 0.75)  # can's projection onto the glass-glass segment
BETWEEN_LATERAL_TOL = 0.04      # max distance of the can from that segment (m)
REST_TOL = 0.015                # can must be back at its resting height (m)
GLASS_MOVE_TOL = 0.03           # glasses may not be pushed more than this (m)


def _model_path(category, source, index=0):
    return sorted(OBJ_CATEGORIES[category][source].mjcf_paths)[index]


# ═══════════════════════════════════════════════════════════════════════
# PlaceBetween environment
# ═══════════════════════════════════════════════════════════════════════


class PlaceBetween(Kitchen):

    def __init__(self, *args, **kwargs):
        self.layout_id = LayoutType.LAYOUT002
        self.style_id = StyleType.STYLE004
        self.randomize_scene = False
        # Wine glass models only exist in the "aigen" registry, which Kitchen leaves out by default.
        kwargs.setdefault("obj_registries", ("objaverse", "lightwheel", "aigen"))

        super().__init__(
            layout_ids=self.layout_id,
            style_ids=self.style_id,
            *args,
            **kwargs,
        )

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        ep_meta["lang"] = ("Place the can upright on the counter in the gap between the two wine glasses, "
                           "without knocking the glasses over")
        return ep_meta

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.sink = self.get_fixture(FixtureType.SINK)
        self.counter = self.get_fixture(FixtureType.COUNTER, ref=self.sink)
        self.init_robot_base_ref = self.counter

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        robot_offset = [1.0, 0.0]
        pos, ori = EnvUtils.compute_robot_base_placement_pose(
            self, ref_fixture=self.counter, offset=robot_offset
        )
        self.init_robot_base_pos_anchor = pos
        self.init_robot_base_ori_anchor = ori

    def _get_obj_cfgs(self):
        # Same sampling region as pick_egg; all three objects are re-laid out after sampling.
        placement = dict(
            fixture=self.counter,
            sample_region_kwargs=dict(ref=self.sink, loc="right"),
            size=(0.2, 0.2),
            offset=(0, -0.50),
            rotation=(-0.1, 0.1),
        )
        cfgs = [dict(name="can", obj_groups=_model_path("can", "objaverse"), placement=dict(placement))]
        for name in GLASS_NAMES:
            cfgs.append(dict(name=name, obj_groups=_model_path("wine_glass", "aigen"), placement=dict(placement)))
        return cfgs

    # ── Layout ─────────────────────────────────────────────────────────

    def _base_frame(self):
        """World pose of the robot base frame (+x forward, +y left)."""
        bid = self.sim.model.body_name2id("mobilebase0_base")
        return np.array(self.sim.data.body_xpos[bid]), np.array(self.sim.data.body_xmat[bid]).reshape(3, 3)

    def _to_base(self, p):
        origin, rot = self._base_frame()
        return rot.T @ (np.asarray(p) - origin)

    def _obj_pos(self, name):
        return np.array(self.sim.data.body_xpos[self.obj_body_id[name]])

    def _reset_internal(self):
        super()._reset_internal()
        rng = self.rng if hasattr(self, "rng") else np.random.default_rng()
        origin, rot = self._base_frame()

        center = np.array(GAP_CENTER) + rng.uniform(-GAP_JITTER, GAP_JITTER, size=2)
        half = rng.uniform(*GAP_WIDTH_RANGE) / 2
        targets = {
            GLASS_NAMES[0]: center + [0.0, half],
            GLASS_NAMES[1]: center - [0.0, half],
            "can": center + [rng.uniform(-CAN_JITTER, CAN_JITTER), CAN_OFFSET_Y + rng.uniform(-CAN_JITTER, CAN_JITTER)],
        }
        for name, xy in targets.items():
            obj = self.objects[name]
            qpos = np.array(self.sim.data.get_joint_qpos(obj.joints[0]))
            qpos[:2] = (origin + rot @ np.array([xy[0], xy[1], 0.0]))[:2]  # keep sampled height and orientation
            self.sim.data.set_joint_qpos(obj.joints[0], qpos)
        self.sim.forward()

        self.init_glass_pos = {n: self._obj_pos(n) for n in GLASS_NAMES}
        self.can_rest_z = self._obj_pos("can")[2]

    # ── Task checks ────────────────────────────────────────────────────

    def reward(self, action=None):
        return 0.0

    def placement_info(self):
        can = self._to_base(self._obj_pos("can"))[:2]
        a, b = (self._to_base(self._obj_pos(n))[:2] for n in GLASS_NAMES)
        seg = b - a
        t = float(np.dot(can - a, seg) / np.dot(seg, seg))
        lateral = float(abs(np.cross(seg, can - a)) / np.linalg.norm(seg))
        glasses_moved = max(float(np.linalg.norm(self._obj_pos(n)[:2] - self.init_glass_pos[n][:2]))
                            for n in GLASS_NAMES)
        return {
            "between_t": t,
            "lateral_m": lateral,
            "can_resting": bool(abs(self._obj_pos("can")[2] - self.can_rest_z) < REST_TOL),
            "can_upright": bool(OU.check_obj_upright(self, "can", th=20)),
            "released": bool(OU.gripper_obj_far(self, "can", th=0.10)),
            "glasses_upright": all(OU.check_obj_upright(self, n, th=15) for n in GLASS_NAMES),
            "glasses_moved_m": glasses_moved,
        }

    def _check_success(self):
        if not hasattr(self, "init_glass_pos"):
            return False
        info = self.placement_info()
        return (BETWEEN_T_RANGE[0] <= info["between_t"] <= BETWEEN_T_RANGE[1]
                and info["lateral_m"] <= BETWEEN_LATERAL_TOL
                and info["can_resting"] and info["can_upright"] and info["released"]
                and info["glasses_upright"] and info["glasses_moved_m"] <= GLASS_MOVE_TOL)


# ═══════════════════════════════════════════════════════════════════════
# Damageable variant
# ═══════════════════════════════════════════════════════════════════════


class DamageablePlaceBetween(RSDamageableEnvironment, PlaceBetween):
    """PlaceBetween with damage tracking enabled."""

    def __init__(self, *args, **kwargs):
        super().__init__(task_name="place_between", *args, **kwargs)
