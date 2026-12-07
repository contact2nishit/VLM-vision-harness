#!/usr/bin/env python3
"""
Roll out random actions in a damage-aware RoboCasa env (no trained policy).

Useful for sanity-checking the simulator + DamageSim health tracking.

Usage:
    # Save an MP4 with health bars (offscreen, works headless)
    python scripts/random_rollout_robocasa.py --env pick_egg --steps 300

    # Watch live in the MuJoCo viewer instead
    python scripts/random_rollout_robocasa.py --env pick_egg --steps 300 --viewer
"""

import argparse
import os
import subprocess
import sys

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this harness repo
import oopsieverse_setup  # noqa: E402,F401  (oopsieverse on sys.path, place_between registered)

import cv2
import numpy as np
from robosuite.controllers import load_composite_controller_config

from envs.registry import EnvironmentRegistry
from damagesim.utils.misc_utils import is_safe_task_completion, SAFE_ENV_HEALTH_THRESHOLD
from damagesim.utils.visualization import render_health_bar_overlay


class H264VideoWriter:
    """
    Pipes RGB frames to ffmpeg (H.264, yuv420p) so the MP4 plays in browsers and
    standard players. Writes to a .partial file and only replaces ``path`` on a
    successful close with at least one frame, so a crashed run can't clobber an
    existing video.
    """

    def __init__(self, path, fps, width, height):
        self.path = path
        self.tmp_path = path + ".partial.mp4"
        self.fps, self.width, self.height = fps, width, height
        self.n_frames = 0
        self.proc = None  # started on first frame, so failed runs create no file

    def write(self, frame_rgb):
        if self.proc is None:
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
                 "-r", str(self.fps), "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.tmp_path],
                stdin=subprocess.PIPE,
            )
        self.proc.stdin.write(np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes())
        self.n_frames += 1

    def close(self):
        if self.proc is None:
            return False
        self.proc.stdin.close()
        ok = self.proc.wait() == 0 and self.n_frames > 0
        if ok:
            os.replace(self.tmp_path, self.path)
        elif os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)
        return ok


def health_by_object(obs, health_list_link_names):
    """Per-object health = min over that object's links (same as teleop/playback)."""
    out = {}
    for i, obj_link in enumerate(health_list_link_names):
        obj_name = obj_link.split("@", 1)[0]
        out.setdefault(obj_name, []).append(float(obs["health"][i]))
    return {k: min(v) for k, v in out.items()}


class SmoothRandomActions:
    """
    Low-pass-filtered noise for the arm (i.i.d. noise just jitters in place),
    plus a gripper that randomly toggles open/closed.
    """

    def __init__(self, robot, scale, smoothing, gripper_switch_prob, rng):
        self.robot = robot
        self.arm = robot.arms[0]
        self.arm_dim = robot.part_controllers[self.arm].control_dim
        self.scale = scale
        self.smoothing = smoothing
        self.gripper_switch_prob = gripper_switch_prob
        self.rng = rng
        self.arm_cmd = np.zeros(self.arm_dim)
        self.gripper_cmd = -1.0  # open

    def __call__(self):
        noise = self.rng.uniform(-1.0, 1.0, self.arm_dim)
        self.arm_cmd = self.smoothing * self.arm_cmd + (1.0 - self.smoothing) * noise
        if self.rng.random() < self.gripper_switch_prob:
            self.gripper_cmd *= -1.0

        action_dict = {
            self.arm: np.clip(self.arm_cmd * self.scale, -1.0, 1.0),
            f"{self.arm}_gripper": np.array([self.gripper_cmd]),
        }
        # Mobile bases (PandaOmron): stay in arm mode, base still.
        if "base_mode" in self.robot._action_split_indexes:
            action_dict["base_mode"] = np.array([-1.0])
        return self.robot.create_action_vector(action_dict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="pick_egg", choices=EnvironmentRegistry.list_envs())
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale", type=float, default=0.8, help="Arm action magnitude in [0, 1].")
    parser.add_argument("--smoothing", type=float, default=0.9, help="0 = pure jitter, ->1 = long sweeps.")
    parser.add_argument("--gripper_switch_prob", type=float, default=0.02)
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo viewer instead of saving a video.")
    parser.add_argument("--camera", default=None, help="Camera for the video (default: env's camera).")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--output", default=None, help="MP4 path (default: outputs/random_rollouts/<env>_seed<seed>.mp4)")
    parser.add_argument("--print_every", type=int, default=25)
    args = parser.parse_args()

    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    env_config = EnvironmentRegistry.get(args.env)
    camera = args.camera or env_config.camera_name

    env_kwargs = dict(
        robots=env_config.robot,
        controller_configs=load_composite_controller_config(robot=env_config.robot),
        translucent_robot=False,
        has_renderer=args.viewer,
        has_offscreen_renderer=not args.viewer,
        render_camera=camera,
        ignore_done=True,
        use_camera_obs=False,
        render_segmentation=False,
        control_freq=env_config.control_freq,
        seed=args.seed,
    )
    if args.viewer:
        env_kwargs["renderer"] = "mjviewer"
    env = env_config.damageable_class(**env_kwargs)
    env.initialize_damageable_objects()

    obs, _ = env.reset()
    robot = env.robots[0]
    policy = SmoothRandomActions(robot, args.scale, args.smoothing, args.gripper_switch_prob, rng)

    print(f"\nEnv: {args.env}   robot: {env_config.robot}   action_dim: {env.action_dim}")
    print(f"Tracked parts ({len(env.health_list_link_names)}): {list(env.health_list_link_names)}\n")

    writer = None
    output = None
    if not args.viewer:
        output = args.output or os.path.join(
            _project_root, "outputs", "random_rollouts", f"{args.env}_seed{args.seed}.mp4"
        )
        os.makedirs(os.path.dirname(output), exist_ok=True)
        writer = H264VideoWriter(output, env_config.control_freq, args.width, args.height)

    success = False
    healths = health_by_object(obs, env.health_list_link_names)
    for step in range(args.steps):
        obs, _, _, _ = env.step(policy())
        healths = health_by_object(obs, env.health_list_link_names)
        success = success or bool(env._check_success())

        if args.viewer:
            env.render()
        else:
            frame = env.sim.render(camera_name=camera, width=args.width, height=args.height)[::-1]
            frame = render_health_bar_overlay(np.ascontiguousarray(frame), list(healths.keys()), healths)
            writer.write(frame)

        if step % args.print_every == 0 or step == args.steps - 1:
            summary = "  ".join(f"{k}={v:5.1f}" for k, v in healths.items())
            print(f"step {step:4d}  {summary}")

    if writer is not None:
        writer.close()
    env.close()

    env_health = float(np.mean(list(healths.values()))) if healths else 0.0
    print("\n── Summary ──")
    for name, h in healths.items():
        print(f"  {name:30s} final health = {h:.1f}")
    print(f"  task success        : {success}")
    print(f"  env health (mean)   : {env_health:.1f}")
    print(f"  safe task completion: {is_safe_task_completion(success, env_health)} (threshold {SAFE_ENV_HEALTH_THRESHOLD})")
    if output:
        print(f"\nVideo: {output}")


if __name__ == "__main__":
    main()
