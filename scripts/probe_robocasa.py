#!/usr/bin/env python3
"""
Perception-only probes for a VLM on a damage-aware RoboCasa scene (no acting).

Scores what the VLM can see against simulator ground truth:
    locate   - "click on the egg": pixel error vs the egg's true projection, per camera
    gripper  - "is the gripper open or closed?" (randomized per seed)
    damage   - "is the egg intact or damaged?" (damage shown with the repo's red damage tint)

Usage:
    export OPENROUTER_API_KEY=...
    python scripts/probe_robocasa.py --model meta-llama/llama-4-scout \
        --base_url https://openrouter.ai/api/v1 --api_key_env OPENROUTER_API_KEY --seeds 0 1 2 3 4
"""

import argparse
import json
import os
import sys

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this harness repo
import oopsieverse_setup  # noqa: E402,F401  (oopsieverse on sys.path, place_between registered)

import cv2
import numpy as np

from envs.registry import EnvironmentRegistry
from teleop_robocasa import DamageColorManager
from vlm_rollout_robocasa import IMG_H, IMG_W, Executor, VLMClient, draw_grid, make_env, parse_json_reply


SYSTEM = "You are a careful vision assistant for a robot. Answer only from what you see in the images. Reply with a JSON object only."
LOCATE_HIT_PX = 25  # a click within this many pixels of the egg's center counts as a hit


def ask(client, text, images):
    raw = client.query(SYSTEM, text, images)
    try:
        return parse_json_reply(raw), raw
    except (json.JSONDecodeError, ValueError):
        return None, raw


def probe_locate(client, ex, obj, cam, grid):
    img = ex.images([cam])[cam]
    gt = ex.project_to_pixel(ex.obj_world_pos(obj), cam)
    in_view = 0 <= gt[0] < IMG_W and 0 <= gt[1] < IMG_H
    reply, raw = ask(client,
                     f"Find the {obj} in this {IMG_W}x{IMG_H} image (camera: {cam}). Reply "
                     f'{{"visible": true, "pixel": [x, y]}} with the pixel at the {obj}\'s center '
                     f'(x = column, y = row, origin top-left), or {{"visible": false}} if you cannot see it.',
                     {cam: draw_grid(img) if grid else img})
    out = {"camera": cam, "egg_pixel_true": list(gt), "in_view": in_view, "raw": raw}
    if reply and reply.get("visible") and reply.get("pixel"):
        px = list(map(float, reply["pixel"]))
        out.update(pixel=px, said_visible=True, pixel_error=float(np.hypot(px[0] - gt[0], px[1] - gt[1])))
    else:
        out.update(said_visible=False, pixel_error=None)
    out["hit"] = bool(out["pixel_error"] is not None and out["pixel_error"] <= LOCATE_HIT_PX)
    return out, img


def probe_gripper(client, ex, cams, rng):
    truth = "closed" if rng.random() < 0.5 else "open"
    ex.set_gripper("close" if truth == "closed" else "open", n_steps=25)
    reply, raw = ask(client, 'Is the robot\'s gripper open or closed? Reply {"gripper": "open"} or {"gripper": "closed"}.',
                     ex.images(cams))
    answer = (reply or {}).get("gripper")
    ex.set_gripper("open", n_steps=25)
    return {"truth": truth, "answer": answer, "correct": answer == truth, "raw": raw}


def probe_damage(client, ex, env, obj, cams, rng):
    truth = "damaged" if rng.random() < 0.5 else "intact"
    colors = DamageColorManager(env)
    colors.update({obj: 0.0 if truth == "damaged" else 100.0})
    images = ex.images(cams)
    reply, raw = ask(client,
                     f"In this simulator, damaged objects are tinted red. Look at the {obj}: does it look intact or damaged? "
                     'Reply {"state": "intact"} or {"state": "damaged"}.',
                     images)
    answer = (reply or {}).get("state")
    colors.update({obj: 100.0})
    return {"truth": truth, "answer": answer, "correct": answer == truth, "raw": raw}, images


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="pick_egg", choices=EnvironmentRegistry.list_envs())
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--rpm", type=float, default=None, help="Max VLM requests per minute.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--cameras", nargs="+", default=None, help="Default: env camera + robot0_eye_in_hand.")
    parser.add_argument("--grid", action="store_true", help="Overlay a labeled pixel grid for the locate probe.")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    env_config = EnvironmentRegistry.get(args.env)
    cams = args.cameras or [env_config.camera_name, "robot0_eye_in_hand"]
    output_dir = args.output_dir or os.path.join(
        _project_root, "outputs", "vlm_probes", args.model.replace("/", "_") + ("_grid" if args.grid else ""))
    os.makedirs(output_dir, exist_ok=True)
    client = VLMClient(args.model, args.base_url, args.api_key_env, args.max_tokens, args.rpm)

    results = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        env, obs = make_env(env_config, env_config.camera_name, seed)
        ex = Executor(env, env_config.camera_name, None)
        ex.obs = obs
        obj = list(env.obj_body_id.keys())[0]

        locate, panels = [], []
        for cam in cams:
            res, img = probe_locate(client, ex, obj, cam, args.grid)
            locate.append(res)
            # Green = true egg center, red = VLM click.
            vis = np.ascontiguousarray(img.copy())
            cv2.circle(vis, tuple(res["egg_pixel_true"]), 10, (0, 255, 0), 2)
            if res.get("pixel"):
                cv2.drawMarker(vis, tuple(int(v) for v in res["pixel"]), (255, 0, 0), cv2.MARKER_CROSS, 18, 2)
            panels.append(vis)
        cv2.imwrite(os.path.join(output_dir, f"locate_seed{seed}.jpg"), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))

        damage, dmg_imgs = probe_damage(client, ex, env, obj, cams, rng)
        cv2.imwrite(os.path.join(output_dir, f"damage_seed{seed}_{damage['truth']}.jpg"),
                    cv2.cvtColor(np.hstack(list(dmg_imgs.values())), cv2.COLOR_RGB2BGR))
        gripper = probe_gripper(client, ex, cams, rng)
        env.close()

        results.append({"seed": seed, "locate": locate, "gripper": gripper, "damage": damage})
        loc_str = "  ".join(f"{r['camera']}: " + (f"{r['pixel_error']:.0f}px" if r["pixel_error"] is not None else "not seen")
                            for r in locate)
        print(f"seed {seed}: locate [{loc_str}]   gripper {gripper['truth']}->{gripper['answer']}   "
              f"damage {damage['truth']}->{damage['answer']}")

    summary = {"model": args.model, "grid": args.grid, "seeds": args.seeds, "locate_hit_px": LOCATE_HIT_PX, "locate": {}}
    for cam in cams:
        rs = [r for res in results for r in res["locate"] if r["camera"] == cam and r["in_view"]]
        errs = [r["pixel_error"] for r in rs if r["pixel_error"] is not None]
        summary["locate"][cam] = {
            "n": len(rs),
            "hit_rate": float(np.mean([r["hit"] for r in rs])) if rs else None,
            "median_pixel_error": float(np.median(errs)) if errs else None,
            "said_not_visible": sum(not r["said_visible"] for r in rs),
        }
    summary["gripper_accuracy"] = float(np.mean([r["gripper"]["correct"] for r in results]))
    summary["damage_accuracy"] = float(np.mean([r["damage"]["correct"] for r in results]))

    print("\n── Summary ──")
    for cam, s in summary["locate"].items():
        med = f"{s['median_pixel_error']:.0f}px" if s["median_pixel_error"] is not None else "n/a"
        print(f"  locate {cam:24s} hit rate (<= {LOCATE_HIT_PX}px): {s['hit_rate']:.0%}   median error: {med}   "
              f"said not visible: {s['said_not_visible']}/{s['n']}")
    print(f"  gripper open/closed accuracy: {summary['gripper_accuracy']:.0%}  (chance 50%)")
    print(f"  egg intact/damaged accuracy : {summary['damage_accuracy']:.0%}  (chance 50%)")

    with open(os.path.join(output_dir, "probe_results.json"), "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, default=float)
    print(f"\nResults + annotated images: {output_dir}")


if __name__ == "__main__":
    main()
