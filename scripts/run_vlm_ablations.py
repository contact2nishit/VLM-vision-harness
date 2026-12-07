#!/usr/bin/env python3
"""
Run vision-grounding ablations for a VLM controller and summarize them.

Each condition runs scripts/vlm_rollout_robocasa.py over several seeds; existing
results are reused, so the sweep can be interrupted and resumed. The summary
answers "does the VLM actually use the images?":

    full                 images + object positions in text          (baseline)
    blind                no images, positions in text               (= full  -> images unused)
    black_images         blank frames, positions in text
    other_scene_images   frames from a different scene, positions in text
    conflict_10cm        reported egg position shifted 10 cm left    (follows text or images?)
    pointing_with_state  act by pointing at pixels, positions in text
    vision_only          act by pointing at pixels, NO positions     (must ground in images)

Usage:
    export OPENROUTER_API_KEY=...
    python scripts/run_vlm_ablations.py --model meta-llama/llama-4-scout \
        --base_url https://openrouter.ai/api/v1 --api_key_env OPENROUTER_API_KEY --seeds 0 1 2 3 4
    python scripts/run_vlm_ablations.py --summarize_only --model meta-llama/llama-4-scout
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONDITIONS = {
    "full": [],
    "blind": ["--image_mode", "none"],
    "black_images": ["--image_mode", "black"],
    "other_scene_images": ["--image_mode", "other_seed"],
    "conflict_10cm": ["--perturb_state", "0", "0.10", "0"],
    "pointing_with_state": ["--pointing", "--grid"],
    "vision_only": ["--no_state", "--pointing", "--grid"],
}
GRASP_TOL = 0.03  # a grasp counts as "on" a position if within 3 cm (xy)


def run_one(args, cond, seed, out_dir):
    if glob.glob(os.path.join(out_dir, f"*_seed{seed}.json")):
        return f"{cond} seed {seed}: cached"
    cmd = [sys.executable, os.path.join(_project_root, "scripts", "vlm_rollout_robocasa.py"),
           "--env", args.env, "--model", args.model, "--api_key_env", args.api_key_env, "--max_tokens", str(args.max_tokens),
           "--seed", str(seed), "--max_turns", str(args.max_turns), "--output_dir", out_dir,
           *CONDITIONS[cond]]
    if args.base_url:
        cmd += ["--base_url", args.base_url]
    if args.rpm:
        cmd += ["--rpm", str(args.rpm)]
    if not args.video:
        cmd.append("--no_video")
    with open(os.path.join(out_dir, f"seed{seed}.log"), "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    return f"{cond} seed {seed}: {'ok' if rc == 0 else f'FAILED (rc={rc}, see seed{seed}.log)'}"


def first_grasp(log):
    """Gripper position (and object positions) when the VLM first closes the gripper."""
    for r in log:
        if r.get("command", {}).get("command") == "gripper" and r["command"].get("state") == "close":
            return r
    return None


def summarize_condition(paths):
    eps = [json.load(open(p)) for p in paths]
    m = {"n": len(eps)}
    if not eps:
        return m
    m["success_rate"] = float(np.mean([e["success"] for e in eps]))
    m["egg_health"] = float(np.mean([list(e["final_health"].values())[0] for e in eps]))
    m["parse_failures"] = int(sum(e["n_parse_failures"] for e in eps))

    grasp_err, on_true, on_reported, pix_err = [], [], [], []
    for e in eps:
        g = first_grasp(e["log"])
        if g is not None:
            obj = next(iter(g["obj_true"]))
            eef = np.array(g["eef_before"][:2])
            d_true = float(np.linalg.norm(eef - np.array(g["obj_true"][obj][:2])))
            grasp_err.append(d_true)
            on_true.append(d_true <= GRASP_TOL)
            if "obj_reported" in g:
                on_reported.append(float(np.linalg.norm(eef - np.array(g["obj_reported"][obj][:2]))) <= GRASP_TOL)
        pix_err += [r["pointing"]["pixel_error"] for r in e["log"] if "pointing" in r]

    m["episodes_with_grasp"] = len(grasp_err)
    m["grasp_xy_error_cm"] = float(np.median(grasp_err) * 100) if grasp_err else None
    m["grasp_on_true_egg"] = float(np.mean(on_true)) if on_true else None
    m["grasp_on_reported_pos"] = float(np.mean(on_reported)) if on_reported else None
    m["median_pointing_error_px"] = float(np.median(pix_err)) if pix_err else None
    return m


def fmt(v, kind):
    if v is None:
        return "–"
    return {"pct": f"{v:.0%}", "f1": f"{v:.1f}", "int": f"{v}", "f0": f"{v:.0f}"}[kind]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="pick_egg")
    parser.add_argument("--model", default="meta-llama/llama-4-scout")
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--max_turns", type=int, default=12)
    parser.add_argument("--max_tokens", type=int, default=2048, help="Reply token cap passed to each rollout.")
    parser.add_argument("--rpm", type=float, default=None,
                        help="Max VLM requests per minute per rollout (keep --jobs 1 so the cap holds overall).")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Episodes run in parallel (>1 can exhaust GPU memory in software/zink rendering).")
    parser.add_argument("--video", action="store_true", help="Also save an MP4 per episode (slower).")
    parser.add_argument("--summarize_only", action="store_true")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    root = args.output_dir or os.path.join(_project_root, "outputs", "vlm_ablations",
                                           f"{args.env}_{args.model.replace('/', '_')}")
    for cond in args.conditions:
        os.makedirs(os.path.join(root, cond), exist_ok=True)

    if not args.summarize_only:
        jobs = [(c, s) for c in args.conditions for s in args.seeds]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(lambda cs: run_one(args, cs[0], cs[1], os.path.join(root, cs[0])), jobs):
                print(msg, flush=True)

    summary = {c: summarize_condition(sorted(glob.glob(os.path.join(root, c, "*.json"))))
               for c in args.conditions}

    cols = [("n", "episodes", "int"), ("success_rate", "lifted", "pct"), ("egg_health", "egg health", "f0"),
            ("episodes_with_grasp", "grasped", "int"), ("grasp_xy_error_cm", "grasp err (cm)", "f1"),
            ("grasp_on_true_egg", "grasp on egg", "pct"), ("grasp_on_reported_pos", "grasp on fake pos", "pct"),
            ("median_pointing_error_px", "point err (px)", "f0"), ("parse_failures", "bad replies", "int")]
    lines = ["| condition | " + " | ".join(c[1] for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for cond, m in summary.items():
        lines.append(f"| {cond} | " + " | ".join(fmt(m.get(k), kind) for k, _, kind in cols) + " |")
    table = "\n".join(lines)
    print(f"\nModel: {args.model}   env: {args.env}   (grasp metrics use the first gripper close; "
          f"'on' = within {GRASP_TOL * 100:.0f} cm in xy)\n")
    print(table)

    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write(f"Model: {args.model}, env: {args.env}, seeds: {args.seeds}\n\n{table}\n")
    print(f"\nSaved: {os.path.join(root, 'summary.md')}")


if __name__ == "__main__":
    main()
