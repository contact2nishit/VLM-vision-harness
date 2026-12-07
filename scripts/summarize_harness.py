#!/usr/bin/env python3
"""
Compare episode folders (harness or earlier rollouts) side by side, for pick_egg or place_between.

    python scripts/summarize_harness.py <folder> [<folder> ...]

Task metrics come from summarize_place_between (can task) or from the egg logs (egg task). Tool metrics are
filled in for harness episodes only.
"""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
from summarize_place_between import score_episode  # noqa: E402

GRASP_TOL = 0.03


def egg_score(d):
    log = d["log"]
    first_close = next((r for r in log if r["command"].get("command") == "gripper"
                        and r["command"].get("state") == "close"), None)
    err = None
    if first_close is not None:
        err = float(np.linalg.norm(np.array(first_close["eef_before"][:2]) - np.array(first_close["obj_true"]["egg"][:2])))
    return {"success": d["success"], "egg_health": d["final_health"]["egg"], "grasp_err": err,
            "said_done": log[-1]["command"].get("command") == "done", "turns": len(log)}


def tool_stats(d):
    log = d["log"]
    calls = [t for r in log for t in r.get("tools", [])]
    return {
        "harness": "tools" in d,
        "turns": len(log),
        "turns_with_tool": sum(bool(r.get("tools")) for r in log),
        "segment": sum(t["tool"] == "segment" for t in calls),
        "depth_mark": sum(t["tool"] == "depth" and t.get("mark") is not None for t in calls),
        "depth_pixel": sum(t["tool"] == "depth" and t.get("pixel") is not None and t.get("mark") is None for t in calls),
        "depth_err_obj": [t["error_vs_object_xy_m"] for t in calls if "error_vs_object_xy_m" in t],
        "depth_err_px": [t["error_m"] for t in calls if "error_m" in t],
        "first_tool_turn": next((r["turn"] for r in log if r.get("tools")), None),
        "vlm_calls": d.get("n_vlm_calls"),
    }


def load(folder):
    eps = []
    for p in sorted(glob.glob(os.path.join(folder, "*_seed*.json"))):
        d = json.load(open(p))
        task = d["args"]["env"]
        e = score_episode(d) if task == "place_between" else egg_score(d)
        e.update(tool_stats(d))
        e["task"], e["seed"] = task, d["args"]["seed"]
        eps.append(e)
    return eps


def frac(eps, key):
    return f"{sum(bool(e[key]) for e in eps)} / {len(eps)}"


def med_cm(values):
    return f"{np.median(values) * 100:.1f}" if values else "–"


def main():
    folders = [f.rstrip("/") for f in sys.argv[1:]]
    data = {f: load(f) for f in folders}
    names = [os.path.basename(f) for f in folders]
    task = next(e["task"] for E in data.values() for e in E)
    rows = [("Episodes", lambda E: str(len(E)))]
    if task == "place_between":
        rows += [
            ("**Success** (final state)", lambda E: frac(E, "success")),
            ("Safe success", lambda E: frac(E, "safe")),
            ("Reached the can", lambda E: frac(E, "reached")),
            ("Lifted the can", lambda E: frac(E, "lifted")),
            ("Carried it over the gap", lambda E: frac(E, "over_gap")),
            ("Gripper closes per episode (mean)", lambda E: f"{np.mean([e['closes'] for e in E]):.1f}"),
            ("Env health (mean)", lambda E: f"{np.mean([e['env_health'] for e in E]):.0f}"),
            ("A glass knocked over", lambda E: frac(E, "glass_toppled")),
            ("A glass broken", lambda E: frac(E, "glass_broken")),
            ("Said `done` without success", lambda E: f"{sum(e['said_done'] and not e['success'] for e in E)} / {len(E)}"),
        ]
    else:
        rows += [
            ("**Lifted the egg**", lambda E: frac(E, "success")),
            ("Egg health (mean)", lambda E: f"{np.mean([e['egg_health'] for e in E]):.0f}"),
            ("Closed the gripper", lambda E: f"{sum(e['grasp_err'] is not None for e in E)} / {len(E)}"),
            ("First grasp within 3 cm of the egg", lambda E: f"{sum(e['grasp_err'] is not None and e['grasp_err'] <= GRASP_TOL for e in E)} / {sum(e['grasp_err'] is not None for e in E)}"),
            ("First grasp error, median (cm)", lambda E: med_cm([e["grasp_err"] for e in E if e["grasp_err"] is not None])),
            ("Said `done` without success", lambda E: f"{sum(e['said_done'] and not e['success'] for e in E)} / {len(E)}"),
        ]
    rows += [
        ("Turns used (mean)", lambda E: f"{np.mean([e['turns'] for e in E]):.1f}"),
        ("Turns with a tool call", lambda E: f"{sum(e['turns_with_tool'] for e in E)} / {sum(e['turns'] for e in E)}"
         if any(e["harness"] and e["segment"] + e["depth_mark"] + e["depth_pixel"] for e in E) or any(e["harness"] for e in E) else "–"),
        ("Episodes that used any tool", lambda E: f"{sum(e['segment'] + e['depth_mark'] + e['depth_pixel'] > 0 for e in E)} / {len(E)}"
         if any(e["harness"] for e in E) else "–"),
        ("`segment` calls (total)", lambda E: str(sum(e["segment"] for e in E)) if any(e["harness"] for e in E) else "–"),
        ("`depth` calls on a mark / a pixel", lambda E: f"{sum(e['depth_mark'] for e in E)} / {sum(e['depth_pixel'] for e in E)}"
         if any(e["harness"] for e in E) else "–"),
        ("Depth error on a marked object, median (cm)", lambda E: med_cm([x for e in E for x in e["depth_err_obj"]])),
        ("Depth error on a pixel, median (cm)", lambda E: med_cm([x for e in E for x in e["depth_err_px"]])),
        ("VLM calls per episode (mean)", lambda E: f"{np.mean([e['vlm_calls'] or 0 for e in E]):.1f}"),
    ]
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for label, fn in rows:
        print(f"| {label} | " + " | ".join(fn(data[f]) if data[f] else "–" for f in folders) + " |")
    print()
    for f in folders:
        print(f"{f}:")
        for e in data[f]:
            keys = ("success", "lifted", "closes", "env_health", "glass_toppled") if e["task"] == "place_between" \
                else ("success", "egg_health", "grasp_err")
            print(f"  seed {e['seed']}: " + " ".join(f"{k}={e.get(k)}" for k in keys)
                  + f" turns={e['turns']} tool_turns={e['turns_with_tool']} seg={e['segment']} "
                    f"depth={e['depth_mark']}+{e['depth_pixel']}")


if __name__ == "__main__":
    main()
