# Do VLMs use vision when controlling the robot?

Zero-shot VLM control of the damage-aware RoboCasa `pick_egg` task (no trained policy).
The VLM picks one high-level command per turn; a Cartesian controller executes it.

- Rollouts: `scripts/vlm_rollout_robocasa.py`
- Ablation sweep + table: `scripts/run_vlm_ablations.py`
- Perception probe: `scripts/probe_robocasa.py`
- Raw logs (gitignored): `outputs/vlm_ablations/<env>_<model>/`, `outputs/vlm_probes/<model>/`

## Conditions

| condition | images | egg position in text | action interface |
|---|---|---|---|
| full | ✅ | ✅ | 3D coordinates |
| blind | ❌ none | ✅ | 3D coordinates |
| black_images | blank frames | ✅ | 3D coordinates |
| other_scene_images | frames from a different seed (egg elsewhere) | ✅ | 3D coordinates |
| conflict_10cm | ✅ | ✅ but shifted 10 cm left | 3D coordinates |
| pointing_with_state | ✅ + pixel grid | ✅ | point at a pixel (lifted to 3D with depth) |
| vision_only | ✅ + pixel grid | ❌ | point at a pixel (lifted to 3D with depth) |

## Metrics

- **lifted**: task success (egg ≥ 5 cm above the counter at any point).
- **egg health**: mean final health (100 = undamaged).
- **grasp on egg / grasp on fake pos**: at the VLM's first gripper close, is the gripper within 3 cm (xy) of the
  true egg / of the shifted position reported in the conflict condition.
- **point err**: median pixel distance between the VLM's click and the egg's true projection.

Caveat for all runs: the gripper only supports a full-force close, so any grasp crushes the egg. Egg health
therefore mostly reflects whether the egg was touched, not how gently.

---

## meta-llama/llama-4-scout (via OpenRouter), 5 seeds, max 12 turns

| condition | episodes | lifted | egg health | grasped | grasp err (cm) | grasp on egg | grasp on fake pos | point err (px) | bad replies |
|---|---|---|---|---|---|---|---|---|---|
| full | 5 | 60% | 0 | 5 | 0.0 | 100% | – | – | 0 |
| blind | 5 | 60% | 20 | 4 | 0.0 | 100% | – | – | 0 |
| black_images | 5 | 40% | 0 | 5 | 0.0 | 100% | – | – | 0 |
| other_scene_images | 5 | 60% | 0 | 5 | 0.0 | 100% | – | – | 0 |
| conflict_10cm | 5 | 0% | 100 | 4 | 10.0 | 0% | 100% | – | 0 |
| pointing_with_state | 5 | 20% | 60 | 5 | 4.3 | 40% | – | 81 | 0 |
| vision_only | 5 | 0% | 60 | 5 | 6.4 | 0% | – | 67 | 1 |

**Perception probe (5 seeds)**

| probe | result |
|---|---|
| locate egg, side camera (`robot0_agentview_right`) | 0% within 25 px, median error 63 px |
| locate egg, wrist camera (`robot0_eye_in_hand`) | 40% within 25 px, median error 32 px |
| gripper open / closed | 40% (chance 50%; always answered "open") |
| egg intact / damaged (red damage tint) | 80% |

**Findings**

1. With coordinates in the text, images make no difference: blind, black and wrong-scene images match the full
   condition, and every grasp lands on the given coordinates.
2. In the conflict test it followed the text every time (4/4 grasps on the fake position, ~10 cm from the real
   egg) and never noticed the mismatch with the images.
3. Without coordinates it cannot localize the egg: its first click was the exact image center `[256, 192]` in
   all 5 seeds regardless of where the egg was, and it never lifted the egg.
4. Higher egg health in the pointing conditions comes from missing the egg, not from careful handling.

Conclusion: Llama 4 Scout acts on the numeric state and essentially ignores the images.

---

## google/gemini-3.5-flash (Vertex AI), 5 seeds, max 12 turns

Same conditions, seeds and turn limit as Llama. Run via Vertex AI (Google Cloud credits), `--max_tokens 8192`
because Gemini reasons before answering. (An earlier partial run on the AI Studio free tier stopped after one
episode because of its 20-requests-per-day quota; it is superseded by this run.)

| condition | episodes | lifted | egg health | grasped | grasp err (cm) | grasp on egg | grasp on fake pos | point err (px) | bad replies |
|---|---|---|---|---|---|---|---|---|---|
| full | 5 | 100% | 0 | 5 | 0.0 | 100% | – | – | 0 |
| blind | 5 | 100% | 0 | 5 | 0.0 | 100% | – | – | 0 |
| black_images | 5 | 100% | 0 | 5 | 0.0 | 100% | – | – | 0 |
| other_scene_images | 5 | 60% | 0 | 4 | 0.0 | 100% | – | – | 1 |
| conflict_10cm | 5 | 0% | 77 | 3 | 10.0 | 0% | 100% | – | 0 |
| pointing_with_state | 5 | 100% | 0 | 5 | 0.1 | 100% | – | 1 | 0 |
| vision_only | 5 | 20% | 80 | 5 | 0.6 | 100% | – | 5 | 0 |

**Perception probe (5 seeds)**

| probe | Gemini 3.5 Flash | Llama 4 Scout |
|---|---|---|
| locate egg, side camera | 40% within 25 px, median 34 px | 0%, median 63 px |
| locate egg, wrist camera | 60% within 25 px, median 16 px | 40%, median 32 px |
| gripper open / closed | 100% | 40% (always "open") |
| egg intact / damaged | 100% | 80% |

**Findings**

1. With coordinates in the text, Gemini also does not need the images: full, blind and black images all lift the
   egg 5/5 (and crush it 5/5; the gripper only closes at full force, although Gemini says it closes "gently").
2. Unlike Llama, Gemini *is affected* by images from the wrong scene (60% vs 100%): it nudged the gripper toward
   the egg it saw in the wrong images, or re-opened the gripper after a good grasp because the wrong images still
   showed an egg on the table. It reads the images, even when they are wrong.
3. When the text position is 10 cm off (conflict), Gemini still sides with the text: all 3 grasps landed on the
   fake position, and in the other 2 episodes it alternated between moving toward the egg it saw (image) and back
   to the reported position (text) for all 12 turns without grasping. It never said that text and images disagree.
4. Without coordinates (vision_only) it found the egg every time: median click error 5 px, all 5 first grasps
   within 3 cm of the egg (Llama: 67 px, 0/5). Only 1/5 lifted, for an interface reason: a click lands on the top
   of the egg and the height is measured from there, so the fingers usually closed above the egg. In 2 episodes it
   saw the egg still on the table and retried; in 2 it wrongly claimed success.
5. With pointing plus coordinates it lifted 5/5 with a 1 px median click error.

Conclusion: Gemini 3.5 Flash *can* ground the egg in the images and its behaviour changes with them, but when the
text gives a position it follows the text, even when the images contradict it.
