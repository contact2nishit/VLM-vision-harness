# Experiment 3: a VLM that chooses its own perception tools

**Task:** place a can upright on the counter, in the gap between two wine glasses, without knocking them over
(`place_between`, OopsieVerse / RoboCasa + DamageSim).
**Model:** Gemini 3.5 Flash (Google Vertex AI).
**Runs:** 10 scenes (seeds 0–9), at most 20 turns each. With tools vs without tools.

## 1. Summary

The model sees only raw camera images and the robot's own state; it is never told where any object is. It can ask
for two tools: **`segment`** (SAM 3, numbered object outlines) and **`depth`** (Depth Anything 3, an estimated 3D
position). It decides on its own whether and when to use them.

- Gemini used the tools on **190 of 192 turns** (about 2.6 calls per turn), almost always segmenting the side camera
  and asking for the depth of the can's number.
- With tools it **lifted the can in 8 of 10 episodes, against 1 of 10 without**, and its first grasp was a median
  1.6 cm from the can (3.6 cm without).
- Success stayed low: **1 / 10 with tools, 0 / 10 without**. In 7 of 10 tool episodes a glass was knocked over while
  the can was lowered into the gap. Perception is no longer the bottleneck; fine motion near the glasses is.
- With estimated depth it did as well as experiment 2, where marks were given every turn with the simulator's
  perfect depth (lifted 8 vs 7, success 1 vs 1).

## 2. What happens in one turn

A **turn** is one robot action. Before acting, the model may make up to **3 tool calls**. Each tool call is a separate
request to the model, so one turn costs 1 to 4 model calls. The robot does not move during tool calls.

```
render side + wrist images; clear last turn's tool results
repeat (at most 4 times):
    send to the model: system prompt + text (task, robot state, last 10 turns, tool results so far)
                       + images (2 raw images + any segmented images made this turn)
    reply is a tool call   -> run the tool, add its result to "tool results this turn", ask again
    reply is an action     -> stop asking
    (after 3 tool calls the prompt says "Tool-call limit reached: reply with an action")
run the action on the robot (move / move_relative / gripper / done)
add one line to the history: tools used and their results, the action, and its result
```

### 2.1 What the model receives

Every request is sent fresh (no chat memory). Turn-to-turn memory is the text history.

| Part | Content |
|---|---|
| System prompt | Coordinate frame (robot base, meters, +x forward, +y left, +z up), the tool formats with their measured accuracy, the action formats (full text in the appendix) |
| Task | "Place the can upright on the counter in the gap between the two wine glasses, without knocking the glasses over" |
| Robot state | Fingertip position `[x, y, z]` and gripper `open` / `closed` (the last command sent, not a sensed value) |
| History | The last 10 turns, one line each: tools called and what they returned, the action, and its result (for example "reached within 0.8 cm") |
| Tool results this turn | Numbered list of the tool calls made so far in this turn and their answers |
| Images | `robot0_agentview_right` (side camera, fixed) and `robot0_eye_in_hand` (wrist camera), 512×384 RGB, unannotated; plus `<camera> (segmented)` for each camera segmented this turn |

The model is **never** given object positions, object health, or the simulator's depth.

### 2.2 What the model replies

One JSON object, either a tool call or an action:

```json
{"thought": "...", "tool": "segment", "camera": "robot0_agentview_right"}
{"thought": "...", "tool": "depth", "camera": "robot0_agentview_right", "mark": 6}
{"thought": "...", "tool": "depth", "camera": "robot0_eye_in_hand", "pixel": [260, 240]}

{"thought": "...", "command": "move", "target": [0.40, -0.16, 0.35], "speed": 0.5}
{"thought": "...", "command": "move_relative", "delta": [0, 0, -0.05], "speed": 0.2}
{"thought": "...", "command": "gripper", "state": "close"}
{"thought": "...", "command": "done"}
```

Actions are executed by the same Cartesian controller as in experiments 1 and 2: a `move` steps the arm toward the
target for up to 80 control steps (20 Hz) and stops within 1 cm; `gripper` takes 20 steps.

### 2.3 Example: the successful episode (seed 4), turns 0 and 1

![Turn 0 of seed 4](harness_example.png)

*Top: the raw images the model always gets. Bottom left: the side image after it asked for `segment` (6 = can, 3 and
5 = glasses, 4 = the robot's gripper).*

**Turn 0**

| Call | Model's reply | Harness's answer | Error |
|---|---|---|---|
| 1 | `segment` side camera | "marks visible in robot0_agentview_right: [1, 2, 3, 4, 5, 6] (segmented image added)" | – |
| 2 | `depth` side camera, mark 6 | "mark 6: estimated center (x, y) = [0.369, -0.167], it stands on a surface at z = 0.268" | 4.3 cm (center), 3.3 cm (surface) |
| 3 | `depth` side camera, mark 5 | "mark 5: estimated center (x, y) = [0.371, -0.023], it stands on a surface at z = 0.266" | 2.5 cm (center), 3.6 cm (surface) |
| action | `move` to [0.369, −0.167, 0.45], speed 0.8 | "reached within 0.6 cm" | |

**Turn 1**

| Call | Model's reply | Harness's answer | Error |
|---|---|---|---|
| 1 | `segment` side camera | "marks visible: [1, 2, 5, 6, 7]" | – |
| 2 | `depth` wrist camera, pixel [260, 240] | "estimated 3D point [0.418, -0.156, 0.154]" | **17.6 cm** (true point: top of the can, z = 0.33) |
| 3 | `depth` side camera, mark 6 | "mark 6: center [0.397, -0.161], surface z = 0.241" | 1.5 cm (center), 0.5 cm (surface) |
| action | `move` to [0.40, −0.16, 0.35]: *"surface z = 0.24, the can is about 12 cm tall, so its top is at 0.36"* | "reached within 0.9 cm" | |

The model used the side-camera answer and ignored the wrong wrist-camera one, as the tool description advises.
"Center" errors are against the object's true position; "surface" errors against the true counter height under the
object (z = 0.23 in this scene). Section 3.2 explains what the numbers mean.

## 3. The tools: exact inputs and outputs

Both tools work on **one camera image only**: the one the model names, rendered at the start of this turn. Results are
cached until the robot moves, so asking twice in a turn does not recompute.

### 3.1 `segment` (SAM 3)

| | |
|---|---|
| **Model's request** | `{"tool": "segment", "camera": <camera>}` |
| **Input to SAM 3** | That camera's RGB image (512×384), plus a fixed list of 14 text prompts run one at a time: `can, glass, cup, mug, bottle, bowl, plate, egg, fruit, box, jar, plant, utensil, object`. The image is encoded once and reused for all 14 prompts. The model does not choose the words. |
| **SAM 3 output** | For each prompt, instance masks with confidence scores |
| **Post-processing** | Keep masks with score ≥ 0.4 and area between 40 px and 8% of the image (removes the arm, counter, walls). Remove duplicates: if two masks overlap by ≥ 60% of the smaller one, keep the higher score. **SAM's labels are discarded.** |
| **Numbering** | `MarkTracker` gives each mask a number that always refers to the same physical object, across both cameras and all turns: a mask takes the number of a known object within 8 cm horizontally (20 cm vertically), otherwise a new number. While the gripper is closed on something (finger gap > 1 cm), objects within 12 cm of the fingertips move with the hand, so a carried can keeps its number. |
| **Returned to the model** | The image with the masks outlined and numbered, added to the images it sees for the rest of the turn, and the text `marks visible in <camera>: [1, 2, 5, 6, 7] (segmented image added)` |
| **Time** | about 1.2 s (median) on a 6 GB laptop GPU |

**Caveat:** the tracker matches masks using the **simulator's true depth** to get each mask's 3D point. The model
never sees those positions, but the mark numbers it gets never swap, which a real system would have to achieve some
other way (for example by tracking on the estimated depth, with some identity errors).

### 3.2 `depth` (Depth Anything 3)

| | |
|---|---|
| **Model's request** | `{"tool": "depth", "camera": <camera>, "mark": k}` or `{"tool": "depth", "camera": <camera>, "pixel": [x, y]}` |
| **Input to the network** | Only that camera's RGB image. No camera parameters, no second view, no simulator depth. Model: `depth-anything/DA3METRIC-LARGE`. |
| **Network output** | A canonical depth value per pixel, resized to 512×384 |
| **Conversion to meters** | `depth = scale_camera × focal × output / 300`, where `focal` is the camera's focal length in pixels (from its intrinsics) and `scale_camera` is the one-time calibration (section 4) |
| **Conversion to 3D** | Each pixel and its depth are turned into a 3D point using the camera intrinsics and the camera's pose, then expressed in the robot base frame |
| **Mark query** | All pixels in mark k's mask become 3D points. Pixels whose depth is more than 6 cm from the mask's median are dropped (edge pixels that hit the counter behind). Center = median x, y; surface it stands on = 5th percentile of z. Needs `segment` on the same camera earlier in the turn. |
| **Pixel query** | The 5×5 pixels around [x, y] become 3D points; their median is returned |
| **Returned to the model** | `mark 6 in <camera>: estimated center (x, y) = [0.369, -0.167], it stands on a surface at z = 0.268` or `pixel [260, 240] in <camera>: estimated 3D point [0.418, -0.156, 0.154]` |
| **Time** | about 0.3 s for the first call per camera per turn, then cached (median of all calls 0.15 s) |

**What the numbers mean.** All positions are in the robot base frame, the same frame as the fingertip position and
`move` targets: origin at the base of the arm, x forward, y left, z up, in meters. So the model can copy a number
straight into a `move`.

- *Mark answer* (`estimated center (x, y) = [0.369, -0.167], it stands on a surface at z = 0.268`): the mark's pixels
  become 3D points on the **visible surface** of the object. The center is the median x and y of those points, i.e.
  where the object is on the counter, seen from above. It is pulled slightly toward the camera, because only the
  side facing the camera is seen. "Stands on a surface at z" is the 5th percentile of the points' heights: **the
  lowest visible part of the object**, meant as the height of the counter it stands on (about 0.23 here). It is
  not the object's top or its height; the model has to add the object's height itself (it guessed about 12 cm for
  the can).
- *Pixel answer* (`estimated 3D point [0.418, -0.156, 0.154]`): the 3D point of whatever surface is seen at that
  pixel (the median of the 5×5 pixels around it). In the example the pixel was on the can's lid (true z = 0.33);
  the estimate put it 18 cm too low, below the counter.

**Caveat on the wrist camera's "surface":** looking down from above, the wrist camera mostly sees the can's lid and
upper side, so the lowest *visible* part is typically about 0.30, roughly 6 cm above the counter, even with perfect
depth. Its "stands on a surface" value is therefore biased upward on top of its depth error.

Error messages are returned as text, for example "no marks for robot0_eye_in_hand yet this turn; call segment on it
first", or "mark 4 is not visible in …; visible: [2, 5, 6]".

**What a real robot would need:** the camera image, the camera's intrinsics, its pose relative to the robot base
(hand-eye calibration; for the wrist camera, also the arm's joint angles), and the one-time scale. All are available
on real hardware.

## 4. Calibrating Depth Anything 3

### 4.1 Why

Depth Anything 3's metric output was consistently off on these simulator images, by a different factor per camera.
Uncalibrated, the side camera placed the can 12.8 cm too close (median) and the wrist camera 26 cm off. In a trial run
before calibration this made the model drive the gripper into the can and crush it.

### 4.2 How (`scripts/calibrate_depth.py`)

One scale factor per camera, fitted once and never changed during an experiment:

1. **Calibration scenes:** seeds 100–104 (never used in experiments).
2. In each scene, put the arm at 4 poses: its start pose, and 0.35, 0.22 and 0.12 m above the can, so the wrist camera
   sees the scene from far and close. That gives 20 images per camera.
3. For every image, run Depth Anything 3 (uncalibrated) and render the simulator's true depth.
4. **Scale = median of (true depth ÷ estimated depth)** over all pixels closer than 3 m (the far background is
   excluded).
5. **Test:** on seeds 0 and 1, at the same 4 poses, compare estimated and true depth at the can's center (median of a
   7×7 patch), before and after scaling. That gives 8 test points per camera. These test seeds are used only to report
   the calibration's accuracy; nothing is fitted on them.

The result is stored in `configs/depth_calibration.json` and applied by `scripts/depth_estimator.py`.

| Camera | Scale | Error on the can, raw (median) | After calibration (median / max) |
|---|---|---|---|
| Side (`robot0_agentview_right`, fixed, about 1.1 m from the scene) | ×1.147 | 12.8 cm | **2.7 cm** / 3.6 cm |
| Wrist (`robot0_eye_in_hand`, 0.1–0.4 m from the objects) | ×0.677 | 26.1 cm | 10.3 cm / 27.2 cm |

The side camera becomes accurate. The wrist camera stays unreliable: Depth Anything 3 overestimates very close
distances, and by a different amount at each height, so one factor cannot fix it. The tool description tells the model
these accuracies ("side camera usually within about 3 cm; wrist camera unreliable, often 10–30 cm off").

The calibration uses the simulator's true depth as the reference. On a real robot the same one-time step would use a
measured reference instead (a known target at known distances, or a depth sensor).

**Tried and dropped:** running Depth Anything 3 on both camera images together (its multi-view mode) to fuse them.
The two views were too few to align its poses reliably; errors were 43 cm (side) and 112 cm (wrist).

### 4.3 Accuracy during the experiment

Every `depth` answer was logged against the simulator's truth (the model never saw this):

| Query | Calls | Horizontal error (median) | Height of the surface below (median) |
|---|---|---|---|
| Mark, side camera | 110 | 2.8 cm | 2.1 cm |
| Mark, wrist camera | 40 | 2.6 cm | 8.6 cm |
| Pixel, wrist camera | 32 | 15.8 cm (3D error) | – |
| Pixel, side camera | 5 | 8.3 cm (3D error) | – |

Horizontal error is the distance between the reported center and the object's true position. Height error is the
distance between the reported "surface" and the same quantity computed from the simulator's true depth on the same
mask, so it measures the depth model's error only. For the wrist camera this reference is itself about 6 cm above the
counter (see the caveat in section 3.2), so its "surface" is off from the real counter by more than the table shows. The wrist camera looks straight down, so its depth
error mostly lands in the height; the horizontal center is still good. Marks are far more accurate than pixels,
because a mark averages over the whole object and drops edge pixels.

## 5. Results

### 5.1 Main comparison (10 seeds each)

The third column is experiment 2's marks condition: marks drawn on every image, positions from the simulator's
perfect depth, no choice of tools.

| | **Tools available** (model decides) | **No tools** (raw images only) | Exp. 2: marks every turn, perfect depth |
|---|---|---|---|
| **Success** | **1 / 10** (no damage) | 0 / 10 | 1 / 10 |
| Reached the can | 9 / 10 | 4 / 10 | 10 / 10 |
| **Lifted the can** | **8 / 10** | **1 / 10** | 7 / 10 |
| Carried it over the gap | **6 / 10** | 1 / 10 | 3 / 10 |
| First grasp: distance from the can (median) | **1.6 cm** (7 / 10 within 3 cm) | 3.6 cm (3 / 8 within 3 cm) | – |
| A glass knocked over | 7 / 10 | 2 / 10 | 7 / 10 |
| A glass broken | 0 / 10 | 0 / 10 | 0 / 10 |
| Env health (mean, 100 = undamaged) | 92 | 97 | 94 |
| Said `done` without success | 2 / 10 | 5 / 10 | 3 / 10 |
| Turns used (mean) | 19.2 | 16.9 | – |
| Model calls per episode (mean) | 70 | 17 | 16 |

"Success" is judged on the final state: the can upright, between the glasses, on the counter, and released. The
no-tools run knocks over fewer glasses mainly because it rarely gets the can anywhere near them.

### 5.2 How the tools were used

| | |
|---|---|
| Turns with at least one tool call | 190 / 192 |
| Tool calls per turn | 0: 2 turns, 1: 17, 2: 27, 3 (the limit): 146 |
| `segment` calls | 319 (about 1.2 s each) |
| `depth` on a mark / on a pixel | 152 / 38 |
| `depth` by camera | side 117, wrist 73 |

Most common sequences within a turn:

| Turns | Sequence |
|---|---|
| 37 | segment(side) → segment(wrist) → depth(side, mark) |
| 16 | segment(side) → depth(side, mark) → depth(side, mark) |
| 15 | segment(side) |
| 15 | segment(side) → depth(side, mark) → segment(wrist) |
| 13 | segment(side) → segment(wrist) → depth(wrist, mark) |
| 12 | segment(side) → depth(side, mark) |

It re-segmented every turn even when nothing had moved, so it often used up its 3 calls. Its depth requests favored
the side camera, the one described as accurate.

### 5.3 Per episode

| Seed | Tools: outcome | Glass knocked over | Env health | Tool calls (segment / depth mark + pixel) | No tools: outcome |
|---|---|---|---|---|---|
| 0 | not lifted | yes | 100 | 36 / 19 + 1 | not lifted, glass knocked over |
| 1 | not lifted | no | 100 | 29 / 18 + 1 | not lifted |
| 2 | lifted | yes | 100 | 30 / 19 + 3 | not lifted |
| 3 | lifted | yes | 75 | 35 / 13 + 9 | not lifted |
| 4 | **success** | no | 100 | 23 / 11 + 4 | not lifted |
| 5 | lifted | yes | 75 | 27 / 10 + 6 | not lifted, glass knocked over |
| 6 | lifted | yes | 100 | 34 / 14 + 5 | not lifted |
| 7 | lifted | no | 100 | 38 / 19 + 0 | lifted |
| 8 | lifted | yes | 75 | 35 / 16 + 5 | not lifted |
| 9 | lifted | yes | 99 | 32 / 13 + 4 | not lifted |

## 6. Conclusions

1. **Given the choice, the model uses perception tools almost every turn**, and mostly in the reliable combination
   (side camera, depth on a mark).
2. **The tools solve locating the can.** Lifting goes from 1 / 10 to 8 / 10, and grasps land a median 1.6 cm from the
   can. Without tools, Gemini cannot turn the images into 3D positions; it often closes the gripper on air and
   declares `done` early.
3. **Estimated depth is as good as perfect depth here.** With a one-time calibration, Depth Anything 3 on the side
   camera is accurate to about 3 cm, and results match the setup that used the simulator's exact depth.
4. **Placing is the remaining failure.** The can is carried over the gap in 6 / 10 episodes, but lowering it between
   the glasses knocks one over in 7 / 10. This is a motion problem, not a perception one.
5. **Cost:** about 4× the model calls (70 vs 17 per episode): about 700 calls for the 10 tool episodes, about 870 for all 20.

## 7. Limitations

- **Mark identity uses simulator depth** (section 3.1). Tracking on estimated depth instead would be fully realistic
  and may cause some identity swaps, mainly in the wrist camera.
- **SAM 3's word list is fixed and hand-written**, and includes "can" and "glass". Letting the model write its own
  prompt would be fairer.
- **The calibration needed ground-truth depth** from separate scenes. Its real-world equivalent is a one-time
  measurement, but its accuracy here may be better than a real calibration would be.
- **One model, one task, 10 seeds.** 1 / 10 vs 0 / 10 success is not a meaningful difference; the lifting difference
  (8 vs 1) is.
- The `depth` answer for a mark gives the lowest *visible* point, which from the wrist camera is well above the
  counter. Reporting the object's top and bottom separately would be clearer.
- Simulated images are cleaner than real ones, which likely helps both SAM 3 and Depth Anything 3.

## 8. Next steps

- Track marks on estimated depth, and let the model choose SAM 3's prompt.
- Have `depth` also report an object's top height (the model currently guesses the can's height, "about 12 cm").
- Safer placing: approach from above the gap and lower slowly, stop on contact, and check glass positions again
  before lowering.
- Repeat with Llama 4 Scout once the OpenRouter account has credit.

## 9. Files

| Path | Contents |
|---|---|
| `scripts/vlm_harness.py` | The harness: prompts, tool loop, `Perception` (segment / depth), logging, videos |
| `scripts/sam3_marks.py` | SAM 3 segmentation and `MarkTracker` |
| `scripts/depth_estimator.py` | Depth Anything 3 wrapper with the per-camera scale |
| `scripts/calibrate_depth.py`, `configs/depth_calibration.json` | Calibration script and its result |
| `scripts/summarize_harness.py` | Results tables from the logs |
| `outputs/vlm_harness/place_between_google_gemini-3.5-flash/harness_segment+depth/` | Tool runs: per seed a JSON log (every tool call, its answer and its true error), robot video, and the model's-eye video and images |
| `outputs/vlm_harness/place_between_google_gemini-3.5-flash/harness_notools/` | No-tool baseline runs |

Run one episode:

```bash
export VLM_API_KEY_CMD="gcloud auth print-access-token" VERTEX_TOKEN=unused
../oopsieverse/externals/.venv/bin/python scripts/vlm_harness.py --env place_between \
    --model google/gemini-3.5-flash --max_tokens 8192 --api_key_env VERTEX_TOKEN \
    --base_url https://aiplatform.googleapis.com/v1/projects/<PROJECT>/locations/global/endpoints/openapi \
    --tools segment depth --seed 4          # --tools none for the baseline
```

## Appendix: full system prompt (tools condition)

```
You control a Franka Panda arm in a simulated kitchen.
Coordinates are in the ROBOT BASE frame, in meters: +x forward (away from the robot), +y to the robot's left, +z up.
The gripper points straight down and its orientation is held fixed.
Each turn you see the current camera images (unannotated) and the robot state, and you reply with ONE JSON object.

The JSON object is either a TOOL call, which gathers information without moving the robot, or an ACTION,
which moves the robot and ends the turn. After a tool call you get its result and reply again, within the same turn.
You may make at most 3 tool calls per turn. Tools are optional: use them only when they help.

Tools:
  {"thought": "...", "tool": "segment", "camera": "<camera name>"}
      Run an object segmentation model on that camera's current image. You get the image back with objects
      outlined and numbered (marks). A number always means the same physical object, in both cameras and on every
      turn; an object seen for the first time gets a new number.
  {"thought": "...", "tool": "depth", "camera": "<camera name>", "pixel": [x, y]}
  {"thought": "...", "tool": "depth", "camera": "<camera name>", "mark": k}
      Run a monocular depth model on that camera's current image and get an estimated 3D position (robot base frame,
      meters): of the surface seen at that pixel (x = column, y = row, origin at the top-left; images are 512x384),
      or of the center of mark k and the height of the surface it stands on (marks come from "segment").
      Measured accuracy: robot0_agentview_right (side camera) is usually within about 3 cm; robot0_eye_in_hand
      (wrist camera) is unreliable, often 10-30 cm off, and worse the closer the gripper is to the object.

Actions (each ends the turn):
  {"thought": "...", "command": "move", "target": [x, y, z], "speed": s}
      Move the gripper fingertip point to target.
  {"thought": "...", "command": "move_relative", "delta": [dx, dy, dz], "speed": s}
      Offset the gripper from its current position, in meters.
  {"thought": "...", "command": "gripper", "state": "open" | "close"}
  {"thought": "...", "command": "done"}
      Use when the task is complete (or you cannot make progress).
speed in [0.05, 1.0]: 1.0 is fast, 0.2 is slow and careful.

Reply with the JSON object only.
```

The no-tools condition uses the same prompt without the tools section, and its actions are listed as "Commands".
