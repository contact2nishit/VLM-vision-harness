# VLM-vision-harness

Tests whether vision-language models (VLMs) used directly as robot policies actually use what they see.
A VLM gets camera images (and sometimes object positions as text) each turn and replies with one command;
a Cartesian controller executes it in a damage-aware simulator ([OopsieVerse](https://github.com/UT-Austin-RobIn/oopsieverse):
RoboCasa kitchens + DamageSim). Inputs are changed on purpose (no images, wrong-scene images, wrong positions in the
text, images only) to see whether the model's behavior depends on the images.

Results and a full write-up: [`experiments/vlm_grounding/SUMMARY.md`](experiments/vlm_grounding/SUMMARY.md)
(PDF alongside), detailed egg-task tables in [`RESULTS.md`](experiments/vlm_grounding/RESULTS.md).

## Layout

| Path | Contents |
|---|---|
| `scripts/vlm_rollout_robocasa.py` | One episode with a VLM: prompts, action interfaces (coordinates, pointing, SAM 3 marks), executor, logging, videos |
| `scripts/run_vlm_ablations.py` | Egg-task conditions over seeds + results table |
| `scripts/probe_robocasa.py` | Perception probe (locate the egg, gripper state, damage) |
| `scripts/sam3_marks.py` | SAM 3 segmentation, numbered marks, `MarkTracker` (stable mark numbers) |
| `scripts/summarize_place_between.py` | Scores can-between-glasses episodes |
| `scripts/random_rollout_robocasa.py` | Random-action rollouts (also provides the video writer) |
| `scripts/vlm_harness.py` | **Tool-using harness**: the VLM sees raw images and may call `segment` (SAM 3) and `depth` (Depth Anything 3) before each action |
| `scripts/depth_estimator.py`, `scripts/calibrate_depth.py` | Depth Anything 3 wrapper and one-time per-camera calibration (`configs/depth_calibration.json`) |
| `scripts/summarize_harness.py` | Compares harness and earlier episode folders, including tool usage |
| `scripts/oopsieverse_setup.py` | Puts oopsieverse on `sys.path` and registers `place_between` with it at runtime |
| `harness_envs/place_between.py` | The can-between-two-wine-glasses task |
| `experiments/vlm_grounding/` | Summary report, results, figures |
| `docs/` | Literature review and research notes |
| `outputs/` | Episode logs, videos, probe images (not tracked by git) |

## Setup

1. Install oopsieverse (with RoboCasa and robosuite) following its README. This repo expects it next to this one
   (`../oopsieverse`); otherwise set `OOPSIEVERSE_ROOT=/path/to/oopsieverse`. Nothing inside oopsieverse is changed.
2. Use oopsieverse's Python environment and add: `openai`, `transformers>=5` (SAM 3), `torch`. RoboCasa needs
   `numpy==2.2.5`; re-pin it if installing `transformers` upgrades numpy.
3. Depth Anything 3 (harness `depth` tool): clone `https://github.com/ByteDance-Seed/Depth-Anything-3` into
   `externals/` and install it with `pip install --no-deps -e externals/Depth-Anything-3` plus `omegaconf addict
   plyfile pycolmap trimesh evo moviepy==1.0.3` (its own requirements pin `numpy<2`, which breaks RoboCasa).
4. SAM 3 (`--marks`, harness `segment` tool) needs a Hugging Face login with access to `facebook/sam3` and about 2 GB of GPU memory.
   Run one SAM 3 job at a time on a 6 GB GPU.

## API keys

Keys are read from environment variables, never from files.

```bash
# OpenRouter (e.g. Llama 4 Scout)
export OPENROUTER_API_KEY=...
--model meta-llama/llama-4-scout --base_url https://openrouter.ai/api/v1 --api_key_env OPENROUTER_API_KEY

# Google Vertex AI (Gemini); the token is refreshed automatically via VLM_API_KEY_CMD
export VLM_API_KEY_CMD="gcloud auth print-access-token" VERTEX_TOKEN=unused
--model google/gemini-3.5-flash --max_tokens 8192 --api_key_env VERTEX_TOKEN \
  --base_url https://aiplatform.googleapis.com/v1/projects/<PROJECT>/locations/global/endpoints/openapi
```

Unset `VLM_API_KEY_CMD` when calling a non-Google endpoint.

## Examples

```bash
PY=../oopsieverse/externals/.venv/bin/python

# Egg task, all conditions, 5 seeds
$PY scripts/run_vlm_ablations.py --env pick_egg --model <model> --base_url <url> --api_key_env <VAR> --seeds 0 1 2 3 4

# Can between glasses, images with SAM 3 marks only (no object positions in the text)
$PY scripts/vlm_rollout_robocasa.py --env place_between --model <model> --base_url <url> --api_key_env <VAR> \
    --marks --no_state --max_turns 20 --seed 0 --output_dir outputs/vlm_ablations/place_between_<model>/marks_nostate

# Tool-using harness: the model decides whether to segment and/or estimate depth (use --tools none for the baseline)
$PY scripts/vlm_harness.py --env place_between --model <model> --base_url <url> --api_key_env <VAR> \
    --max_tokens 8192 --tools segment depth --seed 0
$PY scripts/summarize_harness.py outputs/vlm_harness/place_between_<model>/harness_*

# Score them
$PY scripts/summarize_place_between.py outputs/vlm_ablations/place_between_*/marks_nostate
```

Each rollout writes a JSON log, a robot video (`.mp4`) and the model's-eye view (`_vlm_view.mp4` plus one image per
turn).
