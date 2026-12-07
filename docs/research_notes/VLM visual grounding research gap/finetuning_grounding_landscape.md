# Fine-tuning VLMs/VLAs to Ground Robot Actions in Explicit Visual Evidence: Landscape (2023 to Nov 2026)

Status legend: [PR] = peer-reviewed venue confirmed; [Preprint] = arXiv only as far as found; [Unverified-session] = details recalled from prior knowledge, not re-fetched during this research session (arXiv IDs believed correct but worth a click-check before final citation).

## Q1. What do the canonical works do, and what did they find?

### Takeaway
The field has split into (a) end-to-end VLAs that co-train a VLM on robot actions (RT-2, OpenVLA, pi0/pi0.5) and mostly do *not* emit explicit visual evidence; (b) "grounded reasoning" VLAs that emit boxes / gripper pixels / traces / depth before actions (ECoT, MolmoAct, Emma-X, LLARVA, CoT-VLA); (c) embodied-reasoning VLMs fine-tuned for pointing / spatial QA / affordances that feed a downstream planner or policy (RoboPoint, SpatialVLM, SpatialRGPT, RoboRefer, RoboBrain, Cosmos-Reason, Gemini Robotics-ER); and (d) zero-shot prompting systems that use off-the-shelf VLMs to output points/keypoints/value maps with no fine-tuning (PIVOT, MOKA, VoxPoser, ReKep). Almost none of these test, with explicit image ablations, whether the actions actually depend on the image or on the stated visual evidence.

### Cited Findings

**Comparison table** (base model / data source / visual-evidence output / image-reliance test)

| Work | Org, year, venue | Trained (base) | Data source | Visual evidence emitted | Tests image reliance? |
|---|---|---|---|---|---|
| RT-2 | Google DeepMind, 2023, CoRL 2023 [PR] | PaLI-X 55B / PaLM-E 12B co-fine-tuned | Real robot (RT-1 data) + web VQA | None explicit (actions as text tokens); a "chain-of-thought" variant writes a short language plan | No image ablation; evaluates generalization to unseen objects/backgrounds |
| OpenVLA | Stanford/Berkeley/TRI et al., 2024, CoRL 2024 [PR] | Prismatic-7B (Llama 2 + DINOv2 + SigLIP) | Real: ~970k Open X-Embodiment episodes | None | No |
| pi0 | Physical Intelligence, 2024 [Preprint; later RSS 2025, Unverified-session] | PaliGemma-3B + flow-matching action expert | Real cross-embodiment + OXE | None (optional high-level language subtask from separate VLM) | No |
| pi0.5 | Physical Intelligence, 2025 [Preprint; CoRL 2025 Unverified-session] | PaliGemma-based, co-trained | Real multi-robot + web data (captioning, VQA, object detection) + verbal instructions | Predicts high-level semantic subtask text before actions; co-trains on detection data | Ablates removing web data / cross-embodiment data, not image ablations |
| Knowledge Insulation (pi0.5+KI) | Physical Intelligence, 2025, NeurIPS 2025 [PR] | PaliGemma-based VLM + action expert | Real robot + web co-training | Discrete FAST action tokens + subtask text | No image ablation; studies gradient interference |
| LLaRA | Stony Brook, 2024, ICLR 2025 [PR, Unverified-session] | LLaVA-1.5-7B | Simulator (VIMA-Bench) trajectories converted to instruction data + auxiliary self-supervised tasks (localization, detection, future prediction) auto-generated from the same trajectories; also real | Actions expressed as 2D image coordinates in text; auxiliary box/location answers | Not that I could confirm |
| ECoT | Berkeley/Stanford/Warsaw, 2024, CoRL 2024 [PR] | OpenVLA-7B | Real (BridgeData V2) auto-labeled with Prismatic VLM captions + Grounding DINO boxes + gripper pixel tracking + Gemini for plan/subtask | Task, plan, subtask, move primitive, gripper pixel position, object bounding boxes, then action | Human intervention on reasoning text changes behavior (shows reasoning is used); no blank/shuffled-image ablation found |
| MolmoAct | AI2, 2025 [Preprint] | Molmo VLM | Real robot data + curated MolmoAct dataset | Depth perception tokens, then 2D visual reasoning trace (end-effector path), then actions; trace is user-editable | Trace-steering experiments (editing trace changes behavior); no image ablation found |
| MolmoAct 2 | AI2, 2026 [Preprint] | Molmo 2-ER backbone | Real multi-embodiment | Optional adaptive depth reasoning (MolmoAct2-Think) | Not found |
| RoboPoint | UW/NVIDIA, 2024, CoRL 2024 [PR, Unverified-session] | Vicuna/LLaVA-style VLM | Procedurally generated **simulator** scenes giving ground-truth free-space and object-relation points + VQA | 2D points (affordance / placement) | Not image ablation; real-world placement eval |
| SpatialVLM | Google DeepMind, 2024, CVPR 2024 [PR] | PaLM-E-style VLM | Web images auto-labeled with metric 3D (depth + detection + segmentation) into ~2B spatial VQA | Quantitative spatial answers (distances, sizes) used as reward/annotation | No |
| SpatialRGPT | UCSD/NVIDIA, 2024, NeurIPS 2024 [PR] | LLaVA-style VLM + depth plugin | Auto-labeled 3D scene graphs from images (Open Spatial Dataset) | Region-level spatial answers using region masks + depth | No |
| RoboRefer | Beihang/BAAI et al., 2025 [Preprint; venue Unverified] | VLM with depth encoder, SFT then RFT (GRPO-style) | RefSpatial dataset (web, 3D embodied, and simulated sources, Unverified-session) | Points for spatial referring, multi-step reasoning | Not found |
| RoboBrain / 2.0 / 2.5 | BAAI, 2025 (RoboBrain CVPR 2025 [PR]); 2.0 tech report arXiv 2507.02029; 2.5 arXiv 2601.14352 [Preprint] | Qwen-VL family | Multi-source embodied data (planning, affordance, trajectory) | Affordance boxes, 2D trajectories, pointing; 2.5 adds depth/time | Not found |
| Cosmos-Reason1 | NVIDIA, 2025 [Preprint] | 8B / 56B (paper); 7B released | Physical-AI SFT + RL on curated video QA | Long chain-of-thought in text (physical common sense, next-action reasoning) | Not found |
| Gemini Robotics / -ER | Google DeepMind, 2025 tech report [Preprint] | Gemini 2.0 | Proprietary real + web | ER: 2D points, boxes, trajectories, 3D boxes, grasp poses | Not found |
| Gemini Robotics 1.5 / ER 1.5 | Google DeepMind, Sep 2025 [Preprint] | Gemini | Proprietary multi-embodiment | Interleaved natural-language "thinking" before actions; ER gives step instructions + spatial outputs | Not found |
| PIVOT | Google DeepMind, 2024, ICML 2024 [PR] | None (zero-shot prompting) | n/a | Iterative visual question answering over candidate arrows/points drawn on image | n/a |
| MOKA | Berkeley, 2024, RSS 2024 [PR] | None (GPT-4V prompting); also distills into policy | n/a | Keypoints + waypoints via mark-based visual prompting | n/a |
| VoxPoser | Stanford, 2023, CoRL 2023 [PR] | None (LLM writes code calling VLM perception) | n/a | 3D affordance/avoidance value maps | n/a |
| ReKep | Stanford, 2024, CoRL 2024 [PR] | None (VLM prompting) | n/a | Relational keypoint constraints (Python cost functions over keypoints) | n/a |

Sources per row:
- RT-2 — [arXiv 2307.15818](https://arxiv.org/abs/2307.15818) (Unverified-session details)
- OpenVLA — [arXiv 2406.09246](https://arxiv.org/abs/2406.09246) (Unverified-session details)
- pi0 — [arXiv 2410.24164](https://arxiv.org/abs/2410.24164); pi0.5 — [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) (Unverified-session details)
- Knowledge Insulation: fine-tunes the VLM backbone with discretized (FAST) actions while training the continuous action expert with gradients stopped into the backbone; the authors report naively adding an action expert "significantly harms both training speed and knowledge transfer" — [arXiv 2505.23705](https://arxiv.org/abs/2505.23705); NeurIPS 2025 poster — [NeurIPS](https://neurips.cc/virtual/2025/poster/117079); PI PDF — [pi.website](https://www.pi.website/download/pi05_KI.pdf)
- LLaRA — [arXiv 2406.20095](https://arxiv.org/abs/2406.20095) (Unverified-session)
- ECoT: reasoning steps include object bounding boxes and gripper pixel position before the action; labels produced by a Prismatic VLM scene description and Grounding DINO boxes (i.e., model-generated, not simulator) — [arXiv 2407.08693](https://arxiv.org/html/2407.08693v3)
- MolmoAct: combines depth perception tokens, visual reasoning traces, and action prediction; 86.6% avg on LIBERO with parameter-efficient fine-tuning — [AI2 blog](https://allenai.org/blog/molmoact); [arXiv 2508.07917](https://arxiv.org/pdf/2508.07917)
- MolmoAct 2: ~180 ms per action call vs 6,700 ms for MolmoAct; MolmoAct2-Think (adaptive depth) 98.1% vs 97.2% on LIBERO; Molmo 2-ER scores 63.8 avg across 13 embodied-reasoning benchmarks (AI2's own claim, ahead of GPT-5, Gemini 2.5 Pro, GR-ER 1.5) — [AI2 blog](https://allenai.org/blog/molmoact2); [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1)
- RoboPoint — [arXiv 2406.10721](https://arxiv.org/abs/2406.10721) (Unverified-session)
- SpatialVLM — [arXiv 2401.12168](https://arxiv.org/abs/2401.12168) (Unverified-session)
- SpatialRGPT — [arXiv 2406.01584](https://arxiv.org/abs/2406.01584) (Unverified-session)
- RoboRefer — cited as "Roborefer: Towards spatial referring with reasoning in vision-language models for robotics" in RoboBrain 2.5 bibliography — [arXiv 2601.14352](https://arxiv.org/pdf/2601.14352); RoboRefer arXiv [2506.04308](https://arxiv.org/abs/2506.04308) (Unverified-session)
- RoboBrain 2.0 tech report arXiv 2507.02029, RoboBrain 2.5 — [arXiv 2601.14352](https://arxiv.org/pdf/2601.14352); RoboBrain 1.0 — [arXiv 2502.21257](https://arxiv.org/abs/2502.21257) (Unverified-session)
- Cosmos-Reason1: four training stages (vision pre-training, general SFT, Physical-AI SFT, Physical-AI RL); embodied-reasoning SFT gives >10% over backbone; RL raises 7B combined avg 60.7 → 65.7; 56B slightly beats o1 on physical common sense (60.2 vs 59.9). Model-size discrepancy: abstract says 8B/56B, project page describes 7B release — [arXiv 2503.15558](https://arxiv.org/pdf/2503.15558); [NVIDIA project page](https://research.nvidia.com/labs/cosmos-lab/cosmos-reason1)
- Gemini Robotics — [arXiv 2503.20020](https://arxiv.org/abs/2503.20020) (Unverified-session)
- Gemini Robotics 1.5: VLA "interleaves actions with multi-level internal reasoning in natural language" to "think before acting"; enables cross-robot zero-shot skill transfer (Motion Transfer); ER 1.5 acts as orchestrator giving step-wise language instructions; ER 1.5 available via Gemini API, GR 1.5 to select partners; ER performance scales with thinking tokens — [arXiv 2510.03342](https://arxiv.org/pdf/2510.03342v3); [DeepMind blog](https://deepmind.google/discover/blog/gemini-robotics-15-brings-ai-agents-into-the-physical-world/)
- PIVOT — [arXiv 2402.07872](https://arxiv.org/abs/2402.07872); MOKA — [arXiv 2403.03174](https://arxiv.org/abs/2403.03174); VoxPoser — [arXiv 2307.05973](https://arxiv.org/abs/2307.05973); ReKep — [arXiv 2409.01652](https://arxiv.org/abs/2409.01652) (all Unverified-session)

**Additional grounded-intermediate VLAs (2024–2025)** (all Unverified-session unless noted)
- LLARVA (Berkeley, CoRL 2024): instruction-tunes a VLM to predict 2D "visual traces" of the end effector alongside actions, from OXE — [arXiv 2406.11815](https://arxiv.org/abs/2406.11815)
- TraceVLA (ICLR 2025): overlays visual traces as visual prompts for OpenVLA — [arXiv 2412.10345](https://arxiv.org/abs/2412.10345)
- Emma-X (2024): grounded CoT with gripper position and look-ahead spatial reasoning built on OpenVLA — [arXiv 2412.11974](https://arxiv.org/abs/2412.11974)
- HAMSTER (ICLR 2025): high-level VLM fine-tuned to draw 2D end-effector paths, trained partly on off-domain data including simulation (RLBench), path fed to low-level 3D policy — [arXiv 2502.05485](https://arxiv.org/abs/2502.05485)
- CoT-VLA (CVPR 2025): generates a future subgoal image as "visual chain-of-thought" before actions — [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper.pdf) [PR, confirmed via search]
- GraspVLA (2025): pre-trained on SynGrasp-1B, a billion-frame **synthetic** dataset with ground-truth camera calibration, bounding boxes, and 3D object/gripper poses; predicts 2D boxes as an intermediate step before actions — [arXiv 2505.03233](https://arxiv.org/html/2505.03233)

### Inferences
- The "perceive → reason → act" design is mainstream; what varies is the *form* of evidence (text CoT vs boxes vs points vs traces vs depth) and *label source* (detectors/VLM auto-label on real data dominates; simulator ground truth is used mainly for spatial pointing (RoboPoint), path drawing (HAMSTER, LLaRA), grasping (GraspVLA), and failure reasoning (AHA)).
- Behavior-steering via edited reasoning (ECoT human corrections, MolmoAct trace editing) is the de facto evidence that the action uses the reasoning, but that does not show the reasoning uses the *image*.

### Gaps
- I did not re-fetch the papers marked Unverified-session; exact venue for pi0 (RSS 2025) and pi0.5 (CoRL 2025), and RoboRefer's venue (possibly NeurIPS 2025) should be confirmed.
- Could not confirm from primary text whether ECoT/MolmoAct include any blank-image or shuffled-image control.

## Q2. 2025–2026 follow-ups (ECoT successors, RL/GRPO reasoning VLAs, think-before-acting, embodied reasoning, trace/affordance prediction), especially with simulator labels

### Takeaway
2025–2026 produced many ECoT successors (ECoT-Lite, Fast ECoT, dense ECoT, "Revisiting ECoT"/ERVLA) and a wave of GRPO/RFT reasoning models (ThinkAct, Embodied-R1, Robot-R1, VLA-R1, DeepThinkVLA, VLA-Thinker). The most relevant 2026 finding: detector-generated box/gripper labels are lossy and can *hurt* under pre-training, while simulator-replay labels are closer to ground truth.

### Cited Findings
- **ECoT-Lite** ("Training Strategies for Efficient Embodied Reasoning", Chen et al., CoRL 2025 [PR]): tests three hypotheses for why reasoning helps (representation learning, curriculum, expressivity); proposes reasoning dropout and reasoning pre-training; ~90% on LIBERO-90, +10–19% over standard VLAs on BridgeData V2, inference 3.5+ Hz vs 1–1.2 Hz for full ECoT — [arXiv 2505.08243](https://arxiv.org/html/2505.08243v2); [CoRL 2025 listing](https://mlanthology.org/corl/2025/chen2025corl-training)
- **Fast ECoT** (2025 [Preprint]): caches/reuses high-level reasoning across timesteps, no retraining; up to 7.5% latency reduction with comparable success — [arXiv 2506.07639](https://arxiv.org/html/2506.07639v2)
- **Revisiting Embodied Chain-of-Thought (ERVLA)** (Sun et al., Tsinghua/Xiaomi/PKU/CASIA et al., arXiv 2606.03784, June 2026 [Preprint]): Qwen3-VL-4B + DiT flow-matching action head; ~979k trajectories from Bridge, Fractal, DROID, MolmoAct, AgiBot; for VLABench and LIBERO labels obtained by **replaying simulator trajectories** to get object and gripper positions; argues detector coordinate labels are lossy. Field ablations: Movement (+4.1) and Point trajectory (+4.8) help; Bounding box alone insufficient; with noisy Bridge pretraining, Gripper (−5.6) and BBox (−6.1) *hurt*, mitigated by reasoning dropout (~−0.8/−1.0). Autoregressive CoT+FAST degrades as data scales (up to −3.6). LIBERO-Plus 86.9 vs pi0.5 85.5; VLABench SR 53.2 vs pi0.5 48.1. No image-reliance ablation found in the portion read — [arXiv 2606.03784](https://arxiv.org/html/2606.03784v1)
- **Dense ECoT / ZR-0** (Li et al., arXiv 2606.30552, June 2026 [Preprint]): 2.6B VLA (VLM "System 2" + DiT action expert); dense ECoT annotations on 96.8% of ~60M frames of ProcCorpus-60M; evaluated on LIBERO, RoboTwin 2.0, RoboCasa GR-1 Tabletop, real xArm; claims ECoT generation can be skipped at inference without loss. Labeling method not visible on abstract page — [arXiv 2606.30552](https://arxiv.org/abs/2606.30552)
- **ACoT-VLA** (Action Chain-of-Thought, 2026 [Preprint]) — [arXiv 2601.11404](https://arxiv.org/pdf/2601.11404) (details not read)
- **ThinkAct** (NeurIPS 2025 [PR]): reasoning MLLM trained with SFT then GRPO using action-aligned visual rewards; produces visual plan latent conditioning a low-level action model — [arXiv 2507.16815](https://arxiv.org/pdf/2507.16815)
- **Embodied-R1** (ICLR 2026 [PR]): 3B VLM using "pointing" as embodiment-agnostic intermediate; two-stage RFT curriculum with multi-task verifiable rewards on Embodied-Points-200K; SOTA on 11 embodied spatial/pointing benchmarks; RFT significantly beats SFT-only — [arXiv 2508.13998](https://arxiv.org/abs/2508.13998); [GitHub](https://github.com/pickxiguapi/Embodied-R1)
- **Robot-R1** (2025 [Preprint]): RL for embodied reasoning in robotics — [arXiv 2506.00070](https://arxiv.org/pdf/2506.00070)
- **VLA-R1** (ECCV 2026 [PR per hosting page]): SFT on VLA-CoT-13K (grounded CoT annotations) then RL from verifiable rewards via GRPO to improve reasoning and grounding — [ECCV 2026 PDF](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/7763.pdf)
- **DeepThinkVLA** (2025 [Preprint]): decouples reasoning from action generation; SFT then outcome-reward GRPO to align CoT with execution — [arXiv 2511.15669](https://arxiv.org/html/2511.15669v3)
- **VLA-Thinker** (2026 [Preprint]): "thinking with images" — perception as an invocable reasoning step; GRPO with outcome rewards — [arXiv 2603.14523](https://arxiv.org/html/2603.14523v1)
- **Latent Reasoning VLA** (2026 [Preprint]) — [arXiv 2602.01166](https://arxiv.org/pdf/2602.01166) (not read)
- **ProGAL-VLA** (2026 [Preprint]): grounded alignment via prospective reasoning, evaluated on LIBERO-Plus — [arXiv 2604.09824](https://arxiv.org/pdf/2604.09824) (not read in detail)
- **Grounded Action Model: 3D Grounding as a Foundation for Robotics** (2026 [Preprint]) — [arXiv 2609.23863](https://arxiv.org/pdf/2609.23863) (surfaced in search; not read)
- **InstructVLA** (2025): VLA instruction tuning that preserves multimodal reasoning — [arXiv 2507.17520](https://arxiv.org/pdf/2507.17520)
- **Gemini Robotics 1.5** (Sep 2025) is the industrial "think before acting" VLA — see Q1 — [arXiv 2510.03342](https://arxiv.org/pdf/2510.03342v3)

### Inferences
- Trend: (1) make reasoning cheap at test time (dropout, caching, skip-at-inference), (2) replace SFT on auto-labels with RL on verifiable spatial rewards (point-in-mask, IoU, trace distance), (3) move from text CoT to geometric intermediates (points, traces, depth).
- ERVLA's result that noisy box/gripper labels hurt while simulator-replay labels are cleaner is the strongest published support for the hypothesis that *simulator ground truth* is a better grounding signal — but they used simulator labels only on benchmark data, not as the core contribution, and did not run image ablations.

### Gaps
- No public detail found on how ZR-0's dense ECoT labels are produced (simulator vs detector).
- Did not verify benchmark numbers for ThinkAct, VLA-R1, DeepThinkVLA, VLA-Thinker.

## Q3. Has anyone fine-tuned a VLM with simulator ground truth (object pixel, gripper state, contact/damage) to improve grounding for action, and evaluated with image ablations?

### Takeaway
Pieces exist but not the full combination. Simulator-labeled VLM fine-tuning exists for pointing (RoboPoint), paths (HAMSTER, LLaRA), grasp boxes (GraspVLA), failure explanations (AHA), and ECoT fields on sim benchmarks (ERVLA). I found **no** work that fine-tunes on simulator ground truth for object pixel + gripper state + contact/damage *and* reports image ablations (blank / shuffled / counterfactual images) showing the action relies on the image. This looks like a genuine gap.

### Cited Findings
- **AHA** (Duan et al., NVIDIA/UW/MIT, ICLR 2025 [PR]): VLM fine-tuned on FailGen, a pipeline that procedurally perturbs simulator demos to create 49K+ failure image-query pairs across 79 simulated tasks; outputs failure detection + free-form explanation; generalizes to real failure datasets and other robots; improves error recovery when plugged into manipulation frameworks vs GPT-4. Limitation: reasoning closely aligned to training failure modes. Closest prior work to "contact/damage" sim labels — [arXiv 2410.00371](https://arxiv.org/pdf/2410.00371); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/70a06501001e1820fd1eb9ee821302d2-Abstract-Conference.html)
- **GraspVLA**: SynGrasp-1B synthetic data with ground-truth boxes and 3D object/gripper poses; bbox as intermediate before action — [arXiv 2505.03233](https://arxiv.org/html/2505.03233)
- **ERVLA**: simulator replay for object/gripper positions on VLABench/LIBERO; argues these are closer to ground truth than detector labels — [arXiv 2606.03784](https://arxiv.org/html/2606.03784v1)
- **EvoVLA** explicitly uses simulator annotations only to validate stage discovery, not training — [arXiv 2511.16166](https://arxiv.org/html/2511.16166)
- Search for "VLM fine-tuned on simulator ground truth + image ablation / blind baseline" returned no matching paper — [search notes; FaultVLA repo showing sim positions as offline labels only](https://github.com/dla921/FaultVLA-Finetuning_learning)
- **Image-reliance evaluation methods that exist** (not tied to sim-labeled training):
  - ICML 2026 "Embodied Interpretability": masks visual regions to estimate causal contribution to actions; a score for attribution on task-irrelevant features predicts generalization — [ICML 2026 poster](https://icml.cc/virtual/2026/poster/63997)
  - Counterfactual faithfulness tests for VLM CoT using object-removal image edits; warns diffusion edits can introduce artifacts — [arXiv 2609.06704](https://arxiv.org/pdf/2609.06704)
  - "Do VLA Models Mean What They Say?" (Foutter et al., July 2026 [Preprint]): distinguishes reasoning that helps performance from reasoning reflecting the decision process; trains critic "Pinocchio" scoring observation grounding, used as RL reward; +4% faithfulness on held-out driving benchmarks (driving, not manipulation) — [arXiv 2607.04681](https://arxiv.org/pdf/2607.04681)
  - LIBERO-Plus / LIBERO-PRO perturbation suites (see Q4) — [arXiv 2510.13626](https://arxiv.org/pdf/2510.13626); [arXiv 2510.03827](https://arxiv.org/pdf/2510.03827)

### Inferences
- A project combining (i) simulator-exact labels for object pixel, gripper state, and contact/damage events, (ii) evidence-first output format, and (iii) systematic image ablations (blank, shuffled-episode, counterfactual object move) plus a text-only/"blind" baseline appears unclaimed as of Nov 2026, based on these searches. AHA is the nearest neighbor for contact/failure labels but is a monitor, not an action policy, and does not report image ablations.
- RoboCasa is already used as a VLA benchmark (ZR-0 evaluates on RoboCasa GR-1 Tabletop), so a RoboCasa-based sim-label study would be comparable to existing numbers.

### Gaps
- Search coverage is not exhaustive; a paper could exist under different terminology (e.g., "privileged information distillation into VLM", "sim-to-real grounding supervision"). Recommend one more targeted pass on "privileged state supervision VLA" and "contact-aware VLA".
- Could not confirm whether AHA/RoboPoint report any image-ablation control.

## Q4. Known failure modes (catastrophic forgetting, shortcut learning)

### Takeaway
Two well-documented failure modes: (1) robot fine-tuning erodes the VLM's general/visual-language abilities (addressed by knowledge insulation, co-training, MoE, actions-as-language/LoRA); (2) VLAs exploit shortcuts — some ignore language entirely, rely on memorized visual context or wrist-camera views, and collapse under camera/initial-state shifts. Noisy grounding labels can also actively hurt.

### Cited Findings
- **Forgetting**: fine-tuning generalist VLMs on narrow robot data causes catastrophic forgetting; survey describes "spurious forgetting" (robot training overwrites visual-text alignments) and "task interference" — [survey arXiv 2312.10807](https://arxiv.org/pdf/2312.10807)
- Knowledge Insulation: naive action expert harms training speed and knowledge transfer; stop-gradient from action expert into VLM mitigates — [arXiv 2505.23705](https://arxiv.org/abs/2505.23705)
- **VLM2VLA / "Actions as Language"** (Princeton, ICLR 2026 [PR]): forgetting attributed to distribution mismatch between pretraining text and robot data; represent actions as natural language, train with LoRA only; retains >85% of base VLM performance across 12 multimodal benchmarks (per summary) while conventional VLAs drop substantially — [arXiv 2509.22195](https://arxiv.org/pdf/2509.22195); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10007076); [Princeton blog](https://blog.ai.princeton.edu/?p=604)
- ChatVLA uses MoE to isolate task-specific parameters; ChatVLA-2 insulates VLM knowledge from disruptive gradients (per survey, primary not fetched) — [survey arXiv 2312.10807](https://arxiv.org/pdf/2312.10807)
- CLAP (2026 [Preprint]) frames forgetting as output-distribution mismatch; reports 90.8% LIBERO with one epoch (unverified) — [HF paper page](https://huggingface.co/papers/2607.08974.md)
- **Shortcut learning**:
  - LIBERO-Plus (CVPR 2026 [PR]): 7 perturbation dimensions; some models' performance "remained largely unchanged" with no valid language input; success drops from ~95% to <30% under modest camera-viewpoint and initial-state perturbations; apparent robustness to lighting/background is largely due to the wrist camera, not genuine visual understanding — [arXiv 2510.13626](https://arxiv.org/pdf/2510.13626); [project page](https://sylvestf.github.io/LIBERO-plus/); [GitHub](https://github.com/sylvestf/LIBERO-plus)
  - LIBERO-PRO (2025 [Preprint]): models follow shortcut feature-action correlations, are largely insensitive to language semantics, and rely on visual context to retrieve memorized behaviors; pi0.5 gets 0.38 on libero-goal under perturbations — [arXiv 2510.03827](https://arxiv.org/pdf/2510.03827)
  - Noisy grounding labels hurt: ERVLA finds detector-derived gripper/bbox CoT fields degrade performance (−5.6 / −6.1) under pretraining; autoregressive CoT degrades as data scales — [arXiv 2606.03784](https://arxiv.org/html/2606.03784v1)
  - AHA's explanations stay closely aligned to training failure modes (limited diversity) — [arXiv 2410.00371](https://arxiv.org/pdf/2410.00371)
  - Interventional attribution shows attention to task-irrelevant features predicts poor generalization — [ICML 2026](https://icml.cc/virtual/2026/poster/63997)

### Inferences
- LIBERO-PRO's "relies on visual context to retrieve memorized behavior" is a different shortcut from "ignores the image": the image is used, but as a scene-ID cue rather than for object-level grounding. Image ablations should therefore include *counterfactual* edits (move target, swap object) not just blank images, which a memorizing policy would also fail.
- Reported numbers on LIBERO-Plus differ slightly across sources (e.g., RIPT-VLA 69.3 in ProGAL-VLA vs 68.4 in LIBERO-Plus README) — [ProGAL-VLA](https://arxiv.org/pdf/2604.09824); [LIBERO-Plus GitHub](https://github.com/sylvestf/LIBERO-plus).

### Gaps
- Did not find a quantitative study measuring forgetting specifically of *grounding* ability (pointing/box accuracy) after action fine-tuning, separate from general VQA benchmarks.
- Primary ChatVLA / ChatVLA-2 papers not fetched.
