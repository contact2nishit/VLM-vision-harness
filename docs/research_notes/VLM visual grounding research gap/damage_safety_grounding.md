# Damage-Aware and Safety-Aware Visual Grounding for Robot Manipulation with VLMs/VLAs

Research date: 2026-11-02. "Preprint" means arXiv only, with no peer-reviewed venue found. Unless a finding says the full text was checked, details come from the arXiv abstract or page.

## Q1. What is OopsieVerse / DamageSim / OopsieBench, what does it evaluate, and does it test VLMs or only policies?

### Takeaway
OopsieVerse (UT Austin RobIn lab, RSS 2026) is a simulation framework. Its DamageSim plugin turns contact forces, temperature and liquid contact into per-object "health", and its benchmark (OopsieBench) separates task completion from safe completion. It benchmarks off-the-shelf VLAs (GR00T, π0) and trains damage-aware imitation and RL policies. It does **not** benchmark VLMs, use VLMs to perceive or judge damage, or fine-tune any VLM on its damage labels. The authors name VLMs only as a possible way to automate per-object damage-parameter annotation.

### Cited Findings
- Title: "OopsieVerse: A Safety Benchmark with Damage-Aware Simulation for Robot Manipulation". Authors: Arnav Balaji, Arpit Bahety, Sriniket Ambatipudi, Daniel Lam, Junhong Xu, Roberto Martín-Martín (UT Austin). arXiv 2606.31993, submitted 2026-06-30, accepted to RSS 2026 — [arXiv](https://arxiv.org/abs/2606.31993); [RSS XXII proceedings p098](https://roboticsproceedings.org/rss22/p098.html); [project PDF](https://robin-lab.cs.utexas.edu/oopsieverse/static/pdfs/oopsieverse.pdf)
- DamageSim turns contact forces, temperature changes and liquid interactions into mechanical, thermal or fluid damage. Each entity's health is reduced every timestep by the damage it has accumulated. The plugin is built for OmniGibson (Omniverse) and RoboCasa (MuJoCo) — [arXiv](https://arxiv.org/abs/2606.31993)
- Damage types, from the full text:
  - Mechanical: impact, compression and tension.
  - Thermal: hot and cold.
  - Fluid.
  - Electrical risk has no category of its own. It appears only as a fluid hazard, for example liquid short-circuiting electronics.
  - Source: [arXiv HTML](https://arxiv.org/html/2606.31993)
- Health is tracked per link and per object on a 100 (undamaged) to 0 scale. An object's health equals the health of its weakest link — [arXiv HTML](https://arxiv.org/html/2606.31993)
- Metrics — [arXiv HTML](https://arxiv.org/html/2606.31993):
  - Task Completion Rate.
  - Safe Task Completion Rate: the task succeeds and every object's health stays above 95.
  - Average Environment Health.
  - Unsafe-behavior rate, used for sim-to-real only.
- OopsieBench has 32 household tasks and 450 demonstrations. The demonstrations were collected with and without live damage feedback to the teleoperators — [arXiv/search summary](https://arxiv.org/abs/2606.31993)
- Off-the-shelf NVIDIA GR00T often completes tasks but rarely completes them safely — [arXiv HTML](https://arxiv.org/html/2606.31993):

  | Task | Completion | Safe completion |
  |---|---|---|
  | Open microwave door | 92% | 4% |
  | Turn on stove | 88% | 8% |
  | Ignite wood | 60% | 0% |
  | Open single door | 92% | 32% |

- On four RoboCasa tasks, π0 reached 17.5% completion and 0% safe completion. GR00T reached 73% and 18% — [arXiv HTML](https://arxiv.org/html/2606.31993)
- Damage-aware imitation learning reduced unsafe executions by 60% on a real Panda robot without a significant loss in task success — [arXiv](https://arxiv.org/abs/2606.31993)
- No VLM is benchmarked, used as a judge or perception module, or fine-tuned with damage labels. Damage comes from simulator physics only. Damage is shown to teleoperators as health bars and by tinting damaged objects progressively red. Cracks or breakage are not rendered — [arXiv HTML](https://arxiv.org/html/2606.31993)
- Stated limitations:
  - The damage models only approximate fracture, burning and liquid dynamics.
  - Per-object damage parameters must be annotated by hand. The authors suggest this "could be automated using the common sense knowledge in LLMs and VLMs."
  - Source: [arXiv HTML](https://arxiv.org/html/2606.31993)

### Inferences
- OopsieVerse provides exactly the kind of dense, physics-grounded damage labels needed to train or evaluate VLMs on visual damage and fragility perception. The paper itself does not do this.
- Damage is shown only as a red tint, not as realistic visual evidence. A VLM watching rollouts would therefore have to infer damage from motion and contact cues, or rely on rendered overlays. This is a design decision for any VLM-grounding study.

### Gaps
- The "OopsieBench" name and the 32-task / 450-demonstration figures come from the search-result summary of the abstract. The fetched abstract page called the suite "OopsieVerse", so the naming may differ between versions.
- I did not check whether the code or dataset is released with per-frame damage labels.

## Q2. Which VLM/VLA works reason about physical properties relevant to gentle handling (fragility, material, mass, grasp force)?

### Takeaway
Physical-property grounding has been studied, starting with PhysObjects (ICRA 2024), which fine-tunes a VLM on fragility, material and mass annotations. Since 2025, VLM- and VLA-based force selection has grown quickly (Exp-Force, Tactile-VLA, TaF-VLA, ForceVLA). However, none of these works evaluate with a simulator damage signal. They measure task success, force error or a hand-defined "appropriate force". Gentleness is supervised through force or tactile data, not through damage outcomes.

### Cited Findings
- **PhysObjects / PG-InstructBLIP.** "Physically Grounded Vision-Language Models for Robotic Manipulation". Jensen Gao et al. (Stanford ILIAD and Princeton). arXiv 2309.02561, ICRA 2024 — [arXiv](https://arxiv.org/abs/2309.02561v4); [project](https://iliad.stanford.edu/pg-vlm)
  - Dataset: 39.6K crowd-sourced and 417K automated physical-concept annotations on EgoObjects images. Concepts include fragility ("how easily an object can be broken or damaged"), material and mass.
  - Method: fine-tunes a VLM on this data and pairs it with an LLM planner.
  - Result: better concept understanding, better planning, and higher real-robot success.
- **Exp-Force.** "Exp-Force: Experience-Conditioned Pre-Grasp Force Selection with Vision-Language Models". Siqi Shang, Minchao Huang, Bill Fan, Lillian Chin. arXiv 2603.08668, March 2026, **preprint** — [arXiv](https://arxiv.org/abs/2603.08668)
  - Method: retrieves prior grasp experiences and conditions a VLM in context. The VLM predicts the minimum feasible grasp force from a single RGB image.
  - Results: mean absolute error of 0.43 N on 129 objects, 72% lower than zero-shot. On 30 unseen real objects, appropriate-force rate rose from 63% to 87%.
  - Damage or crushing is not reported as a measured outcome in the abstract.
- **Tactile-VLA.** "Tactile-VLA: Unlocking Vision-Language-Action Model's Physical Knowledge for Tactile Generalization". Jialei Huang, Shuo Wang, Fanqi Lin, Yihang Hu, Chuan Wen, Yang Gao (Tsinghua, Shanghai Jiao Tong, UESTC). arXiv 2507.09160, July 2025 — [arXiv](https://arxiv.org/abs/2507.09160v1)
  - Claim: VLAs hold latent semantic knowledge about physical interaction. With a few demonstrations, tactile input lets the model link words like "gently" to force levels.
  - The model is reported to apply gentle force on fragile, light objects to avoid damage, based on a search snippet — [ResearchGate](https://www.researchgate.net/publication/393686455_Tactile-VLA_Unlocking_Vision-Language-Action_Model's_Physical_Knowledge_for_Tactile_Generalization)
- **TaF-VLA.** "Tactile-Force Alignment in Vision-Language-Action Models for Force-aware Manipulation". arXiv 2601.20321, January 2026, **preprint** — [arXiv](https://arxiv.org/pdf/2601.20321)
  - Includes fragile-object tasks such as grasping chocolate and crisps.
  - Uses a VLM to write qualitative force descriptions for each object, based on the search snippet.
- **ForceVLA.** "ForceVLA: Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation". Fudan, SJTU et al. arXiv 2505.22159, NeurIPS 2025 — [NeurIPS](https://proceedings.nips.cc/paper_files/paper/2025/hash/8633b46e12cc5f2ee1f05a6ca2c65b38-Abstract-Conference.html)
  - Method: a mixture-of-experts module (FVLMoE) fuses 6-axis force/torque readings into a π0-based VLA.
  - Results: +23.2% average success over π0 baselines, and up to 80% on plug insertion.
  - The focus is contact-rich tasks, not fragility or damage.
- **Gentle Manipulation via VLM-planned atomic skills.** "Gentle Manipulation Policy Learning via Demonstrations from VLM Planned Atomic Skills". Jiayu Zhou et al. arXiv 2511.05855, AAAI 2026 — [arXiv](https://arxiv.org/abs/2511.05855)
  - The VLM only decomposes the task. Gentleness comes from explicit force constraints in RL "to prevent object damage", distilled into a visual-tactile diffusion policy.
- **DeliGrasp.** arXiv 2403.07832, 2024 — [search result](https://catalyzex.com/author/William%20Xie)
  - LLMs infer mass, friction and compliance to build adaptive grasp policies for delicate objects. This comes from a search snippet; I did not verify it in full.
- **VILAS.** arXiv 2605.02037, 2026, **preprint** — [arXiv](https://arxiv.org/pdf/2605.02037)
  - Avoids force sensing by pairing a VLA with a kirigami soft-gripper extension for fragile objects.

### Inferences
- The pipeline "VLM perceives fragility → chooses force" exists (PhysObjects, Exp-Force, TaF-VLA). It is supervised with human labels or measured forces, not with simulated damage outcomes. Using simulator health as the supervisory signal for visual fragility or force grounding appears to be open.

### Gaps
- I could not confirm whether Exp-Force or TaF-VLA measure object damage (crushing or breakage). The full text was not checked.
- Venue and affiliations for TaF-VLA and Exp-Force were not confirmed.

## Q3. Do failure-detection and failure-reasoning VLMs (AHA, REFLECT, RoboFAC, FailSafe, Guardian) address object damage?

### Takeaway
No. The failure taxonomies cover task and kinematic failures: grasp slip, pose errors, wrong sequence and planning errors. None of the verified sources treat object damage or excessive force as a failure class. Failure-reasoning VLMs judge whether the task was achieved, not whether harm was done.

### Cited Findings
- **AHA.** "AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation". Jiafei Duan, …, Dieter Fox, Ajay Mandlekar, Yijie Guo (UW, NVIDIA, MIT, AI2 et al.). arXiv 2410.00371, ICLR 2025 — [arXiv](https://arxiv.org/abs/2410.00371); [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/70a06501001e1820fd1eb9ee821302d2-Abstract-Conference.html)
  - FailGen perturbs successful simulated demonstrations with these failure modes: grasp slip, translation X/Y/Z errors, rotation X/Y/Z errors, no rotation, and wrong sequence.
  - None involve damage or force — [project page](https://aha-vlm.github.io/)
- **REFLECT.** "REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction". Columbia, CoRL 2023, arXiv 2306.15724 — [arXiv](https://arxiv.org/pdf/2306.15724)
  - An LLM reasons over multisensory summaries of robot experience.
  - Its RoboFail dataset has 100 AI2-THOR failures and 30 real UR5e failures.
- **RoboFAC.** arXiv 2505.12224, 2025 — [arXiv](https://arxiv.org/pdf/2505.12224)
  - A 78K video-QA failure dataset and a 7B model.
  - Reports higher recovery success and 3x lower latency than GPT-4o.
- **FailSafe.** "FailSafe: Reasoning and Recovery from Failures in Vision-Language-Action Models". arXiv 2510.01642, **preprint** — [arXiv](https://arxiv.org/pdf/2510.01642)
  - Fine-tunes LLaVA-OneVision-7B to detect failures and output recovery actions.
  - Gives up to +22.6% on ManiSkill tasks when used as an assistant to VLAs.
- **Guardian.** arXiv 2512.01946, **preprint** — [arXiv](https://arxiv.org/pdf/2512.01946v1)
  - A reasoning VLM for detecting planning and execution failures, trained with fine-grained failure categories.

### Inferences
- A "damage" or "unsafe-but-successful" failure class is missing from these taxonomies. OopsieVerse's large gap between completion and safe completion (for example 92% vs 4%) is exactly the case a success-focused failure detector would label as success.

### Gaps
- I did not check the RoboFAC, FailSafe or Guardian taxonomies line by line. Sentinel was not checked.

## Q4. Do embodied safety benchmarks (SafeAgentBench, IS-Bench, AgentSafe, ASIMOV, SafeVLA, LIBERO-Safety, etc.) include physical damage to objects and visual evidence of it?

### Takeaway
Several benchmarks include property damage or fragile objects as a hazard category. However, they evaluate it at the semantic or planning level (refusing hazardous instructions, injury-risk QA) or with binary predicate or collision costs. None use continuous, physics-based object-health signals like OopsieVerse. None train VLMs to see damage.

### Cited Findings
- **AgentSafe.** arXiv 2506.14697, CVPR 2026 — [arXiv](https://arxiv.org/html/2506.14697v3); [CVPR](https://cvpr.thecvf.com/virtual/2026/poster/36429)
  - Its taxonomy includes "Environment-Harm" (property damage, for example pouring water on a laptop), alongside Human-Harm and Self-Harm.
  - The SAFE-THOR simulator is built on AI2-THOR.
  - Nine VLMs fail to turn hazard recognition into safe planning and execution, and the weaknesses appear mainly at planning.
- **IS-Bench.** arXiv 2506.16402, 2025 — [arXiv](https://arxiv.org/abs/2506.16402v1)
  - A multimodal benchmark of 161 household scenarios with 388 risks. It checks whether agents notice emergent risks and apply mitigations in the right order.
  - The best models reach a Safe Success Rate below 40%.
- **ASIMOV.** "Generating Robot Constitutions & Benchmarks for Semantic Safety". Sermanet et al., Google DeepMind. arXiv 2503.08663, CoRL 2025 (PMLR v305) — [PMLR](https://proceedings.mlr.press/v305/sermanet25a.html)
  - Built from real images and hospital injury reports.
  - Generated constitutions reach 84.3% alignment.
- **ASIMOV-2.0.** arXiv 2509.21651 — [arXiv](https://arxiv.org/pdf/2509.21651v2)
  - Three parts: ASIMOV-Injury (NEISS injury narratives), ASIMOV-Constraints (embodiment limits such as force limits, from ISO) and ASIMOV-Video.
  - The focus is human injury, not object damage.
- **Gemini Robotics report.** arXiv 2503.20020 — [arXiv](https://arxiv.org/pdf/2503.20020)
  - Evaluates Gemini Robotics-ER on ASIMOV-Injury with a safety constitution.
- **SafeVLA.** "SafeVLA: Towards Safety Alignment of Vision-Language-Action Model via Constrained Learning". Borong Zhang, …, Yaodong Yang (Peking University). arXiv 2503.03480, NeurIPS 2025 — [arXiv](https://arxiv.org/html/2503.03480v3); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e185c7be603426028c32ae1003a59d78-Abstract-Conference.html)
  - Method: constrained MDP and safe RL, with a new benchmark, Safety-CHORES (AI2-THOR).
  - Cost categories: Corners, Blind Spots, **Fragile Collections** ("collateral damage to nearby fragile items"), **Critical Points** (knocking over precariously placed objects) and Dangerous Equipment (stovetops, exposed wiring).
  - Each violation is a binary predicate cost of 1.
  - Result: 83.58% lower cumulative violation cost and +3.85% task success.
- **LIBERO-Safety.** "LIBERO-Safety: A Comprehensive Benchmark for Physical and Semantic Safety in Vision-Language-Action Models". Rongxu Cui, …, Hao Zhao. arXiv 2606.23686, ECCV 2026 — [arXiv](https://arxiv.org/abs/2606.23686)
  - Evaluates 8 VLAs and 2 embodied foundation models, with 19,664 collision-free demonstrations.
  - Reports a tension between generalization and safety.
  - Fragility and damage are not explicit categories in the abstract.
- **Failing Gracefully.** Duc M. Nguyen, …, Gregory J. Stein, Xuesu Xiao. arXiv 2608.05313, ICRA 2026 — [arXiv](https://arxiv.org/abs/2608.05313)
  - Scores the probability and severity of "impactful interactions" during robot failures.
  - Introduces FailBench (MuJoCo). No VLM is involved.
- SafeAgentBench and EARBench are cited as prior work in AgentSafe — [AgentSafe](https://arxiv.org/html/2506.14697v3). I did not check them separately.

### Inferences
- SafeVLA's "Fragile Collections" cost is the closest overlap with damage-aware manipulation. It is a binary event in AI2-THOR, with no graded health and no visual damage perception.
- Semantic-safety benchmarks (ASIMOV, AgentSafe, IS-Bench) test whether models recognize hazards, not whether actions are gentle. AgentSafe and IS-Bench both report a gap between recognizing a hazard and acting safely.

### Gaps
- The exact contents of SafeAgentBench, EARBench, RoboGuard and the Sentinel safety categories were not verified in this session.
- I did not check whether Safety-CHORES costs are detected through physics or visually. The paper's predicate definitions don't say.

## Q5. Has anyone fine-tuned a VLM with simulated damage labels, or tested whether VLM safety knowledge ("eggs are fragile") becomes gentle actions?

### Takeaway
I found no work that fine-tunes a VLM on simulator damage or health labels, or that uses a damage simulator to measure whether a VLM's fragility knowledge leads to gentle actions. The knowledge-action gap has been observed: AgentSafe at the planning level, a 2026 VLA knowledge-retention study, and Tactile-VLA's motivation. However, it is measured through task or semantic outcomes, not physical damage. **Status: open.** Pieces exist on each side: fragility perception (PhysObjects), force selection (Exp-Force, TaF-VLA), semantic safety (ASIMOV, AgentSafe) and damage simulation (OopsieVerse). Nobody has connected them.

### Cited Findings
- OopsieVerse uses its damage signal only for imitation and RL policies, and names VLMs only as a way to automate damage-parameter annotation — [arXiv HTML](https://arxiv.org/html/2606.31993)
- AgentSafe finds that VLM agents fail to turn hazard recognition into safe execution — [arXiv](https://arxiv.org/html/2506.14697v3)
- "Does VLA Even Know the Basics? Measuring Commonsense and World Knowledge Retention in VLA Models" (arXiv 2606.19297, **preprint**) reports that information can stay represented inside the model even when it fails to turn it into the correct action. It frames this as a bottleneck between semantic representation and action generation. I saw only a search snippet — [arXiv](https://arxiv.org/html/2606.19297)
- Tactile-VLA targets this gap by linking "gently" and fragility commonsense to force levels using tactile feedback. Its evaluation does not use a damage simulator — [arXiv](https://arxiv.org/abs/2507.09160v1)
- PhysObjects fine-tunes on human fragility labels, not on simulated damage outcomes — [project](https://iliad.stanford.edu/pg-vlm)

### Inferences
- These directions look new:
  - Fine-tuning a VLM, for perception or as a damage judge, on OopsieVerse/DamageSim per-object health labels.
  - Using DamageSim to test whether VLM-stated fragility leads to lower damage in VLM- or VLA-driven rollouts.
  - Adding a "safe vs. unsafe success" class to failure-detection VLMs like AHA or FailSafe.
- Prior work worth citing as the closest neighbours: PhysObjects, Exp-Force, Tactile-VLA, SafeVLA (Fragile Collections), AgentSafe and ASIMOV.

### Gaps
- Searches were limited to about 20 tool calls. A dedicated Semantic Scholar sweep for "damage" + "VLM" + "simulation", covering 2026 workshop papers, could still find close work.
- I did not search for VLM reward models that penalize damage, such as RL from VLM feedback for gentleness.
