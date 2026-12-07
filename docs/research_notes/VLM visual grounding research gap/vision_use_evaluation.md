# Evaluation protocols testing whether VLM/VLA robot policies actually use vision

Scope: is an image-ablation protocol for robot policies new, partly covered, or already done? The protocol has five conditions: blind (no images), black frames, images from a different scene, text–image conflict (reported object position shifted relative to the image), and pointing / vision-only. It also has perception probes: locate object, gripper state, damage. Notes compiled 2026-11-02. "Preprint" means arXiv only, with no peer-reviewed venue found.

Overall verdict: **partially addressed.** Each component has prior work:
- blind and black frames on VLAs (LIBERO-Plus, VLA-Trace, the causality-aware TTA paper)
- blind language-only MLLM agents (EmbodiedBench)
- text–image conflict in general VLMs (Words or Vision)
- language–vision conflict in VLAs (LIBERO-CF)

I found no work that combines these into one standardized battery for **VLM-as-policy agents given structured text state**. In particular, I found nothing that tests whether a shifted *textual object position* overrides the image, uses cross-scene image swaps, or pairs the ablations with perception probes (gripper state, damage).

## Q1. Which robotics papers ablate or perturb visual input to test reliance on vision, and what did they find?

### Takeaway
End-to-end VLAs (OpenVLA, OpenVLA-OFT, π0, π0.5) depend heavily on images. With black frames or no image, success falls to about 0. The usual problem is the opposite of ignoring vision: they ignore *language* and lean on memorized visual layouts. Robustness benchmarks perturb appearance (camera, lighting, layout) but rarely use cross-scene swaps or text–image conflicts.

### Cited Findings
- **LIBERO-Plus** (Senyu Fei, Siyin Wang, …, Xipeng Qiu; Fudan / Tongji / NUS / Shanghai Innovation Institute). arXiv 2510.13626 (Oct 2025), published at CVPR 2026 as "LIBERO-Plus: A Progressive Robustness Benchmark for Visual-Language-Action Models".
  - Perturbs 7 factors (objects layout, camera viewpoint, robot initial state, language, lighting, background, sensor noise) over 10,030 tasks.
  - Tests OpenVLA, OpenVLA-OFT, π0, π0-fast, NORA, WorldVLA, UniVLA and RIPT-VLA. — [arXiv](https://arxiv.org/html/2510.13626v1); [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/38735)
- LIBERO-Plus includes an **"All-black" condition** (every camera replaced with black frames). Performance "collapses to nearly zero across models".
  - Masking only the third-person view leaves 43.6 / 43.0 / 67.3 for three models. The authors credit the wrist camera with providing stable cues. — [arXiv](https://arxiv.org/html/2510.13626v1)
- LIBERO-Plus **blank-instruction ablation**: OpenVLA-OFT on LIBERO-Object is "largely unchanged" with an empty instruction. Goal-replacement instructions push success to near zero, and models often carry out the original task. The authors conclude that models tend to ignore language. — [arXiv](https://arxiv.org/html/2510.13626v1)
- LIBERO-Plus **camera-viewpoint sensitivity** (original → camera-shifted): OpenVLA-OFT 97.1→59.7; OpenVLA 76.5→1.1; π0 94.2→15.8; UniVLA 95.2→4.3; WorldVLA 79.1→0.3. **Swapped images (cross-scene) were not tested.** — [arXiv](https://arxiv.org/html/2510.13626v1)
- **LIBERO-PRO** (Xueyang Zhou et al.). arXiv 2510.03827 (Oct 2025), preprint. Perturbs object positions, instructions, environments and tasks.
  - Models scoring >90% on LIBERO collapse to ~0.0% under the generalized setting. The authors read this as "rote memorization of action sequences and environment layouts". — [arXiv](https://arxiv.org/html/2510.03827v1); [GitHub](https://github.com/Zxy-MLlab/LIBERO-PRO)
- **When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in VLAs** (Yu Fang, …, Daniel Szafir, Mingyu Ding; UNC Chapel Hill). arXiv 2602.17659 (v2 Jul 2026), preprint.
  - Introduces LIBERO-CF, with CF-Spatial / Object / Long / OOD suites, and measures grounding (contact with the instructed object) separately from success.
  - With **vision only** (language removed), OpenVLA-OFT averages 69.1% and π0.5 51.7%. With **language only**, they score 0.9% and 0.0%.
  - Counterfactual success: OpenVLA-OFT 0.4%, π0 9.6%, π0.5 13.2%.
  - Proposed fix: Counterfactual Action Guidance, which blends actions from a language-conditioned policy and a vision-only policy. — [arXiv](https://arxiv.org/html/2602.17659v2)
- **VLA-Trace: Diagnosing VLA Models Through Representation and Behavior Tracing** (Haoyuan Shi, …, Xiaozhu Ju; X-Humanoid, USTC, Beihang, Fudan, UNSW, et al.). arXiv 2605.30117 (v3 Oct 2026), preprint. Uses three tools:
  - cross-modal CKA
  - causal attention knockout (action→image / action→text, prefill vs. generation)
  - visual patch masking of target, gripper, robot or background, using black, mosaic or background-replacement masks
  
  Findings on LIBERO:
  - π0.5 with image access removed during generation drops to ~0–4%. Removing text costs only ~1.3 points on LIBERO-10.
  - Masking the background around the target object costs π0.5 76.45 points and OpenVLA-OFT 60.25.
  - The paper does not use image swaps. Its wider protocol (CALVIN, SimplerEnv, LIBERO-Plus/Pro, RoboTwin) is defined but not fully evaluated. — [arXiv](https://arxiv.org/html/2605.30117)
- **A Causality-aware Infer-diagnose-refine Framework for Test-time Modality Adaptation in VLA Models** (Haoyu Zhang, Yuwei Wu, …; Beijing Institute of Technology / AInnovation / Beijing Innovation Center of Humanoid Robotics). arXiv 2607.25516 (Jul 2026), preprint.
  - Zeroes the image (and, separately, proprioception) and measures how far the action moves (E_img). It defines a visual-importance ratio R_img = E_img/(E_img+E_prop).
  - X-VLA is proprioception-dominant on LIBERO (R_img ≈29.6%) but vision-dominant on SIMPLER-Google (≈93%). π0.5, VLA-Adapter and OpenVLA-OFT are vision-dominant.
  - R_img shifts around gripper open and close events.
  - Tested on LIBERO, SIMPLER and CALVIN, plus a real dual-arm ARX5. — [arXiv](https://arxiv.org/html/2607.25516)
- Reviewer caveat on that method (search snippet, not fully verified): for a frozen model, an all-zero image is an out-of-distribution input rather than a missing observation, so the reviewer suggests also masking visual tokens. — [search snippet / Pith](https://pith.science/paper/2607.25516)
- **VLATest** (arXiv 2409.12894; FSE 2025). A fuzzing framework on ManiSkill2 covering lighting, camera pose, obstacle count and unseen objects.
  - VLAs "lack robustness" to lighting and camera changes. Large-scale pretraining helps.
  - The arXiv version reports 8 models and 18,604 scenes. The FSE version says 7 models. — [FSE 2025](https://conf.researchr.org/details/fse-2025/fse-2025-research-papers/3/VLATest-Testing-and-Evaluating-Vision-Language-Action-Models-for-Robotic-Manipulatio); [arXiv](https://arxiv.org/html/2409.12894v2)
- **COLOSSEUM** (an RLBench extension) perturbs texture, color, size, background, lighting, distractors and camera pose, with 14 perturbation factors per BridgeVLA's reporting. TGM-VLA reports 68.8% average and 24.3% under "All Perturbations". — [BridgeVLA arXiv](https://arxiv.org/pdf/2506.07961); [TGM-VLA arXiv](https://arxiv.org/pdf/2603.00615)
- Related (search snippets only): **IMPACT-VLA** (arXiv 2609.15005), counterfactual-trajectory attribution of input contributions in closed loop. **ActGaze** (arXiv 2609.28955), counterfactual visual interventions to learn action-grounded gaze. **CAST**, which notes that VLAs can ignore the language command "reacting solely to visual context". — [IMPACT-VLA](https://arxiv.org/pdf/2609.15005); [ActGaze](https://arxiv.org/pdf/2609.28955); [CAST summary](https://lacuna.tiptreesystems.com/work/cast-counterfactual-labels-improve-instruction-following-in-vision-language/wrk_f51c48c746c5e2e20de39686b94326f8)

### Inferences
- The protocol's **blind** and **black-frame** conditions are already established for end-to-end VLAs (LIBERO-Plus All-black, VLA-Trace image knockout, the R_img diagnostic). On their own they would not be novel for VLAs.
- **Cross-scene image swaps** do not appear in any VLA paper I found. Swaps keep the input in-distribution, which addresses the OOD objection raised against zero or black images. This is a real methodological gap.
- Published VLA conflict tests are **language-vs-vision** (an instruction asks for an unusual task in a familiar scene). None I found tests **textual state vs. image**, e.g. "the object is at (x,y)" while the image shows it elsewhere. That conflict only exists for agents that receive structured state as text: VLM planners and VLMs with privileged object poses, like the RoboCasa VLM-rollout setup this repo seems to use.
- In VLAs the failure is usually language neglect. In VLM agents given text state, the risk runs the other way: vision neglect, where the text does all the work (see Q2). Both directions are worth stating.

### Gaps
- I did not check RoboArena, GemBench, VLABench or ManiSkill robustness suites for blind or swap conditions (tool-call budget). Their perturbations look appearance- and generalization-focused, but this is unverified.
- I could not verify per-corruption numbers for LIBERO-Plus sensor noise, or the exact figures in IMPACT-VLA and ActGaze.

## Q2. Do benchmarks of MLLMs as embodied agents include blind / no-image baselines or conflict tests?

### Takeaway
EmbodiedBench is the one clear case. It runs language-only GPT-4o and GPT-4o-mini and finds vision barely matters, or even hurts, on high-level tasks but matters a lot on navigation and manipulation. Other embodied-reasoning benchmarks (ERQA, ERQA-Plus) rely on design-time shortcut avoidance rather than measured blind baselines. None I found run text–image conflict tests.

### Cited Findings
- **EmbodiedBench** (Rui Yang, Hanyang Chen, Junyu Zhang, …, Manling Li, Heng Ji, Huan Zhang, Tong Zhang; UIUC, Northwestern, U Toronto, TTIC). ICML 2025 (PMLR v267), arXiv 2502.09560. 1,128 tasks in 4 environments, 24 MLLMs. — [arXiv](https://arxiv.org/html/2502.09560v3); [PMLR](https://proceedings.mlr.press/v267/yang25f.html)
- EmbodiedBench "(Lang)" blind baseline, success with vision vs. without:

  | Environment | GPT-4o | GPT-4o-mini |
  |---|---|---|
  | EB-ALFRED | 56.3 vs 58.0 | 24.0 vs 31.3 |
  | EB-Habitat | 59.0 vs 56.0 | 32.7 vs 36.7 |
  | EB-Navigation | 57.7 vs 17.4 | 32.8 vs 8.3 |
  | EB-Manipulation | 28.9 vs 16.2 | 4.8 vs 6.6 |

  - "Low-level tasks show a much stronger reliance on vision". Removing vision costs 40–70% on low-level tasks and has minimal impact on high-level ones. — [arXiv](https://arxiv.org/html/2502.09560v3)
- EmbodiedBench's other vision ablations:
  - Adding images from the past two steps did not help; MLLMs "struggle to effectively utilize multiple image inputs".
  - Visual in-context examples beat language-only ones (+16.7% for Claude-3.5-Sonnet).
  - Removing detection boxes dropped GPT-4o from 39.6% to 27.1% on EB-Manipulation. — [arXiv](https://arxiv.org/html/2502.09560v3)
- **ERQA** (Gemini Robotics team, Google DeepMind; arXiv 2503.20020, 2025): 400 multiple-choice VQA questions covering spatial, trajectory, action and multi-view reasoning. The search did not surface a blind baseline. — [arXiv](https://arxiv.org/html/2503.20020v1)
- **ERQA-Plus** (Hong Yang, Basura Fernando; A*STAR CFAR / NTU). arXiv 2606.17639 (Jun 2026), preprint. 1,766 QA items over 711 robot-centric images; the best model, Qwen3-VL-32B, scores 83.4%.
  - It aims to separate grounded reasoning from shortcuts, but only through design choices: cues withheld from question text, balanced distractors, an LLM judge.
  - **It reports no text-only baseline and no conflict tests.** — [arXiv](https://arxiv.org/html/2606.17639v2)
- **KeyMPs** (arXiv 2504.10011): a robotics VLM ablation without images. The text-only variant reached 34% vs. 78% with images, even when given explicit shape descriptions. — [arXiv](https://arxiv.org/pdf/2504.10011)
- A study of VLM spatial reasoning over robot motion (arXiv 2603.13100) found that an added visual-context step did not raise accuracy on navigation tasks. — [arXiv](https://arxiv.org/html/2603.13100v1)

### Inferences
- The EmbodiedBench result is the strongest evidence for the premise of this research gap: when state is described in text, MLLM agents can match or beat their own vision-enabled scores. Reporting success alone hides whether vision was used.
- EmbodiedBench has only one blind condition and two models. It has no black frames (which separate "image present but uninformative" from "no image token"), no swaps, no conflicts and no perception probes. A fuller battery would extend it directly.

### Gaps
- I did not verify whether VisualAgentBench, EmbodiedEval, ManipBench, PhysBench, RoboSpatial or Where2Place report blind baselines (budget). The report should say "not verified" rather than "absent".
- I found no embodied benchmark with **perception probes on the agent's own rollout frames** (gripper open or closed, object location, damage). VLA-Trace's gripper-region masking is the nearest analogue, and it is an ablation, not a probe.

## Q3. Blind baselines in general VLM evaluation: which practices transfer to robotics?

### Takeaway
General VLM evaluation already uses blind baselines (MMStar's multimodal-leakage metric), vision-indispensable filtering, and text–image conflict tests (Words or Vision). These carry over directly to robot-agent evaluation, which has not yet adopted them in a standard way.

### Cited Findings
- **Are We on the Right Way for Evaluating Large Vision-Language Models? (MMStar)** (Lin Chen et al.; USTC, CUHK, Shanghai AI Lab). NeurIPS 2024, arXiv 2403.20330.
  - Many benchmark samples can be answered without the image: GeminiPro scores 42.9% on MMMU without images. Sphinx-X-MoE reaches 43.6% without images, 17.9 points above its own LLM backbone, which points to data leakage.
  - Proposes the **multimodal-leakage (ML)** metric and builds MMStar (1,500 vision-indispensable samples, filtered with 8 LLMs plus human review). — [arXiv](https://arxiv.org/pdf/2403.20330); [NeurIPS](https://neurips.cc/virtual/2024/poster/94237)
- **Words or Vision: Do Vision-Language Models Have Blind Faith in Text?** (Ailin Deng, Tri Cao, Zhirui Chen, Bryan Hooi; NUS). CVPR 2025, arXiv 2503.02199.
  - Across 10 VLMs and 4 vision-centric tasks, models over-trust text that contradicts the image ("blind faith in text"). Open models are more text-biased than proprietary ones, and Claude Sonnet was the most robust.
  - Text bias depends on instruction prompt, LLM size, text relevance and token order. Fine-tuning with text augmentation reduces it. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Words_or_Vision_Do_Vision-Language_Models_Have_Blind_Faith_in_CVPR_2025_paper.html); [arXiv](https://arxiv.org/pdf/2503.02199)
- Also relevant, cited from background knowledge and **not fetched in this session** (citations should be checked before use):
  - "Vision Language Models Are Blind" (Rahmanzadehgervi, Bolton, Taesiri, Nguyen; ACCV 2024, arXiv 2407.06581): VLMs fail on simple low-level geometric perception.
  - "Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs" (Tong et al.; CVPR 2024, arXiv 2401.06209): MMVP benchmark built from CLIP-blind pairs.
  - Cambrian-1 (Tong et al.; NeurIPS 2024, arXiv 2406.16860): compares benchmark scores with vision enabled and disabled to label benchmarks as vision-centric or not.

### Inferences
Practices that transfer to robotics:
1. Report **blind minus base-LLM** (ML-style) as the vision gain, not raw success.
2. **Vision-indispensability filtering**: keep only robot tasks or episodes where a blind agent fails.
3. Use the **Words-or-Vision conflict paradigm**, e.g. a corrupted text object position vs. the image, and report text-preference rate and accuracy under conflict. Its finding that open models are more text-biased predicts the same for open VLM robot agents.
4. Prompt and token-order controls matter, so conflict tests should vary them.

### Gaps
- I found no robotics paper that explicitly adopts the ML metric or the Words-or-Vision conflict protocol.

## Q4. Are there 2025–2026 papers proposing standardized "does the policy use vision?" diagnostics for VLAs?

### Takeaway
Several 2026 preprints have moved toward standard diagnostics:
- VLA-Trace: attention knockout, patch masking and CKA
- the causality-aware TTA paper: counterfactual no-image deviation (R_img)
- LIBERO-CF: language–vision counterfactual tasks
- IMPACT-VLA: closed-loop attribution

None is yet an accepted standard, and none covers cross-scene swaps, textual-state conflicts, pointing / vision-only output conditions or perception probes. All four target end-to-end VLAs, not VLM agents with text state.

### Cited Findings
- VLA-Trace describes itself as a reusable diagnostic framework, but its full evidence chain covers only π0.5 and OpenVLA on LIBERO. — [arXiv](https://arxiv.org/html/2605.30117)
- The causality-aware framework uses no-image counterfactual deviation as an *online diagnostic* during test-time adaptation. Its finding: vision reliance is not fixed but varies by environment, architecture and task phase. — [arXiv](https://arxiv.org/html/2607.25516)
- LIBERO-CF splits the grounding metric from the success metric and adds vision-only and language-only ablations. — [arXiv](https://arxiv.org/html/2602.17659v2)
- IMPACT-VLA (arXiv 2609.15005, search snippet only) evaluates input contributions in closed loop against final task success. — [arXiv](https://arxiv.org/pdf/2609.15005)

### Inferences
- **Novelty assessment for the proposed protocol:**
  - *Already done (for VLAs):* blind / black frames, patch masking, attention knockout, language-vs-vision counterfactuals.
  - *Done in general VLMs, not robotics:* text–image conflict (Words or Vision), blind-leakage metrics (MMStar).
  - *Partly done for MLLM agents:* blind baseline (EmbodiedBench, 2 models, 1 condition).
  - *Open:*
    1. cross-scene image swaps as an in-distribution control
    2. shifted textual object positions vs. the image for VLM agents with structured state
    3. pointing / vision-only output conditions as a positive control
    4. perception probes (locate object, gripper state, damage) on the agent's own rollout frames, tied to the ablation results so a failure can be traced to perception or to non-use
    5. a single combined battery
- Frame the contribution as "a unified vision-use diagnostic battery for VLM-based manipulation agents". Cite LIBERO-Plus, VLA-Trace, R_img, LIBERO-CF and EmbodiedBench as covering individual pieces.

### Gaps
- Coverage of very recent work (Sep–Nov 2026) is likely incomplete; search snippets suggested more papers (IMPACT-VLA, ActGaze) that I did not read in full.
- I could not confirm whether any benchmark uses "damage" probes. I found no source.
