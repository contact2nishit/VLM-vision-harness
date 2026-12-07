# Text dominance, modality shortcuts, and conflict training for VLMs and robot policies

Date of research: 2026-11-02. "Preprint" = arXiv only, no peer-reviewed venue found. Arbitrary 2026 arXiv IDs (26xx.xxxxx) were checked on their abstract pages where noted ("verified abstract"). Items marked "search snippet only" were not opened and need checking before citation.

Idea under test: fine-tune a VLM/VLA robot policy with deliberately perturbed text state (object coordinates in the prompt that disagree with the image, noisy or missing proprioception/state) so its actions rest on what it sees rather than on the text.

Bottom line: **partly addressed, but the specific idea looks open.** Each piece exists on its own:
- (a) General VLMs: training with conflicting or corrupted text to reduce text bias (Deng et al., CVPR 2025).
- (b) Robotics: noise or dropout on proprioceptive state, or removing state entirely (State-free Policy 2025, Adapt Your Body 2025).
- (c) VLAs: counterfactual *instruction* relabeling (CAST 2025, CounterAlign 2026, CofactVLA 2026, LIBERO-CF/CAG 2026).

I found no work that injects *numeric object coordinates or state into the text prompt that contradict the image* during VLA/VLM-policy fine-tuning, with the aim of making the policy trust vision. One caution: in the VLA literature the dominant shortcut usually runs the other way, with **vision and state overriding language**. A text-overrides-vision effect for numeric state in prompts is plausible (from the general-VLM evidence) but has not been shown in robotics.

## Q1. General VLM literature: text dominance, modality bias, conflict benchmarks, training fixes

### Takeaway
Older and mainstream VLMs show "blind faith in text": when image and text conflict, they follow the text. Language-prior and "blind VLM" effects are well documented. The direction is not universal, though: some 2026 omni-modal models prefer vision, and preference depends on model, token order and task. Fixes include SFT with text augmentation, counterfactual-visual preference optimization, contrastive decoding, and layer-wise decoding.

### Cited Findings
- **Words or Vision: Do Vision-Language Models Have Blind Faith in Text?** Ailin Deng, Tri Cao, Zhirui Chen, Bryan Hooi (NUS). CVPR 2025, arXiv 2503.02199.
  - Method: added inconsistent textual variations to 4 vision-centric tasks and evaluated 10 VLMs.
  - Findings: VLMs favor text when it conflicts with the image, with large drops under corrupted text. Scaling the LM reduces the bias only slightly. Token order can worsen it (LM positional bias). Theory attributes it to an imbalance between text-only and multimodal training data.
  - Fix: **supervised fine-tuning with text augmentation (corrupted/inconsistent text) reduced text bias**. This is the closest general-VLM precedent to the proposed idea. — [arXiv abs](https://arxiv.org/abs/2503.02199)
- **Evaluating and Steering Modality Preferences in Multi-modal LLMs** (MC² benchmark). arXiv 2505.20977, 2025.
  - Builds controlled evidence-conflict scenarios to measure text-vs-vision preference, and steers that preference via representation steering. Search snippet only. — [arXiv html](https://arxiv.org/html/2505.20977)
- **Beyond Text-Dominance: Understanding Modality Preference of Omni-modal LLMs.** arXiv 2604.16902, Apr 2026, preprint.
  - Reports that, unlike the text dominance of traditional VLMs, most omni-modal LLMs show a pronounced *visual* preference (e.g., Gemini 3 Flash 82% visual vs 8% text). Search snippet only. — [arXiv abs](https://arxiv.org/abs/2604.16902)
- **SIGNPOST-Bench: Benchmarking text–vision conflict resolution in MLLMs.** arXiv 2608.04244, 2026, preprint.
  - Counterfactual geolocation conflicts. GPT-4o-mini flags only 13.9% of adversarial samples as conflicts and has a 56.8% text-dominance rate. Search snippet only. — [arXiv html](https://arxiv.org/html/2608.04244v1)
- **Same Semantics, Different Outcome: modality robustness of MLLMs under knowledge conflict.** arXiv 2609.00550, 2026, preprint.
  - Preference optimization reduces image dominance in one presentation order but strengthens text dominance in the other. So DPO-style fixes can just move the bias around. Search snippet only. — [arXiv html](https://arxiv.org/html/2609.00550v1)
- **V-FAT: Benchmarking Visual Fidelity Against Text-bias.** arXiv 2601.04897, 2026, preprint.
  - Counterfactual-image benchmark with graded levels of textual interference. Search snippet only. — [arXiv pdf](https://arxiv.org/pdf/2601.04897)
- **Staying VIGILant: Mitigating Visual Laziness via Counterfactual Visual Alignment in MLLMs.** arXiv 2606.26387, 2026, preprint.
  - Adds counterfactual visual decoupling (zero-masking visual attention) to preference optimization, penalizing confidence the model keeps without vision.
  - Matches full-data DPO with 25% of the preference data. The authors admit zero-masking may not capture nuanced cross-modal conflicts. Search snippet only. — [arXiv abs](https://arxiv.org/abs/2606.26387)
- **MLLMs Get It Right, Then Get It Wrong: Tracing and Correcting Late-Layer Textual Bias (CALRD).** arXiv 2606.17953, 2026, preprint.
  - In conflict cases the correct visual answer appears in middle layers and is overridden by text in late layers. Proposes a training-free, conflict-aware layer-reference decoding. Search snippet only. — [arXiv abs](https://arxiv.org/abs/2606.17953)
- Classic language-prior and visual-neglect works (well known, not re-fetched this session):
  - VQA v2: Goyal et al., CVPR 2017, balanced pairs to counter language priors. — [arXiv 1612.00837](https://arxiv.org/abs/1612.00837)
  - VQA-CP: Agrawal et al., CVPR 2018, changing priors. — [arXiv 1712.00377](https://arxiv.org/abs/1712.00377)
  - "Eyes Wide Shut?": Tong et al., CVPR 2024, CLIP-blind pairs. — [arXiv 2401.06209](https://arxiv.org/abs/2401.06209)
  - "Vision language models are blind": Rahmanzadehgervi et al., ACCV 2024. — [arXiv 2407.06581](https://arxiv.org/abs/2407.06581)
  - Visual Contrastive Decoding (VCD): Leng et al., CVPR 2024, contrasts outputs on original vs distorted images to cut language-prior hallucination. — [arXiv 2311.16922](https://arxiv.org/abs/2311.16922)
- Megagon Labs blog on VLMs given conflicting image-text information: preference varies by task and model. This is a secondary source. — [Medium](https://megagonlabs.medium.com/when-vision-language-models-get-conflicting-information-which-signal-does-it-trust-ad04e1e62558)

### Inferences
- Training-time fixes for text bias have been shown in general VQA-style VLMs: text-augmentation SFT (Deng et al.) and counterfactual preference optimization (VIGIL). The proposed robotics idea is the embodied, numeric-state version of Deng et al.'s text-augmentation fix.
- "Same Semantics" suggests a risk for the proposed method: naive conflict training could overshoot into image dominance or become order-dependent. Evaluation should include both directions (correct text + misleading image, and the reverse) and ideally a calibrated "trust the more reliable cue" objective.

### Gaps
- I did not open the full texts of MC², SIGNPOST, V-FAT, VIGIL or CALRD; the numbers come from search snippets. Authors and orgs are unverified for these.
- No systematic survey found that compares SFT-with-conflict vs DPO vs modality dropout head-to-head.

## Q2. Robotics: policies ignoring language or vision, or over-relying on state

### Takeaway
There is strong evidence that VLAs ignore *language*: performance holds with blank or corrupted instructions, and policies act on visual and layout memorization. There is also evidence that behavior-cloned policies over-rely on *proprioceptive state* (copycat/causal confusion; state-free policies generalize better). The shortcut in VLAs is mostly "vision/state over language", not "text over vision".

### Cited Findings
- **LIBERO-Plus: In-depth Robustness Analysis of VLA Models.** Fei et al. (OpenMOSS / Fudan-affiliated per repo), arXiv 2510.13626. Published as "LIBERO-Plus: A Progressive Robustness Benchmark for Visual-Language-Action Models", CVPR 2026.
  - Perturbs camera, robot initial state, language, lighting, background, noise and layout.
  - VLAs are most vulnerable to camera and robot-state changes. Almost all models largely ignore language: blank-instruction and goal-replacement tests show that apparent language robustness reflects weak language use. — [arXiv html](https://arxiv.org/html/2510.13626v1); [CVPR 2026 pdf](https://openaccess.thecvf.com/content/CVPR2026/papers/Fei_LIBERO-Plus_A_Progressive_Robustness_Benchmark_for_Visual-Language-Action_Models_CVPR_2026_paper.pdf); [GitHub](https://github.com/sylvestf/LIBERO-plus)
- **LIBERO-PRO: Towards Robust and Fair Evaluation of VLA Models Beyond Memorization.** Xueyang Zhou, Yangming Xu, Guiyao Tie, Yongchao Chen, Guowen Zhang, Duanfeng Chu, Pan Zhou, Lichao Sun. arXiv 2510.03827, Oct 2025 (v2 May 2026), preprint (verified abstract).
  - Models scoring above 90% on standard LIBERO drop to 0.0% under generalized perturbations. The authors attribute this to rote memorization of action sequences and layouts.
  - Models keep grasping when the target is swapped for an irrelevant item. Outputs stay unchanged under corrupted instructions or "messy tokens".
  - Blank or corrupted *images* are not reported on the abstract page. — [arXiv abs](https://arxiv.org/abs/2510.03827)
- **When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in VLAs.** Yu Fang, Yuchun Feng, Dong Jing, Jiaqi Liu, Yue Yang, Zhenyu Wei, Daniel Szafir, Mingyu Ding. arXiv 2602.17659, Feb 2026 (v2 Jul 2026), preprint (verified abstract).
  - LIBERO-CF benchmark: alternative instructions on visually plausible layouts. VLAs use vision shortcuts from dataset bias.
  - Fix: training-free Counterfactual Action Guidance (CAG), which contrasts the VLA with a language-unconditioned vision-action branch. Gains on π0.5: +9.7% language-following accuracy and +3.6% success (+15.5% / +8.5% with a VA model). Real robot: −9.4% counterfactual failures, +17.2% success. — [arXiv abs](https://arxiv.org/abs/2602.17659)
- **Do You Need Proprioceptive States in Visuomotor Policies? (State-free Policy).** Juntu Zhao, Wenbo Lu, Di Zhang, …, Dequan Wang, Yang Gao (Yang Gao is at Tsinghua IIIS; other affiliations not shown). arXiv 2509.18644, Sep 2025, preprint (verified abstract).
  - State input makes policies over-reliant on state, overfitting training trajectories. Removing state (vision only, relative EE actions, dual wide-angle wrist cams) raises height generalization from 0% to 85% and horizontal from 6% to 64% on real robots. — [arXiv abs](https://arxiv.org/abs/2509.18644); [project](https://statefreepolicy.github.io/)
- **Adapt Your Body: Mitigating Proprioception Shifts in Imitation Learning.** Fuhang Kuang, Jiacheng You, Yingdong Hu, Tong Zhang, Chuan Wen, Yang Gao. arXiv 2506.23944, Jun 2025, **withdrawn on arXiv (v2)**.
  - Including all proprioceptive states degrades IL. Injects noise into proprioceptive states, scaled by the Wasserstein distance between expert and rollout states.
  - Beats discarding state. Baseline: proprio dropout (mask to zero with p=0.8) lands between BC-Full and BC-RGB. — [arXiv abs](https://arxiv.org/abs/2506.23944); [html v1](https://arxiv.org/html/2506.23944v1)
- **Think Proprioceptively: State-Grounded Visual Token Selection for VLA Policies (ThinkProprio).** arXiv 2602.06575, 2026, preprint.
  - Passive late state conditioning barely changes performance. State helps when used to select visual tokens. Search snippet only. — [arXiv abs](https://arxiv.org/abs/2602.06575)
- **Re-ViP** (cited in arXiv 2608.11769, a humanoid initial-pose dependence paper).
  - Describes "state-dominant fusion": the policy follows its internal state progression while underusing visual evidence. Search snippet only; the original Re-ViP paper was not located. — [arXiv 2608.11769](https://arxiv.org/pdf/2608.11769)
- Classic causal confusion and copycat work in BC (well known, not re-fetched):
  - de Haan, Jayaraman, Levine, "Causal Confusion in Imitation Learning", NeurIPS 2019. — [arXiv 1905.11979](https://arxiv.org/abs/1905.11979)
  - Wen, Lin, Darrell, Jayaraman, Gao, "Fighting Copycat Agents in Behavioral Cloning from Observation Histories", NeurIPS 2020. Agents copy the previous action from history instead of using observations. — [arXiv 2010.14876](https://arxiv.org/abs/2010.14876)
- **ProGAL-VLA** (arXiv 2604.09824, preprint): reports a "language ignorance" metric on LIBERO-Plus and lowers it via a verified grounding embedding. Search snippet only. — [arXiv pdf](https://arxiv.org/pdf/2604.09824)

### Inferences
- In robotics the documented shortcuts are (i) state/history over vision (copycat, state-free findings) and (ii) vision/layout memorization over language. The user's "text state over vision" case is a hybrid: numeric state *serialized as text* is likely to behave like proprioception (a low-dimensional, highly predictive cue that is easy to copy). So the copycat/state-shortcut literature is the most relevant robotics precedent, and the general-VLM blind-faith-in-text literature adds the "it's in text, so the LM trusts it" effect.

### Gaps
- I did not find a paper explicitly showing VLAs succeed with *blank or corrupted images*. LIBERO-PRO/Plus show the blank/corrupted *instruction* result. Who showed image-blind success remains unverified.

## Q3. Has anyone in robotics trained with counterfactual or conflicting state/text augmentation or state dropout to force visual grounding?

### Takeaway
Yes for *instructions*: counterfactual language relabeling (CAST, CounterAlign) and language-masked counterfactual branches (CofactVLA), all aimed at fixing language ignoring. Yes for *proprioception*: noise injection and dropout (Adapt Your Body), or removal (State-free). Observation-noise robustness training exists (RobustVLA). **No** work found that trains with text-serialized object coordinates or state that deliberately contradict the image so the policy learns to trust vision.

### Cited Findings
- **CAST: Counterfactual Labels Improve Instruction Following in Vision-Language-Action Models.** arXiv 2508.13446, Aug 2025 (name verified; authors from the Berkeley/Levine-group navigation line per search page, not confirmed).
  - A VLM generates counterfactual instructions plus atomic commands for existing trajectories, and an atomic policy produces matching counterfactual actions. No new data collection.
  - +27% success on navigation instruction following. Target: language grounding, not visual grounding. — [alphaXiv](https://www.alphaxiv.org/abs/2508.13446v1)
- **CounterAlign: Counterfactual Supervision for VLA Models.** Haru Kondoh, Kei Ota, Asako Kanezaki, Yueh-Hua Wu. arXiv 2608.21740, Aug 2026, preprint (verified abstract).
  - Offline RL from successful demos only. Pairs expert actions with *mismatched instructions* to make counterfactual tuples, then trains an adversarial discriminator to get an instruction-grounded reward.
  - Improves robustness to object-position and task perturbations on LIBERO-PRO, and beats baselines on a real TX-G2 robot. Perturbs instructions only, not images or state. — [arXiv abs](https://arxiv.org/abs/2608.21740)
- **CofactVLA: Deconfounding VLA Models via Counterfactual Intervention.** Yan Zhang, Yinan Wu, Haoran Duan, Jungong Han. arXiv 2608.04396, Aug 2026, preprint (verified abstract).
  - Language-masked counterfactual branch. Orthogonal projection guidance removes the visual-bias component of the flow-matching velocity; covariance reduction penalizes visual shortcuts in features.
  - Targets "vision-override" (ignoring language). Reports +52.3% absolute real-world OOD success. — [arXiv abs](https://arxiv.org/abs/2608.04396)
- **Counterfactual VLA: Self-Reflective VLA with Adaptive Reasoning.** arXiv 2512.24426, 2025. Seen only in a bibliography; content not verified. Note: the name "CounterfactualVLA" in the brief appears to correspond to this, and it is about self-reflective reasoning, not input conflict (unverified).
- **RobustVLA: Robustness-Aware Reinforcement Post-Training for VLAs.** arXiv 2511.01331, 2025, preprint.
  - RL post-training with Jacobian regularization against observation noise and smoothness regularization against action perturbations, with an adaptive noise schedule. Generic robustness, not conflict-based grounding. Search snippet only. — [arXiv html](https://arxiv.org/html/2511.01331)
- An ICLR 2026 paper on VLA robustness to input and output noise: simple Gaussian noise is easy to defend but confers little robustness to complex noise, and diverse input-noise training helps. Title and authors were not captured. — [ICLR 2026 pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/72802bef5cf1a3449e909b20c2ae18d5-Paper-Conference.pdf)
- Adapt Your Body (proprio noise injection, proprio dropout baseline) and State-free Policy (drop state). See Q2. — [2506.23944](https://arxiv.org/abs/2506.23944); [2509.18644](https://arxiv.org/abs/2509.18644)
- **LEAP: Making Privileged Geometry Supervision Effective for Visuomotor Learning.** arXiv 2610.07015, Oct 2026, preprint.
  - Discusses proprioceptive shortcuts undermining privileged point-cloud supervision. Uses wrist-view dropout. Search snippet only. — [arXiv html](https://arxiv.org/html/2610.07015v1)
- **ActGaze: Learning Action-Grounded Gaze through Counterfactual Visual Interventions for High-Precision Manipulation.** arXiv 2609.28955, 2026. Title only; it uses counterfactual *visual* interventions. Not opened. — [arXiv pdf](https://arxiv.org/pdf/2609.28955)
- **Embodied Interpretability: Linking Causal Understanding to Generalization in VLA Models.** arXiv 2605.00321, 2026. Title only; not opened. — [arXiv pdf](https://arxiv.org/pdf/2605.00321)

### Inferences
- The closest prior work by mechanism:
  - Deng et al. (CVPR 2025): text-augmentation SFT against text bias in VLMs.
  - Adapt Your Body (2025): state noise and dropout in BC.
  - CounterAlign / CAST (mismatched-instruction counterfactuals for VLAs).
- The novel combination is: conflicting numeric object/state values *in the text prompt* + a VLM-based policy + an explicit visual-grounding objective, evaluated by whether actions follow the image when text and image disagree. Novelty claims should be framed against these three lines, and the user should cite LIBERO-Plus's finding that VLAs are most fragile to robot-state perturbation.

### Gaps
- I could not rule out an obscure 2026 workshop paper doing exactly this. Searches for "noisy object pose in prompt" and "perturbed numerical state text" returned nothing relevant.
- CAST's author list was not verified from arXiv directly.

## Q4. LLM/VLM agents given numeric object positions in the prompt: tested for image use?

### Takeaway
I found no paper that systematically tests whether a VLM agent given (possibly wrong) numeric object coordinates in text still uses the image. Some planners include both, and one 2026 paper notes coordinate-based grounding pushes models to rely on numbers.

### Cited Findings
- **ProAct-VLM: Pre-Failure Vision-Language Task Replanning with Continuous Perception Feedback.** arXiv 2609.37681, 2026, preprint.
  - Compares a text-only baseline (object positions and basket bounding-box coordinates in the prompt) with image-plus-coordinates variants. Notes that coordinate-based grounding forces reliance on numbers to tell apart same-class objects.
  - No deliberate coordinate–image conflict test. Search snippet only. — [arXiv html](https://arxiv.org/html/2609.37681)
- **"Fix Image Inputs, Not Prompts, for VLM Spatial Reasoning"** (hyper.ai summary of a claimed EMNLP paper): image redrawing helps much more than prompt changes. This is a secondary source with a suspect date; do not cite without locating the original. — [hyper.ai](https://hyper.ai/en/stories/364a5c6b8245b912c44aff5c0732f12b)

### Inferences
- Many LLM/VLM robot planners (Code-as-Policies style, detector-to-text pipelines) serialize object poses into the prompt. A diagnostic that perturbs those coordinates and measures whether the VLM follows image or text appears to be missing, so it would be a useful evaluation contribution alongside the training method.

### Gaps
- No verified paper doing coordinate-vs-image conflict tests for embodied VLM agents. Absence is from about 4 targeted searches, so it is not conclusive.
