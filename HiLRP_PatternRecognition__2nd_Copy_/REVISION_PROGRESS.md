# HiLRP revision: findings and progress

Paper: PR-D-26-13952, *HiLRP: Conservation-Valid Attribution for Hierarchical Vision Transformers via Attention Primitives*, major revision.
Last updated: 2026-11-28. Order of work: **Reviewer 1 first**, then improving HiLRP (novelty and MobileViT), then Reviewers 2 and up.

This file is private: it sits in the paper folder, which is never committed.

---

## 0. Latest (2026-11-28, evening): read this first

**Night update (medical data replaced):**
- You said Kvasir isn't a good candidate, and I agree: one large polyp per image never tests small or multiple findings. **New medical sets (your choice: both):**
  - **ChestX-Det** (open): 3,578 NIH chest X-rays with radiologist masks for 13 findings. Median finding 1.8% of the image, 40% under 1%, median 3 findings per image, 66–76% of images with 2+ types.
  - **CheXlocalize** (needs your Stanford AIMI login): radiologist masks for 10 findings, the benchmark of the Nature Machine Intelligence 2022 saliency study. **Your action: download it from https://stanfordaimi.azurewebsites.net/datasets/23c56a0d-15de-405b-87c8-99c30138950c (free account plus research-use agreement) and tell me where it is.**
- **Models:** **CheXzero** (official, Nature BME 2022, MIT, CLIP ViT-B/32 trained on MIMIC-CXR) and **BiomedCLIP**. No fine-tuning.
- **Protocol:** every (image, finding) pair, other findings as distractors. HiLRP setting chosen on a dev split (every 9th train image), headline on the official 553-image test set. Code: `scripts/eval/cxr_eval.py`; queue: `cxr_pool.sh`.
- **Dev-split selection done (ChestX-Det, 276 images, 579 findings), fixed before any test number:**

  | Model | Candidate | SRG | Pointing | RMA − a | Cons. |
  |---|---|---|---|---|---|
  | CheXzero | CP, γ 0.25 | 0.127 | 0.223 | 0.050 | 0.69 |
  | CheXzero | **CP, γ 0.1 (chosen)** | **0.144** | 0.238 | 0.052 | 0.91 |
  | BiomedCLIP | CP, γ 0.25 | 0.183 | 0.143 | 0.051 | 0.20 |
  | BiomedCLIP | CP, γ 0.1 | 0.238 | 0.176 | 0.053 | 0.22 |
  | BiomedCLIP | AttnLRP, γ 0.25 | 0.191 | 0.218 | 0.062 | 0.09 |
  | BiomedCLIP | **AttnLRP, γ 0.1 (chosen)** | **0.265** | 0.233 | 0.065 | 0.12 |

  - BiomedCLIP, AttnLRP vs CP at γ 0.1, paired: SRG +0.027 [0.018, 0.036], pointing +0.057 [0.035, 0.080].
  - BiomedCLIP is weak on chest X-rays (zero-shot 35% vs CheXzero 74%), so **CheXzero is the main chest X-ray model**.
  - Findings under 1% of the image are hard (pointing about 0.03 for HiLRP). Whether they are hard for every method will be clear from Grad-CAM, which runs next on the same images.
- **Kvasir** finishes and gets one honest sentence (large single lesion: Grad-CAM wins). **ISIC was dropped.**
- **Bug found while wiring CheXzero:** the CLIP port applied no rules on the servers' open_clip. Fixed, with a new test; the paper's CLIP figures must be re-run (section 3).

**Late evening update:**
- **Decisions taken** on your instruction "use what you recommend": see section 7. Biggest changes: γ = 0.1 is the default, and the attention rule is now chosen per family on the dev split (CP-LRP for Swin/PVT/MaxViT/MobileViT-v2, AttnLRP attention for EfficientViT/MobileViT-v1/ViT).
- **Every XAI method on every dataset:** I checked coverage and found gaps (e.g. ViT and MaxViT on full ImageNet-S had almost no baselines, and VOC had no AttnLRP). I added the methods a reviewer may ask for: **Saliency, GradientSHAP, Grad-CAM++, LayerCAM (2021), HiResCAM (2020), XGrad-CAM (2020), Score-CAM (2020), RISE**, and for ViT **Attention Rollout and Chefer's GAE (2021)**. A shared work pool (`pool.sh`, `cells.txt`, 317 cells, priority-ordered) now runs on all three servers: 5 workers, each claiming cells through a lock so nothing runs twice. Order: core gaps → new methods on COCO/VOC → the same on ImageNet-S → Score-CAM/RISE → MobileViT on every set → ObjectNet.
- **Medical:** the Kvasir grid is in 6.5. HiLRP's setting is now being chosen on a medical dev split (not on test).
- **Website:** new section "Watch an explanation form" (`docs/index.html`): a slider and a play button that walk one real HiLRP backward pass from the class score through every Swin stage to the pixels, with the measured relevance sum at each step; three examples (brown bear, tabby cat, remote control in the same photo); plus a drag-to-compare wipe of Grad-CAM vs HiLRP. Assets come from `scripts/hilrp/web_flow_assets.py` (current code, γ = 0.1). **Not pushed.** Note: the website's Results table still shows the old pre-fix Pointing numbers (EfficientViT 0.936 etc.); it should be updated once the corrected tables are final.

**The paper now carries the Reviewer 1 changes in colour.**
- `main.tex` is edited in place: **blue = added or changed for Reviewer 1**, **red struck-through = text of the submitted version that is removed**, a small blue **[R1.x]** tag marks which comment each change answers, and **[TBD]** marks a value from a run still in progress.
- The untouched submission is kept as `main_submitted.tex` (and `references_submitted.bib`). The compiled revision is `build/main.pdf` (44 pages, builds with no errors or undefined references).
- What changed, by comment:

  | Comment | Where in the paper | What |
  |---|---|---|
  | R1.1 novelty | Abstract; contribution 1; Related work; Sec. 3.1 (+ new Table 2 "What HiLRP adopts and what it adds"); Sec. 3.4; Implementation | CP-LRP (Ali et al., ICML 2022) and AttnLRP are credited as the source of the attention/normalization rules. The old sentence that listed CP-LRP as one of *our* components is struck. The audit's new catches (MaxViT activation classes, in-place activations) are described. |
  | R1.2 scene diversity | Abstract; contribution 4; Sec. 4 "Evaluation sets" and metrics; Sec. 5 four new paragraphs; new Table "Full-set comparison"; new Fig. "Qualitative comparison, including failure cases"; Limitations; Conclusion | Full ImageNet-S, COCO, ADE20K, Cityscapes numbers; small-object strata; scale sweep; failure cases; where HiLRP is *not* ahead (COCO MaxViT, large objects, distractor peaks). |
  | R1.3 ablation | Sec. 5 "Component ablation" + Table "Component ablation" + Fig. "Layer-wise conservation"; Tables 5, 6, 7 (struck cells) | Ablation table structure with A4 filled; A0–A3 TBD (now running). Old EfficientViT/MaxViT/MobileViT HiLRP cells produced by the bugs are struck and marked TBD. |
  | R1.4 data | Sec. 4 "Evaluation sets" + new Table "Evaluation sets" (statistics) | No sampling, all images; correct vs misclassified reported separately; development split; dataset statistics. |

- **Not changed yet, waiting for your decisions** (section 7): γ = 0.1 as default; the conservation framing for EfficientViT/MobileViT (decision 5). Until you decide, the abstract and contribution 3 still claim "conservation-valid on all five", and a [TBD] note sits in Limitations.
- Fig. 1 (the koala/arch figure) was made with the buggy code for EfficientViT and needs regenerating; not marked in the paper yet.

**Full-set results (finished today, all images, paired bootstrap):**

| Set | Backbone | SRG HiLRP / Grad-CAM | RMA − area HiLRP / Grad-CAM | Pointing HiLRP / Grad-CAM |
|---|---|---|---|---|
| ImageNet-S (12,352) | Swin-B | **0.321** / 0.250 | **0.207** / 0.189 | 0.815 / 0.819 (tie) |
| | PVT-v2 | **0.293** / 0.202 | **0.269** / 0.114 | **0.851** / 0.553 |
| | EfficientViT-B2 | 0.531 / running | 0.320 / running | 0.835 / running |
| COCO val (3,679) | Swin-B | **0.185** / 0.167 | 0.142 / 0.141 (tie) | 0.637 / **0.681** |
| | PVT-v2 | **0.168** / 0.136 | **0.192** / 0.088 | **0.676** / 0.454 |
| | EfficientViT-B2 | **0.336** / 0.208 | **0.242** / 0.107 | **0.674** / 0.462 |
| | MaxViT-S | 0.172 / **0.188** | 0.183 / **0.242** | 0.574 / **0.684** |
| ADE20K (5,795 regions) | SegFormer-B2 | **0.445** / 0.218 | **0.299** / 0.106 | **0.663** / 0.306 |
| Cityscapes (5,297 regions) | SegFormer-B2 | **0.585** / 0.487 | **0.371** / 0.214 | 0.777 / 0.000 ⚠ |

- **Honest reading:** HiLRP wins clearly on ImageNet-S, on PVT and EfficientViT everywhere, and on both segmentation sets. On COCO it is only slightly ahead on Swin and **behind on MaxViT** (all three metrics). That is in the paper.
- **Small objects explain most of it:** objects under 5% of the image (ImageNet-S, Swin-B): pointing 0.60 vs 0.39, RMA − area 0.120 vs 0.047. Objects over 50%: Grad-CAM points better (0.97 vs 0.85). Even on COCO MaxViT, HiLRP is ahead on the smallest objects.
- **New honest finding, multiple objects:** on COCO, HiLRP's peak lands on *another* annotated object more often than Grad-CAM's (Swin-B, correctly classified: 0.16 vs 0.06). Could be the model genuinely using context, could be a localization error; we can't tell yet. It's in the paper as such.
- **Misclassified images:** SRG collapses to about 0.05 for *both* methods (Swin-B HiLRP 0.363 → 0.059; Grad-CAM 0.279 → 0.069). HiLRP's lead comes from correctly classified images.
- ⚠ **Cityscapes Grad-CAM pointing 0.000 is an artefact, not a win:** Seg-Grad-CAM's maximum is always the top-left 16×16 block (a border token of the coarsest feature map), and Cityscapes labels that corner as void. I checked 12 explanations: all peak at (0, 0). Fair fix: exclude void pixels when scoring, for both methods, then re-run. The paper reports the 0.000 with this explanation and a [TBD] for the void-excluded value.
- **False alarm I checked:** the COCO EfficientViT HiLRP files looked like they predated the in-place fix, but ada's clock is on UTC; they were produced 2 h 20 min *after* the fix and are valid.

**Using ada (your offer):** ada's three GPUs currently show 98% load with 16 GB used each by other jobs. They still have about 33 GB free each, so I'm running there, but jobs will be slower than on an idle card.
- Running now on ada GPU 2: the component ablation (A1 no guard, A2 LRP-0, A3 AttnLRP attention) on COCO val for Swin, PVT, EfficientViT, MaxViT.
- Copying the ImageNet-S and VOC caches to ada's local disk (the servers can't copy to each other, so it streams through the laptop at about 1.2 MB/s). When they land: the ablation on full ImageNet-S (GPU 0/1) and HiLRP on VOC.

**Video datasets (your new request): feasible, after Reviewer 1.** See section 6.4.

---

## 1. The short version

- **Faithfulness: HiLRP beats Grad-CAM on every backbone.** SRG is the metric that checks whether the map shows what the model actually uses. On 1,019 development images, HiLRP's SRG is significantly higher than Grad-CAM's on all five backbones (paired bootstrap, 95% CI).
- **Overlap: Grad-CAM beats HiLRP on Swin and MaxViT.** On the raw-overlap metric (RRA), Grad-CAM's smooth blob fills large objects well. A centred Gaussian that never looks at the model scores almost as high, so that metric rewards blobs, not explanations.
- **Area-corrected overlap: HiLRP wins or ties everywhere.** On RMA − area (overlap minus what a random map gets), HiLRP wins on Swin, PVT and EfficientViT and ties on MaxViT.
- **Small objects: Grad-CAM's map is too coarse.** The scale sweep shows its precision collapses as objects shrink; HiLRP stays on the object.
- **A better default exists.** γ = 0.1 improves faithfulness and conservation on all five backbones, and it was chosen on development data only. Your decision (section 7).
- **Open problems:**
  1. ~~On segmentation, HiLRP has a negative SRG~~ **Fixed** (section 5.4b): every raw SegFormer logit is negative; explaining the centred logit gives SRG +0.37 (40-image check). The full re-run is queued.
  2. **MobileViT.**
     - **v1:** the missing attention rule is now wired in, and HiLRP's dev SRG is 0.354, on a par with the best backbones. Relevance sums still inflate (section 6.1).
     - **v2:** remains hard.
  3. ~~ViT Grad-CAM baseline broken~~ **Fixed** (pointing 0.035 → 0.83 on a 30-image check); re-runs queued.

### New today (2026-11-28, afternoon)

- **The sign of the explained output matters.** zennit's generalized γ rule amplifies the contributions that share the output's sign. A *negative* target logit therefore gives a sign-inverted map.
  - SegFormer/ADE20K: the predicted-class logit sum was negative in 534 of 535 regions.
  - EfficientViT-B2: 6.5% of dev targets are negative.
- **Fix: explain the centred logit z_c − mean_k z_k.** It is what the softmax sees, it is positive for the predicted class, and it is the established contrastive target of CLRP/SGLRP. It is now a switch (`target=centred`) and is being tested on the dev split for all 7 backbones.
- **⚠ Important bug: in-place activations switched off the identity rule** (`hilrp/lxt_fixes.py`).
  - **Mechanism.** LXT computes `output = fn(input)` and then the ratio `output / input`. timm builds many activations in place (`SiLU(inplace=True)`, `Hardswish(inplace=True)`), so `input` is already overwritten, the ratio is 1, and the rule is not applied.
  - **Affected models:**

    | Model | In-place activations |
    |---|---|
    | EfficientViT-B2 | 42 Hardswish |
    | MobileViT-v1 | 25 SiLU |
    | MobileViT-v2 | 16 SiLU |
    | MaxViT-S | 11 SiLU (results measured identical, so unaffected in practice) |
    | Swin, PVT, ViT | none |

  - **Fix:** run the activation on a copy. All 8 ports now use it.
  - **EfficientViT-B2, 100 hard-split images:**

    | | Smoothed pointing | RMA − area | Pixel sum | Stage sums |
    |---|---|---|---|---|
    | Old (buggy) rule | 0.74 | +0.096 | 0.51 | 0.44 0.35 0.31 0.98 **6.40** |
    | **Fixed rule** | **0.82** | **+0.219** | **0.01** | 0.02 0.03 0.10 0.29 2.34 |

  - **Localization more than doubles, but the relevance sum collapses.** So **the paper's EfficientViT conservation numbers (Table 3: 0.13 and 0.35) came from the bug.** With the rule actually applied, the BatchNorm-folded conv biases absorb the relevance, which is also MobileViT's whole problem.
  - **Bias-free γ rule** (`hilrp/conv_rules.py`; the branch sign comes from the bias-free sum, so it never explodes):

    | Model | Pixel sum | Stage sums | RMA − area |
    |---|---|---|---|
    | EfficientViT-B2 | **1.13** | 1.13 1.15 1.15 1.19 1.56 | +0.035 (map spreads) |
    | MobileViT-v1 | 0.44 | stable | +0.063 |

  - **MobileViT-v2** (100 images, fixed identity rule):

    | | Smoothed pointing | RMA − area | Pixel sum |
    |---|---|---|---|
    | γ rule | 0.69 | +0.192 | 0.000 |
    | Bias-free γ rule | **0.76** | +0.122 | 0.04 |

    In v2, relevance is still lost in the last two stages (1.00 → 0.24 → 0.09). So beyond the convs, the GroupNorm1 affine bias and the separable-attention rule also leak there. That is the next thing to trace.
  - **Middle rule tested: no sweet spot.** The family keeps a fraction λ of each conv's folded bias (`GammaPartialBias` in `hilrp/conv_rules.py`; λ = 1 is bit-identical to zennit's γ rule, λ = 0 is exactly conservative). 100 images; each cell is RMA − area / pixel sum:

    | Model | λ = 1 | λ = 0.5 | λ = 0.25 | λ = 0.1 | λ = 0 |
    |---|---|---|---|---|---|
    | EfficientViT-B2 | **0.219** / 0.01 | 0.136 / 0.00 | 0.119 / 0.00 | 0.111 / 0.00 | 0.035 / **1.13** |
    | MobileViT-v1 | 0.199 / 0.00 | 0.075 / 0.00 | 0.106 / 0.05 | 0.079 / 0.29 | 0.063 / 0.44 |
    | MobileViT-v2 | 0.192 / 0.00 | 0.167 / 0.00 | 0.153 / 0.00 | 0.136 / 0.01 | 0.122 / 0.04 |

    - **Absorption compounds** over about 30 conv layers, so even a 10% bias share zeroes the sum.
    - **The folded BatchNorm biases carry most of the logit relative to the zero reference.** Explaining them away keeps the map sharp.
    - **Proposed honest framing: a complete decomposition with an explicit bias ledger,** logit = Σ pixel relevance + relevance absorbed by biases. The ledger is exact for every rule, and we report its size per backbone. It is small on Swin, PVT and ViT and dominant on the BatchNorm-folded conv backbones (EfficientViT, MobileViT).
  - **Regression test added:** `test_identity_rule_holds_for_in_place_activations` fails on LXT's own version (R_in 1.887 vs R_out 1.709) and passes on the fix. All tests pass: main suite 57, backend 57.
  - **The trade-off is the open research question:** biases absorbing relevance gives a sharp map with a zero sum; a bias-free rule gives an exact sum with a diffuse map. **Your decision needed** (section 7, item 5).
  - Dev results made with the bug are set aside in `results/dev_legacy_inplace/` (11 files); the affected dev cells are re-running with the fix.
- All tests pass: 45 port tests (including the new fresh-interpreter coverage audit, which would have caught the MobileViT-v1 gap) and 10 variant tests.

---

## 2. Reviewer 1 checklist

**Point-by-point response draft:** `response_R1_draft.md` in this folder. It has the full structure for R1.1–R1.4; pending numbers are marked [TBD] and dev-split numbers *(prelim.)*.

| Comment | What R1 asked | Status |
|---|---|---|
| **R1.1** | Novelty vs AttnLRP / CP-LRP | Reframing agreed: the resolution-reduction rule is presented as the γ rule (a unification). **What is new:** per-family attention ports, the norm/gating guard with its audit, and the four-primitive typing. Code switches for the ablation are done. **Still to do:** novelty table and text (cite Ali et al. 2022). |
| **R1.2** | Complex, diverse datasets | Full datasets built (section 4). Baselines are done on VOC and on full ImageNet-S for Swin and PVT. **HiLRP full runs started today.** Segmentation (ADE20K) is done. Detection is not started. |
| **R1.3** | Component ablation | All switches built and tested (`hilrp/variants.py`, 6 tests pass). The dev-split ablation is done (section 5). The full-test ablation ladder is running now. |
| **R1.4** | Dataset statistics and sampling | All sets are evaluated on **every** image (no sampling); correct and misclassified images are reported separately. **The statistics table is done** (in `response_R1_draft.md`). ImageNet-S: median object area 24%, central. COCO: median 8%, 35% below 5% of the image, off-centre, 43% multi-object. ObjectNet is still downloading. |

**Ablation ladder** (each row removes one HiLRP component):

| Row | Configuration | Shows |
|---|---|---|
| A0 | Naive AttnLRP (existing `attnlrp` method) | Starting point |
| A1 | HiLRP with `guard=naive` | What the norm/gating guard adds (the PVT conservation collapse) |
| A2 | HiLRP with `rr=lrp0` | What the γ rule on resolution reduction adds |
| A3 | HiLRP with `attn=attnlrp` | CP-LRP attention vs AttnLRP attention inside our ports |
| A4 | **HiLRP (full)** | |

**Early ablation results (2026-11-28, 17:05 UTC; read this, it matters for R1.1):**

| Set / backbone | Row | n | Pointing | RMA − area | SRG |
|---|---|---|---|---|---|
| COCO / Swin | A4 HiLRP (CP-LRP attention) | 3,679 | 0.637 | 0.142 | 0.185 |
| COCO / Swin | A3 AttnLRP attention in our port | 3,679 | **0.680** | **0.212** | 0.183 |
| COCO / PVT | A4 HiLRP | 3,679 | **0.676** | **0.192** | **0.168** |
| COCO / PVT | A1 no guard | 3,679 | 0.514 | 0.090 | 0.056 |
| ImageNet-S / Swin | A4 HiLRP | 12,352 | 0.815 | 0.207 | **0.321** |
| ImageNet-S / Swin | A0 plain AttnLRP | 7,500 so far | **0.862** | **0.274** | 0.282 |

- **The guard is clearly worth it on PVT.** Without it, SRG falls from 0.168 to 0.056 (to a third), and localization roughly halves. This is the strongest ablation evidence so far.
- **On Swin, CP-LRP is not the best attention rule for localization.** AttnLRP's attention rule localizes better, both inside our port on COCO and as plain AttnLRP on ImageNet-S (partial). CP-LRP keeps higher SRG on ImageNet-S (0.321 vs 0.282) and is tied on COCO. This is unfavourable to our current default and must be reported in Table "Component ablation". It also raises a possible change (a new decision): use the AttnLRP attention rule for Swin. That would have to be chosen on the dev split first, never on these test numbers.

---

## 3. Bugs found and fixed

| Bug | Effect | Fix |
|---|---|---|
| MaxViT: timm's `GELUTanh`, its own GELU/Tanh classes and squeeze-excitation had **no LRP rule** | Stage-3 relevance sum 0.80 instead of 1.00; pixel sum 0.16 | Patched all of them; SE now uses the gating rule (detached gate). Stage sum now **1.00**, pixel sum **0.29**. The Table 3 MaxViT row must be re-run. |
| MaxViT BatchNorm merge blew relevance up (median pixel sum −348×) | Unstable maps | Replaced with an exact fold (checked to 8e-16 in float64), kept **opt-in**, with the failure recorded in the code. |
| No check that every activation/norm has a rule | Bugs like MaxViT's can hide | New test: every model is audited automatically. 33 port tests pass. |
| **MobileViT-v1 (`mobilevit_s`) is routed to the v2 port**, which has no rule for standard attention or LayerNorm (found today) | HiLRP on MobileViT-v1 is not HiLRP: attention and LayerNorm run the plain gradient | **To fix** (section 6) |
| **Grad-CAM on ViT-B in the new eval script**: pointing 0.035, below random (found today) | The baseline is broken, not the method (the paper's old bench gives 0.93) | **To fix** before any ViT row is reported |
| Server crashes: out of GPU memory on SmoothGrad (MaxViT and PVT on VOC) | Two missing cells | Re-run when the GPU is free (the queue skips finished cells) |
| **CLIP port applied no rules on open_clip ≥ 3 (found 2026-11-28, night).** open_clip 4.2.2 builds CLIP ViTs from its own `Attention` (not `nn.MultiheadAttention`), a `LayerNorm` subclass that overrides `forward`, and `QuickGELU`. The port patched only the torch classes. | On OpenAI-format CLIP models, HiLRP had no CP-LRP attention, no LayerNorm identity rule and no QuickGELU rule: effectively Gradient × Input with γ on Linear layers. **The paper's CLIP section (OpenAI ViT-B/16, QuickGELU) is affected if it was produced on open_clip ≥ 3; its figures must be re-run.** BiomedCLIP is not affected (timm trunk, ViT port). | Fixed in `hilrp/clip_lxt.py` (patches open_clip's classes, CP rule for its Attention, unsupported variants raise). New audit `hilrp/tests_backend/test_clip_port.py` (rule coverage and forward equivalence on real open_clip ViTs): the ViT-B/32 case passes; the ViT-B/16 case is still running on the busy CPU. |

---

## 4. Datasets and model accuracy

All standard ImageNet `timm` checkpoints, no retraining.

| Dataset | Images | Why it's there |
|---|---|---|
| ImageNet-S validation (full) | 12,352 | Pixel masks; the main test set |
| ImageNet-S **development split** (ImageNet *train* images) | 9,163 (1,019 used) | Settings are chosen here, never on test data |
| PASCAL VOC 2007 test (full) | 4,497 (854 with 2+ classes) | Multi-object scenes |
| COCO val2017 | 3,679 | Multi-object scenes, many small objects |
| COCO train2017 | 86,571 (37,264 with 2+ classes) | Large multi-object set (cheap methods) |
| ObjectNet (all annotated images) | 18,574 (about 10,000 fetched so far) | Unusual viewpoints and backgrounds; restricted 113-class accuracy |
| ADE20K validation (segmentation) | 2,000 | Beyond classification |

**Top-1 / top-5 accuracy measured so far:**

| Model | ImageNet-S full | VOC 2007 (any present class) |
|---|---|---|
| Swin-B | 86.1% / 97.3% | 63.2% / 86.4% |
| PVT-v2-b2 | 84.7% / 96.2% | 59.3% / 82.7% |
| EfficientViT-B2 | running | 59.0% / 82.1% |
| MaxViT-S | running | 59.9% / 85.0% |
| ViT-B/16 | running | 63.8% / 86.7% |
| SegFormer-B2 (ADE20K) | **mIoU 45.7%**, pixel accuracy 80.8% | |

---

## 5. Results so far

### 5.1 Which metrics to trust (sanity check)

A trustworthy metric must give **content-free maps** (random noise, a centre blob, an edge detector that ignores the model) low scores.

Full ImageNet-S, Swin-B:

| Map | Pointing (15 px tolerance) | RRA | RMA − area | SRG (faithfulness) |
|---|---|---|---|---|
| Random noise | 0.46 | 0.29 | **0.00** | **0.00** |
| Centre Gaussian | **0.84** | **0.54** | 0.12 | 0.16 |
| Edge detector | 0.69 | 0.41 | 0.10 | 0.19 |
| Grad-CAM | 0.96 | 0.66 | 0.19 | 0.25 |

- **Pointing with tolerance is unreliable:** the centre blob gets 0.84.
- **Raw RRA/AP are unreliable** on large centred objects: the centre blob beats most real methods.
- **RMA − area and SRG are calibrated:** random scores zero.

**Recommendation:** headline metrics are **RMA − area** (localization) and **SRG** (faithfulness), plus **top-1% precision** and **halo** for spatial precision. Strict pointing is kept as a secondary metric for continuity with the old tables.

### 5.2 Development split: HiLRP vs Grad-CAM, and the HiLRP settings (n = 1,019)

| Backbone | SRG: HiLRP | SRG: Grad-CAM | RMA−a: HiLRP | RMA−a: Grad-CAM | RRA: HiLRP | RRA: Grad-CAM |
|---|---|---|---|---|---|---|
| Swin-B | **0.343** | 0.266 | **0.212** | 0.192 | 0.528 | **0.678** |
| PVT-v2-b2 | **0.322** | 0.214 | **0.273** | 0.116 | **0.580** | 0.561 |
| EfficientViT-B2 | **0.359** | 0.047 | **0.161** | −0.072 | **0.407** | 0.314 |
| MaxViT-S | **0.354** | 0.300 | 0.291 | 0.298 (tie) | 0.521 | **0.700** |
| ViT-B/16 | 0.284 | (broken) | 0.191 | (broken) | 0.557 | (broken) |

Every SRG difference is significant (95% paired-bootstrap CI excludes zero).

**HiLRP settings: change versus the published default (γ = 0.25).** "+" and "−" mean significant, "=" means within noise; cons means conservation is closer to 1.

| Variant | SRG | RMA−a | RRA | Conservation | Verdict |
|---|---|---|---|---|---|
| **γ = 0.1** | **+ on all 5** (+0.006 to +0.020) | + on 3, − on 2 | − on 4 | **+ on all 5** | **Best for faithfulness and conservation** |
| γ = 0.5 | − on all 5 | mixed | + on 4 | − on all 5 | Worse |
| z^B on the pixel layer | − on 5 (EfficientViT −0.14, MaxViT −0.10) | ≈ | **+ large** on Swin (+0.18), PVT (+0.15), ViT | mixed | Prettier maps, less faithful |
| AttnLRP attention in our ports | ≈ (+ on EfficientViT and ViT) | **+ on 4** | + on 4 | **− on 4** (Swin −0.49) | Better localization at the cost of conservation |

**Pre-stated selection rule:** faithfulness (SRG) first, conservation second, and keep the published default on a tie. This picks **γ = 0.1**. The gains are small but consistent on every backbone. It also answers the paper's own limitation ("γ does more work than we'd like"), because γ is now chosen by a stated rule on held-out data. **Your decision: section 7, item 1.**

### 5.3 VOC 2007, all 4,497 images (baselines; HiLRP is queued)

| Backbone | Grad-CAM pointing | Grad-CAM RMA−a | Grad-CAM SRG | Best gradient method SRG |
|---|---|---|---|---|
| Swin-B | 0.868 | 0.202 | 0.162 | SmoothGrad 0.114 |
| PVT-v2-b2 | 0.685 | 0.139 | 0.138 | IG 0.059 |
| EfficientViT-B2 | 0.632 | 0.122 | 0.212 | SmoothGrad 0.288 |
| MaxViT-S | 0.846 | 0.291 | 0.205 | IG 0.083 |

Sanity maps on VOC: random SRG 0.00, centre 0.06–0.09, edges 0.10–0.18.

### 5.4 Segmentation: SegFormer-B2 on ADE20K (2,000 images, 5,795 explained classes)

| Method | Pointing | RMA − area | Top-1% precision | Distractor (lower is better) | RRA | SRG |
|---|---|---|---|---|---|---|
| **HiLRP** | **0.687** | **+0.277** | **0.608** | **0.246** | 0.239 | **−0.428** ❗ |
| Seg-Grad-CAM | 0.306 | +0.106 | 0.320 | 0.552 | 0.306 | +0.218 |
| Integrated Gradients | 0.593 | +0.157 | 0.505 | 0.316 | 0.328 | +0.137 |
| Input × Gradient | 0.562 | +0.164 | 0.486 | 0.350 | 0.315 | +0.011 |
| Centre (sanity) | 0.176 | −0.003 | 0.175 | 0.727 | 0.175 | +0.062 |

- **HiLRP is far ahead on every localization and precision metric.**
- **Its SRG is negative.** In plain words: deleting the patches HiLRP calls *least* relevant hurts the model more than deleting the ones it calls *most* relevant.
- This must be explained or fixed before it goes in the paper. Suspects:
  1. Large negative relevance on the object itself.
  2. The region-sum target, so the explained score differs from the score being flipped.
  3. The blur used to delete patches doesn't remove "stuff" classes such as wall, sky and floor.
- **Next step: diagnose it.**

### 5.4b Segmentation after the fix: explain the centred logit (40-image check; full re-run queued)

The diagnosis found 86% of HiLRP's relevance mass on the object was **negative**. Cause: SegFormer's ADE20K logits are all negative (the class wins only *relative* to the others), and the γ rule follows the output's sign.

| Method (centred target for all) | Pointing | RMA − area | Top-1% precision | RRA | AP | SRG |
|---|---|---|---|---|---|---|
| **HiLRP** | **0.702** | **+0.295** | **0.701** | 0.542 | 0.519 | **+0.366** |
| Seg-Grad-CAM | 0.096 | +0.265 | 0.384 | **0.581** | **0.557** | +0.281 |
| Input × Gradient | 0.579 | +0.149 | 0.492 | 0.332 | 0.308 | −0.010 |

HiLRP's SRG went from −0.43 to +0.37, and its RRA from 0.24 to 0.54.

**Full ADE20K re-run with the centred target (HiLRP, 2,000 images, 5,795 explanations):**

| Metric | Value |
|---|---|
| Pointing | 0.663 |
| RMA − area | +0.299 |
| RRA | 0.516 |
| Top-1% precision | 0.682 |
| AP | 0.488 |
| **SRG** | **+0.445** (was −0.428) |
| Distractor | 0.222 |

Seg-Grad-CAM, Input × Gradient, Integrated Gradients and SmoothGrad are re-running with the same target.

### 5.4c Cityscapes (street scenes): done 2026-11-28 (500 validation images, 5,297 explained class regions)

- **Model accuracy:** mIoU 74.7%, pixel accuracy 95.4% (all 500 validation images, at half resolution 512 × 1024; NVIDIA's full-resolution figure is about 81%).
- **Results (centred logit for both methods):**

  | Metric | HiLRP | Seg-Grad-CAM |
  |---|---|---|
  | SRG | **0.585** | 0.487 |
  | RMA − area | **0.371** | 0.214 |
  | RRA | **0.471** | 0.338 |
  | top-1% precision | **0.553** | 0.330 |
  | Pointing | 0.777 | 0.000 ⚠ |
  | Distractor (peak on another class) | 0.117 | 0.004 |
  | Halo (lower is better) | 10.7 | **3.4** |

- ⚠ **Grad-CAM's 0.000 pointing is a border artefact** (peak always at the top-left 16×16 block, which Cityscapes marks void). To do: score with void pixels excluded for every method, then re-run both (Grad-CAM is quick; HiLRP takes a few hours on one GPU). ADE20K's Grad-CAM pointing (0.306) may be partly affected too.
- **HiLRP's halo is high:** its relevance spills into a ring around small objects (poles, signs), or its faint edge texture lands there. Worth a look in the Cityscapes figure.
- **Still to run:** gradient baselines and sanity maps on Cityscapes.
- **Data location:** turing `/tmp/hilrp-e21283/cityscapes` (12 GB, local disk; not copied to the shared /home).

#### Original notes (code ready before the download)

- **Model:** the official `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` (standard weights, same port, no new rules).
- **Data:** the 500 validation images, 19 classes.
- **Why it suits HiLRP:** traffic lights, signs, poles, pedestrians, riders and bicycles are tiny but decisive, which is HiLRP's strongest regime.
- **Settings:**
  - every present class is explained, with a presence threshold of 0.05% of the image instead of ADE20K's 1%, so the small classes are included;
  - half resolution (512 × 1024) by default, because LRP at 1024 × 2048 needs more than 34 GB of GPU memory; `--size 1024x2048` when a GPU is free.
- **Verified:**
  - smoke-tested end to end (HiLRP and Grad-CAM) on a stand-in image;
  - ADE20K results are unchanged by the generalization (identical on 8 images; SRG within 0.004 from batching).
- **You need to:** register at cityscapes-dataset.com (free, non-commercial), then on turing run `csDownload gtFine_trainvaltest.zip leftImg8bit_trainvaltest.zip` into `/tmp/hilrp-e21283/cityscapes` and unzip (about 11 GB).

### 5.5 Small objects: the controlled scale sweep (exposes Grad-CAM's low precision)

One object is cut out with its mask and pasted at shrinking sizes onto a blurred background of another class.

| Pointing (on the object) | 100% | 40% | 25% | 15% |
|---|---|---|---|---|
| Swin-B: HiLRP | 0.98 | **0.93** | **0.88** | **0.62** |
| Swin-B: Grad-CAM | 0.97 | 0.78 | 0.47 | 0.15 |
| EfficientViT-B2: HiLRP | 0.93 | **1.00** | **0.82** | **0.80** |
| EfficientViT-B2: Grad-CAM | 0.35 | 0.40 | 0.28 | 0.08 |

- Grad-CAM's map is a 7×7 grid (one cell per 32×32 px), so it cannot point at anything smaller.
- Its halo (relevance spilling outside the object) is about 1.7× HiLRP's at 25% size.
- **Caveat:** the blurred background makes the edge detector strong too. Real small objects are the main evidence: the ImageNet-S small-object stratum (about 2,170 images) and COCO's small instances.

### 5.6 Figures to check (qualitative grids, R1.2)

All six grids are in `revision_figures/` next to this file (originals in `figures/qualitative/` at the repo root; script `scripts/eval/qualitative_grid.py`).

**How the images were chosen:** by a fixed rule and a fixed random seed (seed 0), never by hand, so the failures are whatever the rule happened to draw. The "small" rule takes images whose target covers less than 5% of the frame; the "multi" rule takes images with two or more annotated classes. The target is the present class the model scores highest.

**How to read every grid:**
- **Column 1:** the input. Green outline = the target object; cyan dashed = other annotated objects.
- **Column 2, HiLRP:** red = evidence *for* the class, blue = evidence *against* it (signed, like a balance sheet).
- **Column 3, Grad-CAM:** heat map (bright = important). It is always a smooth blob because it is a 7×7 grid stretched to 224×224.
- **Column 4, Integrated Gradients:** signed, like HiLRP.
- **The × marks each map's single highest point:** yellow = on the target (a "hit"), red = a miss.
- **Each title gives RMA − area:** how much of the map's positive evidence falls on the object, minus what a random map would get. 0 = no better than random; higher is better.

#### (a) COCO, multi-object scenes, Swin-B: used in the paper (left panel)

![COCO multi-object, Swin-B](revision_figures/coco_multi_swin.png)

- **Good:** HiLRP follows the outlines of the liner, pizza, bench, locomotive and notebook. Grad-CAM misses the liner and the notebook, and its pizza blob spills onto the table and the child.
- **Failure:** HiLRP misses the mobile phone held to the ear.
- **What to notice:** the faint edge texture HiLRP draws over the whole image. It is real relevance at edges, and it is why HiLRP's raw-overlap score (RRA) is lower than Grad-CAM's.

#### (b) COCO, small objects, EfficientViT-B2: used in the paper (right panel)

![COCO small objects, EfficientViT-B2](revision_figures/coco_small_efficientvit.png)

- **Good:** HiLRP lands on the lower clock face (+0.26) and the television (+0.20); Grad-CAM misses both, peaking on the building and on the painting above the sofa.
- **Failures, all real:** HiLRP misses the dining table (only a sliver is visible at the top edge), the bananas on the bird feeder (its peak is up in the leaves, though RMA − area is still +0.17), the Windsor tie (its peak is on the shirt next to it), and the teddy bear (its peak sits just above the outline). **Grad-CAM hits the teddy bear**, one of the cases where the coarse blob wins.
- **What to notice:** Grad-CAM on EfficientViT often peaks on unrelated things (the building edge, the painting): this backbone has no clean final feature map for Grad-CAM to use.

#### (c) COCO, multi-object scenes, EfficientViT-B2

![COCO multi-object, EfficientViT-B2](revision_figures/coco_multi_efficientvit.png)

- Same images as (a), explained for a different model (the target can differ because the model's top class differs, e.g. "passenger car" instead of "locomotive").
- **Good:** pizza (+0.48 vs Grad-CAM +0.29), passenger car (HiLRP hit; Grad-CAM peaks on the railway tracks, RMA − area −0.03), mobile phone (+0.12 vs +0.02).
- **Failures:** HiLRP misses the park bench (its peak is on the person's legs beside it) and the notebook (just outside the outline); Grad-CAM hits the bench.

#### (d) COCO, small objects, Swin-B

![COCO small objects, Swin-B](revision_figures/coco_small_swin.png)

- **Good:** clock face, television and teddy bear are hit with tight maps.
- **Failures:** HiLRP misses the bananas and the bow tie; Grad-CAM hits the bananas.

#### (e) ImageNet-S, small objects (< 5% of the frame), Swin-B

![ImageNet-S small objects, Swin-B](revision_figures/imagenets_small_swin.png)

- **Best example:** the two small orchids. HiLRP outlines each flower separately; Grad-CAM puts one blob between them and misses both.
- **Note:** a fine 4-pixel grid texture on HiLRP maps comes from Swin's 4×4 patch embedding.

#### (f) ImageNet-S, small objects, EfficientViT-B2

![ImageNet-S small objects, EfficientViT-B2](revision_figures/imagenets_small_efficientvit.png)

- **Grad-CAM misses all six**, often peaking in a corner.
- **HiLRP hits** the orchids and the shopping cart (RMA − area +0.34 to +0.50).
- **HiLRP failures:** the monitor (its peak lands on the rabbit next to it) and the sunglasses (its peak lands on the hands holding them).

**Still to make:** a Cityscapes street-scene grid (needs a small segmentation version of the grid script), and a "worst cases" grid chosen by rule (lowest RMA − area per backbone) for the failure-case part of R1.2.

**Medical and plant data:** only community fine-tuned checkpoints exist on Hugging Face (no standard weights), so I recommend staying with small objects in standard datasets. Your decision: section 7, item 2.

---

## 6. Improving HiLRP: plan, with MobileViT first

### 6.1 MobileViT-v1 (`mobilevit_s`): fix now; should become a strong row

MobileViT-v1 is made of convolution + BatchNorm, SiLU, standard multi-head attention, LayerNorm, and unfold/fold. **Every one of these is already a HiLRP primitive.** The port simply never wired them in for v1.

Plan:
1. Add CP-LRP for timm's `Attention` class and the identity rule for `nn.LayerNorm` inside MobileViT.
2. Add the coverage test.
3. Measure the conservation trace and evaluate on dev and full ImageNet-S.

Expected result: a clean "hybrid CNN-transformer" row that **removes MobileViT from the limitations** for v1.

**Result after both fixes (v1 attention/LayerNorm wired in, in-place identity rule), dev split, n = 1,019, finished 2026-11-28 evening:**

| Backbone | Method | Pointing | RMA − area | RRA | SRG |
|---|---|---|---|---|---|
| MobileViT-v1 (acc 90.1%) | **HiLRP (γ = 0.25)** | 0.772 | **0.356** | 0.482 | **0.414** |
| | HiLRP z^B pixel rule | **0.820** | **0.390** | 0.607 | **0.429** |
| | Grad-CAM | 0.783 | 0.078 | **0.622** | 0.390 |
| | SmoothGrad | 0.627 | 0.086 | 0.519 | 0.322 |
| | Input × Gradient | 0.533 | 0.094 | 0.429 | 0.221 |
| MobileViT-v2 (acc 86.1%) | **HiLRP (γ = 0.25)** | 0.836 | 0.384 | 0.486 | 0.362 |
| | HiLRP γ = 0.1 | 0.839 | 0.359 | 0.471 | 0.373 |
| | Grad-CAM | running | | | |
| EfficientViT-B2 (acc 95.4%) | **HiLRP (γ = 0.25)** | 0.852 | 0.324 | 0.498 | **0.569** |
| | HiLRP γ = 0.1 | 0.859 | 0.330 | 0.501 | 0.576 |
| | Grad-CAM | 0.278 | −0.072 | 0.314 | 0.047 |
| | SmoothGrad | 0.801 | 0.142 | **0.639** | 0.493 |

**What this says:**
- **MobileViT-v1 is now a strong row.** Before the fixes HiLRP's SRG was 0.354; now 0.414, ahead of Grad-CAM (0.390), and RMA − area is 4.5× Grad-CAM's (0.356 vs 0.078). Grad-CAM still wins raw RRA (it is a big blob that covers big objects).
- **MobileViT-v2** (the paper's limitation case) also localizes well: RMA − area 0.384, pointing 0.84. Grad-CAM comparison is still running.
- **EfficientViT:** HiLRP SRG 0.569 vs Grad-CAM 0.047; Grad-CAM essentially fails on this backbone.
- **Settings:** on the three mobile backbones, γ = 0.1 and the centred target change SRG by under ±0.01. CP-LRP vs AttnLRP attention is also within 0.01. So the dev-split choice will be driven by Swin/PVT/MaxViT/ViT, where differences are larger.
- **Caveat that still stands:** these maps are good, but the pixel sum on these BatchNorm-folded backbones is ≈ 0 (biases absorb the logit), so conservation is reported via the bias ledger (decision 5).

**Conservation is still broken: the sums inflate about 100× toward the pixels.** The cause is now pinned down:
- zennit's generalized γ rule gives each conv a sum ratio of 1 + |b|/denominator.
- After the BatchNorm merge, MobileNet-style convs have large **negative** biases and small positive outputs.
- So every layer inflates a little, and about 30 conv layers compound it.

**Rules tried (60 images each), none conserves:**
- γ at 0.25, 1 and 4, plus the z⁺ and α2β1 rules
- the γ rule with the bias left out (breaks the sign branch and explodes)
- flat and w² rules on the depthwise convs

**Next idea:** a "bias-as-input" redistribution that hands the bias's share back to the inputs in proportion to their contribution, with denominators that keep the output's sign. If that fails, MobileViT gets reported as *faithful and well-localized, with a measured, unbounded sum deviation*, which is honest and still better than today's text.

### 6.2 MobileViT-v2: the hard case (the paper's limitation)

Three ideas, each tested on the dev split with the same selection rule:
1. **GroupNorm1 (one group, normalizes over the whole map).** Try a rule that treats the global-mean subtraction as a linear map and gives its relevance back to each location, rather than spreading it over the image.
2. **Separable attention.** The current rule keeps the key path live and halves the product. Test a strict CP analog (context vector detached), and the AttnLRP-style split.
3. **Depthwise convolutions:** try a per-channel rule, plus γ = 0.1 (the dev winner).

### 6.3 Novelty: how to make it stronger for R1.1

- **The guard with an audit is a contribution reviewers can check.** The test suite proves that a generic recipe leaves timm's own norm and activation classes on the plain gradient. It reproduces the PVT relevance collapse: stage sums −0.0002, 0.004 and 0.006 instead of 1.000. The MaxViT bug fixed today is another real example.
- **Selecting γ on held-out data under a conservation constraint** turns the "γ does more work than we'd like" limitation into a procedure.
- **Segmentation (SegFormer)** shows the primitives carry over to a dense-prediction model with no new rules: the same port and the same four primitives. MobileViT-v1 would show the same for a CNN-transformer hybrid.

### 6.4 Video transformers (your request, 2026-11-28): plan

**Why it's worth doing:** it's the strongest possible demo of "coverage by construction". A video transformer uses the same four primitives in a new arrangement: the tubelet embedding is a 3D strided convolution (our resolution-reduction primitive in space-time), and divided space-time attention is ordinary attention applied after a reshape (reindexing). If HiLRP explains these models with **no new rule**, that's a clean novelty result for R1.1.

**Official checkpoints exist (standard weights, from the authors, on Hugging Face):**

| Model | Attention design | Checkpoint | License |
|---|---|---|---|
| TimeSformer-B | divided space-time (time, then space) | `facebook/timesformer-base-finetuned-k400` | CC BY-NC 4.0 |
| VideoMAE-B | joint space-time over 3D tubelets | `MCG-NJU/videomae-base-finetuned-kinetics` (also `-ssv2`) | CC BY-NC 4.0 |
| ViViT-B | factorised encoder (spatial, then temporal) | `google/vivit-b-16x2-kinetics400` | MIT |

**Datasets:**
- **Kinetics-400 validation** (about 20k clips, the dataset all three were trained for): gives accuracy and space-time faithfulness (SRG, deleting space-time tubes). The CVDF mirror serves it as tar files, so no YouTube scraping is needed.
- **Localization ground truth:** AVA-Kinetics person boxes on Kinetics clips (actions centre on people), or Something-Something-v2 with VideoMAE-SSv2 (hand-object actions, where *when* matters as much as *where*; needs a free registration).
- **New metric only video allows: temporal localization.** Does relevance concentrate on the frames where the action happens? TimeSformer and Grad-CAM can be compared per frame.

**Cost:** about 1 day of porting (the ports are mostly the existing ViT port), plus downloads. LRP memory grows with frames × tokens (8–16 frames × 196 tokens), so it suits ada's 48 GB cards.

**My recommendation:** start it once the Reviewer 1 tables are filled (ablation and VOC finish tonight and tomorrow). It would sit in the paper next to CLIP and CrossViT as "new families with no new rule". Your call (decision 6).

### 6.5 Medical domain: BiomedCLIP, zero-shot (you approved 2026-11-28; running)

**Model:** Microsoft's official BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, MIT license), used as released. It was trained by Microsoft on 15M PubMed figure-caption pairs; we don't fine-tune it.
- Its image tower is a standard timm ViT-B/16, so HiLRP uses **the ViT port's rules unchanged**: no new rule. A forward-equivalence check runs before every evaluation (patched vs original output: max change 1e-5).

**What is explained:** zero-shot, with one fixed prompt pair per dataset, written down before any result:
- Kvasir: "an endoscopic image of a colon polyp" vs "an endoscopic image of normal colon mucosa"
- ISIC: "a dermoscopic image of a skin lesion" vs "a dermoscopic image of normal skin"
- The scalar is cos(image, target prompt) − cos(image, background prompt), the two-class version of the centred target. A second run explains cos(image, target prompt) alone, as in the paper's CLIP section.
- SRG uses the zero-shot probability of the target prompt.

**Data (all images, expert pixel masks), on ada local disk `/tmp/hilrp-e21283/medical`:**
- Kvasir-SEG: 1,000 colonoscopy images with polyp masks (the official Simula site; ada can't reach it, so it went through the laptop).
- ISIC 2018 Task 1 test set: 1,000 dermoscopy images with lesion masks (the official ISIC archive).

**Methods:** HiLRP, Grad-CAM, Input × Gradient, Integrated Gradients, plus the model-free centre / random / edges maps. Code: `scripts/eval/medical_eval.py` (reuses the main evaluation's metric code).

**First look (20-image smoke test, Kvasir; not a result):** BiomedCLIP picks the polyp prompt on 18 of 20 images. **Grad-CAM localizes better than HiLRP here** (RMA − area 0.43 vs 0.13, pointing 0.85 vs 0.50); SRG is close (0.20 vs 0.18). Polyps are large and fill the frame centre, which suits a coarse blob (the same as large objects in ImageNet-S). The centre-Gaussian control will show how much of that is just position. Full results on 1,000 images per set are coming tonight.

**Kvasir-SEG, all 1,000 images (partial: IG, HiLRP and the cosine-target runs still going, as of 17:00 UTC).** Zero-shot accuracy: BiomedCLIP picks the polyp prompt on 88.4% of images.

| Method | Pointing | Pointing ±15px | RMA − area | RRA | SRG |
|---|---|---|---|---|---|
| Grad-CAM | **0.850** | **0.924** | **0.457** | **0.650** | **0.223** |
| Input × Gradient | 0.591 | 0.742 | 0.132 | 0.284 | 0.194 |
| Centre Gaussian (no model) | 0.477 | 0.664 | 0.093 | 0.378 | 0.099 |
| Edges (no model) | 0.041 | 0.125 | 0.036 | 0.226 | 0.059 |
| Random | 0.164 | 0.283 | 0.000 | 0.154 | 0.011 |
| Integrated Gradients | 0.668 | 0.809 | 0.162 | 0.311 | **0.261** |
| HiLRP (CP-LRP, γ 0.25) | 0.374 | 0.553 | 0.133 | 0.369 | 0.229 |

**Kvasir final (2026-11-29):**
- Grad-CAM is best on localization.
- Integrated Gradients is best on SRG.
- HiLRP's SRG (0.229) is just above Grad-CAM's (0.223), but its localization is second-tier.
- This is reported in one sentence as the large-single-lesion case. The medical headline moves to chest X-rays.

*Update, 17:20 UTC:* Integrated Gradients finished: pointing 0.668, RMA − area 0.162, RRA 0.311, **SRG 0.261 (the best SRG so far)**. HiLRP (CP-LRP, γ = 0.25) is running on all 1,000.

**What the maps look like** (8 images, evenly spaced through the file list, picked before looking):

![Kvasir grid](revision_figures/medical_kvasir_grid.png)

How to read it: green or white outline = the expert polyp mask; red = relevance for "polyp"; each panel title gives RMA − area and whether the brightest point is inside the mask (a red title means a miss).
- **Grad-CAM** paints one smooth blob over the polyp. The polyps are large, so a blob earns a lot of mass inside the mask.
- **HiLRP, Input × Gradient and IG** give sharp pixel-level maps. Some relevance sits on specular highlights (the white reflections) and on the polyp rim, and the single brightest pixel often lands just outside the mask, so strict pointing misses even when most relevance is inside.
- Row 4 (small polyp at the image edge) is the one case where HiLRP's peak hits and Grad-CAM's misses.
- I found no code bug: same scoring code as the main paper, negatives clipped, forward pass unchanged (1e-5).

**Making HiLRP as strong as it can be, honestly:** the HiLRP setting is chosen on a **medical dev split** (every 9th image, 112 Kvasir / 112 ISIC), from a fixed candidate list: {CP-LRP, AttnLRP attention} × {γ 0.25, 0.1} × {contrast, cosine target}, by the paper's rule (SRG first). The winner is then reported on the other 888 images next to every baseline on those same images. I don't tune on the test images. Running now on ada (`med_dev.sh`). First dev cell: CP-LRP, γ 0.25, contrast → SRG 0.227 on the dev images.

So far, Grad-CAM is far ahead of everything on Kvasir, and well above the centre control, so it isn't only exploiting position. If the smoke test holds, HiLRP will land between Input × Gradient and Grad-CAM. That is a real, unfavourable domain result. The likely reason is that polyps are single large blobs, the regime where Grad-CAM already wins on ImageNet-S's large objects.

---

## 7. Decisions

**2026-11-28, evening: you said "use what you recommend". What is now in force:**

| # | Decision | Taken | Evidence / status |
|---|---|---|---|
| 1 | Default γ = 0.1 | **Yes** | Dev split, paired bootstrap: SRG is higher on all 7 backbones, and no interval crosses 0 (Swin +0.006, PVT +0.018, MaxViT +0.006, EffViT +0.007, MobileViT-v1 +0.010, MobileViT-v2 +0.011, ViT +0.008). γ = 0.25 becomes an ablation row. Full-set γ = 0.1 runs: COCO done; ImageNet-S and VOC running. |
| 2 | Headline metrics: SRG and RMA − area; pointing, RRA, top-1% precision and halo as secondary | **Yes** | Applies to every new table. |
| 4 | Detection (YOLOS-S, COCO) | **Yes, after the R1 tables** | Queued behind the fill pool. |
| 5 | EfficientViT/MobileViT conservation: research a "middle rule" first (b), fall back to honest reporting (a) | **Yes** | Starts after the fill pool. The abstract and contribution 3 must not keep "conservation-valid on all five" either way. |
| 6 | Video transformers after R1 | **Yes** | TimeSformer and VideoMAE on Kinetics-400 first. |
| 7 | Exclude void pixels when scoring Cityscapes/ADE20K, for every method | **Yes** | To implement in `seg_eval.py`, then re-score. |
| 8 (new) | **Attention rule per family, by the stated dev rule (SRG first, ties to conservation)** | **Yes** | Dev, paired: CP-LRP is significantly better on SRG for Swin (+0.008), PVT (+0.004) and MaxViT (+0.002). AttnLRP's rule is significantly better for EfficientViT (+0.006), MobileViT-v1 (+0.005) and ViT (+0.005). MobileViT-v2 is identical (its attention isn't softmax). So: **CP-LRP for Swin, PVT, MaxViT and MobileViT-v2; AttnLRP attention for EfficientViT, MobileViT-v1 and ViT.** These differences were measured at γ = 0.25. **Confirmed at γ = 0.1 (2026-11-29):**
- EfficientViT: AttnLRP attention still wins SRG (+0.009 [0.006, 0.013]). Final setting: AttnLRP attention + γ 0.1.
- MobileViT-v1: AttnLRP attention still wins (+0.008 [0.005, 0.011]). Final setting: AttnLRP attention + γ 0.1.
- **ViT: now a tie** (−0.0005 [−0.003, +0.002]), so the tie-break (conservation, 0.49 vs 0.11) keeps **CP-LRP**.
- MobileViT-v2: identical; CP-LRP.
- **Final:** CP-LRP for Swin, PVT, MaxViT, ViT and MobileViT-v2; AttnLRP attention for EfficientViT and MobileViT-v1; γ = 0.1 everywhere. Full-set runs of the two switched families are queued at the top of the pool.
- Paper framing: the rule is chosen per family by a stated test, and the ablation table shows both. |

The original questions, kept for the record:

1. **Default γ:** switch to γ = 0.1, chosen on the dev split by the stated rule? I recommend yes. All final tables would use it, and γ = 0.25 would become an ablation row.
2. **Headline metrics:** RMA − area and SRG, plus top-1% precision and halo, with pointing as secondary? I recommend yes.
3. ~~**Medical and plant data:** skip?~~ **Decided 2026-11-28:** medical via BiomedCLIP zero-shot (section 6.5). Plant data still has no official checkpoint.
4. **Detection:** start with YOLOS-S (official, COCO)? I recommend yes, after R1.1–R1.4 are drafted.
5. **EfficientViT and MobileViT after the in-place fix.** Options:
   - **(a) Report honestly:** the published identity rule gives better maps but a pixel sum of ~0 on BatchNorm-folded conv backbones; Table 3's EfficientViT row and the "conservation-valid on all five" claim are corrected.
   - **(b) Research a middle rule first** (bias share redistributed in proportion to contribution magnitude, chosen on the dev split), aiming for both a sharp map and a bounded sum.

   I recommend (b), with (a) as the fallback. Either way, the buggy numbers cannot stay in the paper.
6. **Video transformers** (section 6.4): start after the Reviewer 1 tables are filled? I recommend yes, with TimeSformer and VideoMAE on Kinetics-400 first.
7. **Cityscapes/ADE20K scoring:** exclude void (unlabelled) pixels when scoring, for every method, and re-run? I recommend yes; it removes Grad-CAM's border-artefact zero and is the standard convention.

---

## 8. What is running now

| Where | Job | Status |
|---|---|---|
| ampere GPU0 | HiLRP on full ImageNet-S, default and γ=0.1, 3 parts. Swin, PVT, EfficientViT done; MaxViT running; ViT next | Running (updated 20:15) |
| ampere GPU1 | Baselines on full ImageNet-S (EfficientViT Grad-CAM running; then MaxViT, ViT); dev queue (MobileViT-v2 baselines) | Running |
| ada GPU0 + GPU1 | Component ablation on full ImageNet-S: A0 naive AttnLRP, A1 no guard, A2 LRP-0, A3 AttnLRP attention; Swin, PVT, EfficientViT; 2 parts | Started 21:02 |
| ada GPU2 | Component ablation on COCO val (4 backbones); medical queue (Kvasir-SEG, then ISIC 2018; all methods) | Started 20:28 / 21:05 |
| laptop → ada | VOC cache (retrying after a failed stream); then HiLRP on VOC | Copying |
| turing | COCO baselines; ObjectNet download | Running |
| done today | ADE20K and Cityscapes (HiLRP + Grad-CAM); COCO val HiLRP, 5 backbones; full ImageNet-S Swin and PVT, all methods | |

## 9. Next steps, in order

1. ~~Fix the ViT Grad-CAM baseline~~, ~~negative segmentation SRG~~, ~~MobileViT-v1 support~~, ~~aggregation script~~, ~~paper text for R1 (marked up)~~: done.
2. Fill the paper's [TBD]s as runs finish: MaxViT/EfficientViT rows, ablation (A0–A3), VOC and ObjectNet rows, corrected Tables 5–7.
3. Conservation-trace figure (R1.3) and a rule-based worst-cases figure (R1.2).
4. Re-run the struck Table 5–7 cells (the 100-image benchmark grid, the n = 100 conservation table, Shapley) with the fixed code.
5. Void-excluded segmentation scoring (decision 7).
6. Video transformers (decision 6), then detection (YOLOS-S).

## 10. Where the code is (all uncommitted; you commit)

- **New files:**
  - `hilrp/variants.py` (ablation switches)
  - `hilrp/segformer_lxt.py`
  - `hilrp/tests_backend/test_variants.py`
  - `scripts/eval/scene_eval.py`, `scene_queue.sh` and `seg_eval.py`
  - `scripts/data/cache_voc.py` and `make_scale_sweep.py`
- **Edited:**
  - `hilrp/maxvit_lxt.py` (the bug fix)
  - `hilrp/pvt_lxt.py` and `efficientvit_lxt.py` (attention switch)
  - `hilrp/tests_backend/test_ports.py`
  - the cachers for ImageNet-S, COCO and ObjectNet
- **Results:** on the servers in `~/hilrp-revision/results/{scene,dev,seg}`. I'll pull them locally once the aggregation script exists.
