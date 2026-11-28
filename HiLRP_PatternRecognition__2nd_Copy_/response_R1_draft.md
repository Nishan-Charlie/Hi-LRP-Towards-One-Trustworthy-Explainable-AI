# Response to Reviewer 1: DRAFT (PR-D-26-13952)

Status: working draft. The manuscript changes are marked in `main.tex` (blue = new for Reviewer 1, red struck-through = removed, [R1.x] tags; compiled: `build/main.pdf`). Numbers marked **[TBD]** come from runs still in progress; numbers marked *(prelim.)* are from the development split or small checks and will be replaced by the full test-set values. Nothing here is final wording.

---

We thank the reviewer for four precise and constructive comments. Each led to new experiments. Two of them also led us to find and correct implementation errors in our own pipeline, which we report openly below.

## R1.1: Novelty with respect to AttnLRP and CP-LRP

> *"…explicitly distinguish their contributions from these existing approaches, particularly regarding the CP-LRP strategy…"*

**Response.** We agree that the rules for softmax attention, normalization and bilinear products are not ours, and the revised manuscript says so directly.
- **CP-LRP** (Ali et al., 2022) introduced detaching the attention weights so that relevance flows through the value path.
- **AttnLRP** (Achtibat et al., 2024) introduced the softmax and bilinear rules.
- We adopt **both**.

Our contribution is what is needed to apply them **correctly on hierarchical and hybrid backbones**, where a direct application fails silently. The new Table [X] compares each component with the prior work it builds on:

| Component | Prior work | What HiLRP adds |
|---|---|---|
| Softmax attention | CP-LRP / AttnLRP (adopted) | Per-family ports of the same rule to windowed (Swin), spatial-reduction (PVT-v2), multi-axis (MaxViT), linear (EfficientViT) and separable (MobileViT) attention, each with a forward-equivalence test |
| Resolution reduction (patch merging, strided and spatial-reduction convolutions) | Not addressed for transformers | Typed as a primitive and shown to be the γ rule applied to a linear map. This is a **unification, not a new rule**, but it is the missing piece: without it the naive extension zeroes or inflates relevance (Table 3) |
| Normalization and gating | AttnLRP identity rule for `nn.LayerNorm` | A **guard with an audit**: the rule must reach every normalization and activation class the model actually executes, including library subclasses (timm's `LayerNorm2d`, `GroupNorm1`, `GELUTanh`, in-place activations) and squeeze-excitation gates |
| Four-primitive typing | None | Every operation in the supported families is typed as one of four primitives, and closure under composition (Prop. [Y]) makes a new family an engineering task |

**Why the guard is a contribution, not bookkeeping.** We give two concrete cases, both now covered by automated tests.
1. **PVT-v2:** on the timm models, leaving the library's own normalization subclasses on the plain gradient drives the relevance sums to −0.0002, 0.004 and 0.006 at the three earliest captures, instead of 1.000. The maps still look plausible.
2. **In-place activations:** during the revision, the same audit found that activations built in place (`SiLU(inplace=True)`, `Hardswish(inplace=True)`) silently disable the identity rule of the reference LXT implementation, because the input is overwritten before the rule reads it. This affected EfficientViT and MobileViT. We fixed it, and the fix is covered by a regression test (Sec. [Z]).

Generic recipes fail in exactly this way: silently. The audit turns "the rule is applied everywhere" from an assumption into something checked.

**Theoretical clarification.** We state plainly that the conservation guarantee is at the token level, through the proven operations. At the pixels it is a measured quantity. The revised Section [Lim] reports, for every backbone, the share of the logit absorbed by biases as an explicit term of a complete decomposition (logit = Σ pixel relevance + bias share).

## R1.2: Scene diversity, complex backgrounds, multiple objects, object scale and location

**Response.** We extended the evaluation from the ImageNet-S/VOC subsets to the following sets, **each used in full**:

| Set | Images | Purpose |
|---|---|---|
| ImageNet-S validation | 12,352 | Pixel masks, all classes |
| PASCAL VOC 2007 test | 4,497 | Multiple objects (854 with 2+ classes) |
| COCO val2017 | 3,679 | Clutter, small objects |
| COCO train2017 | 86,571 | Large multi-object set; never seen by the ImageNet models **[TBD: cached, not yet evaluated; keep or drop]** |
| ObjectNet | 18,574 | Unusual viewpoints, backgrounds and rotations **[TBD: evaluation pending]** |
| ADE20K | 2,000 | Semantic segmentation (SegFormer-B2), beyond classification |
| Cityscapes | 500 | Street scenes with many small classes (SegFormer-B2) |

Model accuracy is reported for every set (Table [A]).

**Object scale and location** are analysed in two ways:
1. **Stratification** of every real set by object area, centroid offset and number of instances.
2. **A controlled scale sweep:** the same object, cut out with its mask, pasted at 100% down to 10% of the frame at a fixed position.

**Main finding** *(prelim., dev split, Swin-B)*: HiLRP's advantage grows as the object shrinks. On objects covering under 5% of the image, HiLRP points correctly 0.66 of the time vs Grad-CAM's 0.41, and RMA − area is 0.142 vs 0.046. On objects covering more than half the image, Grad-CAM is ahead. Grad-CAM's map is an upsampled 7×7 grid on Swin-B (one cell per 32×32 px), so it cannot localize evidence smaller than one cell.
- In the scale sweep at 25% size, Grad-CAM's pointing falls to 0.47 while HiLRP's stays at 0.88 (Swin-B).
- On EfficientViT-B2, Grad-CAM fails at every scale.

We also report this sweep's confound: the blurred background makes an edge detector competitive. That is why the stratified real data, not the sweep, is the main evidence.

**Metrics.** We added sanity maps that ignore the model (random noise, a centre Gaussian, Sobel edges). They show that the Pointing Game is permissive on these sets: with the standard 15-px tolerance, the centre Gaussian scores 0.84 on ImageNet-S. We therefore lead with area-corrected Relevance Mass Accuracy (RMA − area; Arras et al., 2022) and Symmetric Relevance Gain (SRG; Blücher et al., 2024), on which random maps score zero. Pointing is kept for continuity.

**Full test sets** (new Table [8]; every image; paired bootstrap 95% intervals and Wilcoxon tests):

| Set | Backbone | SRG HiLRP / Grad-CAM | RMA − area HiLRP / Grad-CAM | Pointing HiLRP / Grad-CAM |
|---|---|---|---|---|
| ImageNet-S (12,352) | Swin-B | **0.321** / 0.250 | **0.207** / 0.189 | 0.815 / 0.819 |
| | PVT-v2-b2 | **0.293** / 0.202 | **0.269** / 0.114 | **0.851** / 0.553 |
| COCO val (3,679) | Swin-B | **0.185** / 0.167 | 0.142 / 0.141 | 0.637 / **0.681** |
| | PVT-v2-b2 | **0.168** / 0.136 | **0.192** / 0.088 | **0.676** / 0.454 |
| | EfficientViT-B2 | **0.336** / 0.208 | **0.242** / 0.107 | **0.674** / 0.462 |
| | MaxViT-S | 0.172 / **0.188** | 0.183 / **0.242** | 0.574 / **0.684** |

**[TBD: EfficientViT-B2 and MaxViT-S on ImageNet-S; VOC; ObjectNet.]**

We report the COCO result as it is: HiLRP's lead narrows on COCO and reverses on MaxViT-S. The stratification shows why: the advantage is concentrated on small objects, and on COCO MaxViT-S HiLRP is still ahead on objects under 5% of the image (pointing 0.46 vs 0.43). On multi-object scenes, HiLRP's maximum lands on a co-occurring annotated object more often than Grad-CAM's (Swin-B, correctly classified images: 0.16 vs 0.06). We say plainly in the paper that our data cannot tell whether this is the model using context or a localization error.

**Faithfulness on the development split** *(n = 1,019, paired bootstrap; used only to choose settings)*: HiLRP's SRG exceeds Grad-CAM's on all five backbones.

| Backbone | SRG difference (HiLRP − Grad-CAM) | 95% CI |
|---|---|---|
| Swin-B | +0.077 | [+0.071, +0.083] |
| PVT-v2-b2 | +0.108 | [+0.101, +0.114] |
| EfficientViT-B2 | +0.313 | [+0.282, +0.342] |
| MaxViT-S | +0.054 | [+0.048, +0.061] |

**Beyond classification.** With the official SegFormer-B2 checkpoints, every class present in each image is explained (full sets):

| Set | SRG HiLRP / Seg-Grad-CAM | RMA − area | RRA |
|---|---|---|---|
| ADE20K (2,000 images, 5,795 class regions) | **0.445** / 0.218 | **0.299** / 0.106 | **0.516** / 0.306 |
| Cityscapes (500 street scenes, 5,297 class regions) | **0.585** / 0.487 | **0.371** / 0.214 | **0.471** / 0.338 |

- This required explaining the **centred** logit z_c − mean_k z_k (applied to every method). Every SegFormer logit on ADE20K is negative, and the generalized γ rule follows the output's sign, so the raw logit gives a sign-inverted map (SRG −0.43).
- We report this as a practical finding for applying LRP to dense prediction.
- Seg-Grad-CAM's pointing on Cityscapes is 0.000 because its maximum sits on a border token that Cityscapes labels void; **[TBD: void-excluded pointing for both methods]**.

**Qualitative analysis and failure cases.** The new Fig. [4] shows rows chosen by a fixed rule and seed, not by hand: (a) COCO multi-object scenes with Swin-B, (b) COCO objects under 5% of the image with EfficientViT-B2. Failure cases appear as they fall: HiLRP misses the mobile phone in (a) and the dining table, bananas, Windsor tie and teddy bear in (b), where Grad-CAM hits the teddy bear.

![Fig. 4a](revision_figures/coco_multi_swin.png)
![Fig. 4b](revision_figures/coco_small_efficientvit.png)

**[TBD: a worst-cases panel chosen by rule (lowest RMA − area per backbone), and a Cityscapes panel.]**

**Correct vs misclassified** (also R1.4): both methods' SRG collapses on misclassified images (ImageNet-S, Swin-B: HiLRP 0.363 → 0.059, Grad-CAM 0.279 → 0.069), so HiLRP's advantage comes from correctly classified images.

## R1.3: Component ablation; layer-wise conservation

**Response.** We ablate each component separately, on every backbone and on the full test sets. Each row removes one HiLRP component and replaces it with what a generic recipe would do:

| Row | Configuration |
|---|---|
| A0 | Naive AttnLRP |
| A1 | HiLRP without the normalization/gating guard (library subclasses on the plain gradient) |
| A2 | HiLRP with LRP-0 on the resolution-reduction layers instead of γ |
| A3 | HiLRP with AttnLRP's attention rules instead of CP-LRP, inside our ports |
| A4 | Full HiLRP |

Each row reports conservation, localization (RMA − area, pointing) and faithfulness (SRG). **[TBD: full-test values; dev-split results available.]**

*(prelim., dev split)* Replacing CP-LRP attention with AttnLRP's rules inside our ports improves localization on four backbones but lowers conservation substantially (Swin-B: −0.49 in |conservation − 1|). Removing the guard reproduces the zeroing cliff on PVT-v2.

**Layer-wise conservation.** The new figure [C] plots, per architecture, the relevance sum Σ R / logit at every stage for naive AttnLRP and HiLRP. It shows where relevance is lost or inflated:
- PVT-v2 loses relevance at its normalization subclasses (measured).
- Naive AttnLRP inflates Swin-B's sum 3.08× (Table 3); the stage at which this happens is **[TBD: to be read off the trace]**.
- On BatchNorm-folded convolutional blocks, the bias share is absorbed (measured).

**[TBD: figure.]**

## R1.4: Dataset selection, sampling, statistics

**Response.**
- **No sampling.** Every evaluation set is used in full, and all images are included whether the model classifies them correctly or not.
- **Correct vs misclassified.** The revised tables report results separately for correctly and incorrectly classified images, together with each model's accuracy.
- **Settings chosen on a separate split.** HiLRP's settings (γ, pixel rule) are chosen on a development split, ImageNet-S *train* images (every 9th of 9,163), which is disjoint from every test set, using a selection rule stated in advance: faithfulness first, then conservation.
- **Dataset statistics.** Table [S], computed with the evaluation's own record reader (`scripts/eval/dataset_stats.py`):
  - **Area:** the fraction of the 224×224 input covered by the target object.
  - **Offset:** the distance of the object's centroid from the image centre (0 = centre, 1 = corner).
  - **Classes:** the distinct ImageNet target classes reachable from the annotations.

  | Set | Images | Classes | Labelled classes / image | Images with 2+ classes | Instances / class | Area median (IQR) | Area < 5% | Area < 20% | Centroid offset |
  |---|---|---|---|---|---|---|---|---|---|
  | ImageNet-S val | 12,352 | 919 | 1.00 | 0% | 1.31 | 0.238 (0.107–0.417) | 11.7% | 43.5% | 0.144 |
  | ImageNet-S dev (part 0/9) | 1,019 | 650 | 1.00 | 0% | 1.28 | 0.258 (0.121–0.447) | 9.2% | 39.9% | 0.133 |
  | VOC 2007 test | 4,497 | 236 | 1.23 | 19.0% | 1.76 | 0.258 (0.093–0.518) | 15.6% | 42.4% | 0.210 |
  | COCO val2017 | 3,679 | 301 | 1.71 | 43.2% | 1.98 | **0.083** (0.034–0.208) | **35.4%** | **74.2%** | **0.340** |
  | COCO train2017 | 86,571 | 301 | 1.68 | 43.0% | 1.96 | 0.083 (0.034–0.204) | 35.8% | 74.4% | 0.338 |
  | ObjectNet | 18,574 **[TBD: 10,000 fetched so far]** | 106 | 1.00 | 0% | 1.00 | 0.167 (0.094–0.288) | 6.4% | 58.9% | 0.076 |

  **This confirms the reviewer's concern quantitatively.** ImageNet-S objects are large (median 24% of the image) and central (offset 0.14). COCO's are three times smaller (median 8%; 35% of objects below 5% of the image), off-centre (offset 0.34), and appear in multi-object scenes in 43% of images. COCO is therefore the "more balanced and challenging test set" the reviewer asks for.
- **Balanced, harder test set.** As the reviewer suggested, we go beyond ImageNet-S's large central objects with VOC, COCO and ObjectNet, and we report results stratified by object size and position, so that any effect of dataset composition is visible rather than averaged away.

---

### Corrections made during the revision (to be disclosed in the cover letter)

1. **MaxViT.** timm's own GELU-tanh, GELU and Tanh classes and its squeeze-excitation gates had no rule, so MaxViT's stage-3 relevance sum was 0.80 instead of 1.00. Fixed; Table 3's MaxViT row is re-run.
2. **In-place activations.** Fixed as described in R1.1. The submission's HiLRP entries for EfficientViT-B1/B2 and MobileViT-v2 (benchmark table, conservation table, Shapley table) were produced with this error; they are struck in the marked-up manuscript and replaced by corrected values **[TBD]**.
3. **Grad-CAM baseline on ViT-B in the new evaluation code** (class-token head, blank map). Fixed before any number was reported.
