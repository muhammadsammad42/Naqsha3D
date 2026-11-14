# Naqsha3D — Results Report

Muhammad Abdullah Javed (23I-3010), Muhammad Sammad Israr (23I-3042) · Generative AI project · November 2026

All numbers below were produced by the code in this repository; raw metric files are in `results/`.
Training ran on Kaggle (2× Tesla T4, mixed precision). Inference and the web app run on a laptop CPU.

## 1. What was built

| Component | Status | Notes |
|---|---|---|
| Synthetic sketch generator | done | CubiCasa5K plans re-rendered as hand sketches: jittered / overshooting / broken strokes, poche hatching, single-line walls, sloppy door arcs, handwritten labels and dimensions, furniture doodles, graph paper, pencil or pen ink, lighting gradients, perspective warp, blur, JPEG noise. 6 variants per training plan (25,200 sketches). |
| M1 Sketch2Plan (pix2pix cGAN) | done | 30.6 M G + 2.8 M D, 512 px |
| M2 PlanParser (multi-task U-Net) | done | 24.5 M, rooms/walls + openings + junction heatmap |
| Pipeline fine-tuning of M2 | done | M2 adapted to M1 output and to raw sketches (fair ablation) |
| Vectoriser → editable plan graph | done | Manhattan snapping to the dominant angle (v1, as proposed) plus diagonal walls, doorway-gap detection |
| 3D builder (Three.js) | done | Walls cut around doors/windows, glass, door leaves, per-room floor and wall finishes, labels, orbit / top / first-person walk |
| M3 LayoutFormer | done | 20.2 M, trained on ProcTHOR-10K (3D-FRONT access was not granted; the proposal's fallback was used) |
| M4 EditAgent | done | Qwen2.5-Instruct with function calling over 12 edit operations; rule-based fallback |
| M5 textures | done | SD-Turbo with circular padding → 22 seamless materials |
| Web app | done | Upload / camera, marla plot presets, one-tap room-type correction, English/Urdu edits, undo, share link, GLB/OBJ/PDF/JSON export |
| Paired real sketches, local Pakistani test set, user study | **not done** | Needs the team's hand-drawn sketches and participants (see §7) |
| Conditional-diffusion variant of M1 | done (§9.3) | 43.7 M pixel DDPM at 256 px; worse than pix2pix at equal budget |

## 2. M1 Sketch2Plan

pix2pix with a U-Net generator (8 down-samplings, ngf 48) and a 70×70 PatchGAN, LSGAN loss + 100 × L1 where dark (wall)
pixels get 5× weight. Trained 26 of a planned 30 epochs (~5 h); the Kaggle session was then killed (out of host memory),
the checkpoint from epoch 24 is used. Test set: 400 CubiCasa test plans, one fixed synthetic sketch each.

| | SSIM ↑ | FID ↓ |
|---|---|---|
| raw sketch vs ground-truth clean plan | 0.710 | 125.4 |
| M1 output vs ground-truth clean plan | **0.821** | 152.3 |

M1 straightens walls and removes handwriting, dimensions, grid paper and doodles (see `results/eval/eval/e2e_samples.jpg`).
FID got *worse*: M1 draws doors as plain gaps instead of door-swing symbols and leaves faint grey artefacts, so its
Inception statistics differ from the crisp renders; FID on 400 single-channel plan images is also a noisy measure. The
discriminator loss went close to 0 after a few epochs, i.e. the generator was mostly driven by the L1 term.

## 3. M2 PlanParser

ResNet-34 (ImageNet) U-Net, heads for 12 room/wall classes, 3 opening classes and a junction heatmap; CE + Dice + weighted
MSE; 40 epochs on a 50:50 mix of CubiCasa images and clean renders. Test split (400 plans), horizontal-flip TTA:

| Input | Wall IoU | Room mIoU | Door F1 | Window F1 |
|---|---|---|---|---|
| CubiCasa5K test images | **0.787** | 0.651 | 0.870 | 0.835 |
| Clean renders | 0.995 | 0.545 | 0.988 | 0.967 |

Target was wall IoU ≥ 0.80 on the CubiCasa test split: **missed by 0.013**. Door/window F1 is instance-level (connected
components, IoU ≥ 0.3).

## 4. Key design experiment: is M1 justified?

All rows: the same 400 fixed test sketches, metrics against ground-truth labels.

| Pipeline | Wall IoU | Room mIoU | Door F1 | Window F1 | Rooms exact / ±1 |
|---|---|---|---|---|---|
| sketch → M2 (as trained) | 0.568 | 0.195 | 0.586 | 0.317 | 12.0% / 37.5% |
| sketch → M1 → M2 (as trained) | 0.584 | 0.217 | 0.153 | 0.274 | 8.5% / 29.2% |
| sketch → M2 fine-tuned on sketches | 0.620 | 0.482 | 0.671 | **0.628** | **17.0%** / 43.0% |
| sketch → M1 → M2 fine-tuned on M1 output | **0.636** | **0.485** | 0.643 | 0.525 | 14.7% / 41.7% |
| hybrid: walls from M1 branch, rooms + openings from both | **0.636** | 0.481 | **0.675** | 0.608 | 14.7% / **44.8%** |

The fine-tuning rows use the same budget (10 epochs from the M2 checkpoint, 50% sketch or M1-output inputs).

Findings:
* Without adaptation, M1 helps walls slightly but destroys door detection, because M2 never saw door *gaps*.
* With equal fine-tuning budgets, M1 gives **+1.6 points wall IoU**, equal room mIoU, and lower window F1. The benefit
  of the GAN cleanup is real but small on synthetic sketches. It may matter more on real, messier sketches, which we
  could not test (§7).
* Pipeline fine-tuning is what makes sketches usable: room mIoU rises from ~0.2 to ~0.48.
* The app uses the hybrid pipeline (`weights/m2_planparser_ft_*.pt`).

**Room count.** Exact room-count accuracy is 15–17% (±1: ~45%); the parser *under*-counts (9.2 predicted vs 10.8 rooms
on average) because thin interior walls lost by M1/M2 merge neighbouring rooms. The proposal's target (≥ 70% exact on
real sketches) is **not met**, and the ground-truth count includes small closets that are hard to recover.

**Time.** Sketch → plan graph takes 0.22 s on a T4. On a 6-core laptop CPU, the house appears in ≈3 s
(M1 0.3 s, M2 ×2 2.5 s, vectorisation 0.4 s); M3 furnishing then adds ≈11–14 s in the background. Total ≈ 15 s, within
the 60 s target.

## 5. M3 LayoutFormer

Autoregressive decoder (8 layers, d=384), each object = 6 tokens (category, x, y, w, d, angle), cross-attention to 65
memory tokens (64 from a CNN over a 64×64 room raster of floor/doors/windows + 1 room-type token). Trained on 37,788
furnished ProcTHOR-10K rooms (Bedroom / LivingRoom / Kitchen / Bathroom, 32 categories) with dihedral augmentation.
Validation loss was lowest after ~10 epochs (overfitting afterwards); the best checkpoint is used. 600 test rooms:

| | Objects/room | Out-of-room | Objects colliding | Category KL ↓ | FID (top-down) ↓ |
|---|---|---|---|---|---|
| real ProcTHOR layouts | 5.32 | 0.0% | 22.1%* | – | 6.04 (real half vs half) |
| M3, unconstrained | 5.34 | 8.7% | 31.4% | 0.137 | 5.30 |
| M3 + rule constraints (used in app) | 4.30 | **0.0%** | **0.0%** | 0.254 | **4.72** |

\*Real layouts "collide" because chairs are tucked under tables. Rule constraints = re-sample an object that leaves the
room, overlaps another object or blocks a door. FID below the real-vs-real reference means the generated top-down
renders are statistically as close to the real set as two halves of the real set are to each other (with only 600 rooms
this is a coarse measure). A user-preference study was not run.

## 6. M4 EditAgent and M5 textures

300 commands (100 English, 100 Roman Urdu, 100 Urdu script) generated from templates over a fixed 10-marla house,
each with a gold JSON operation. Exact match after canonicalisation (numbers within 6%).

| Agent | All | English | Roman Urdu | Urdu | s / command (T4) |
|---|---|---|---|---|---|
| rule parser (baseline) | **85.0%** | 90% | 78% | 87% | <0.01 |
| Qwen2.5-1.5B, rooms by id (v1) | 16.3% | 28% | 12% | 9% | 1.0 |
| Qwen2.5-3B, v1 | 56.7% | 71% | 54% | 45% | 1.9 |
| Qwen2.5-7B, v1 | 61.7% | 75% | 71% | 39% | 4.2 |
| Qwen2.5-3B, rooms by name (v2) | 59.7% | 76% | 56% | 47% | 2.1 |
| Qwen2.5-7B, v2 | 72.3% | 89% | 78% | 50% | 4.4 |

Caveats: (1) the rule parser shares vocabulary with the command templates, so this test favours it; (2) v2 was designed
after reading v1's errors on this same set (57% of 7B's v1 errors were confusing room ids such as r4/r7), so v2's numbers
are optimistic. The LLM is weakest on Urdu script. In the app the rule parser runs by default, and an LLM can be enabled
(`NAQSHA_AGENT=auto`); a 7B model is too slow for a CPU laptop.

M5: SD-Turbo, 2 steps, 512 px, circular padding in every convolution → 22 seamless floor/wall textures in ~30 s on a T4.

## 7. Not done / honest limitations

* **Real sketches.** All sketch metrics are on *synthetic* sketches. The ~100 paired hand sketches, the 50–100 local
  Pakistani plans and the 10-person user study in the proposal require the team. `naqsha3d/evaluate.py` contains the
  metric code to reuse once those sketches exist.
* Targets: wall IoU 0.7996 at 768 px vs ≥ 0.80 (reached to 3 decimals, 0.0004 short; 0.787 when scored at 512 px);
  room count 15.8% exact / 50% within ±1 vs 70% (missed); time < 60 s (met).
* M1 training was cut at epoch 26/30. The diffusion variant got only 4 GPU-hours (10k steps) and is under-trained.
* Room types are only CubiCasa classes (no "drawing room", "car porch", "servant quarter" from the model); the Pakistani
  types exist in the app as one-tap corrections and edit-agent targets.
* Vectorisation v1 is Manhattan-first; curved walls are not supported.
* CubiCasa5K (CC BY-NC-SA) and SD-Turbo (non-commercial licence) limit this to a research prototype, as the proposal states.

## 8. Compute

Kaggle GPU time ≈ 34 h over two weekly quotas (prep jobs are CPU-only): M2 4.8 h, M1 5.2 h, M3 3.4 h, M4+M5 1.5 h,
M4 v2 0.6 h, fine-tuning 3.0 h, evaluations 1 h, room-count job 2.5 h, M2 at 768 px 4.6 h, diffusion 4.4 h.

## 9. Improvement round

### 9.1 Room count: recall-oriented walls + vectoriser tuned on validation
The M1-branch parser was fine-tuned 8 more epochs with class-weighted CE (wall × 3) plus a Tversky loss (β = 0.7, so a
missed wall pixel costs more than an extra one). Then 48 settings were searched **on 250 validation plans**: wall
probability threshold {0.5, 0.4, 0.3, 0.2} × door-gap size {auto, 28, 48 px} × minimum room size {60, 120 px} × parser
{before, after}. The best setting (recall parser, threshold 0.2, auto gap, min 120 px) was scored once on test:

| Test (400 sketches, hybrid pipeline) | Exact count | Within ±1 | MAE | Mean rooms (GT 10.8) | Wall IoU |
|---|---|---|---|---|---|
| before | 13.5% | 40.5% | 2.33 | 8.7 | 0.636 |
| after | **15.8%** | **50.2%** | **1.80** | 10.2 | 0.599 |

Fewer rooms are merged, at the cost of thicker predicted walls (lower pixel IoU). The app uses these settings to build
the room structure. The 70% target is still far away: the remaining errors are mostly small closets and corridors.

### 9.2 M2 at 768 px
A 768 px export of CubiCasa5K was made and M2 continued training from the 512 px checkpoint for 16 epochs (lr 3e-4).

| Test (400 CubiCasa images) | Wall IoU | Room mIoU | Door F1 | Window F1 |
|---|---|---|---|---|
| M2 512 px (§3) | 0.787 | 0.651 | 0.870 | 0.835 |
| M2 768 px, scored at 768 px | **0.7996** | 0.656 | 0.886 | 0.844 |
| M2 768 px, scored at 512 px (same labels as row 1) | 0.787 | **0.661** | **0.893** | **0.862** |

At its native resolution the 768 px model meets the 0.80 target to three decimals (0.7996, strictly 0.0004 below).
Scored on the same 512 px labels as before, wall IoU is unchanged but rooms, doors and windows improve, so the gain is
real but the higher wall number partly reflects the finer label grid. The app uses this model for clean CAD plans
(M1 switched off).

### 9.3 M1 conditional-diffusion variant
Sketch-conditioned pixel-space DDPM (diffusers UNet2DModel, 43.7 M, cosine schedule, ε-prediction, EMA, sketch
concatenated as 3 extra input channels), trained 4 h on one T4 (10,159 steps at batch 12 ≈ 29 epochs) at 256 px and
sampled with DDIM (25 steps). Compared with pix2pix on the 400 test sketches, everything at 256 px:

| | SSIM ↑ | FID ↓ | s / image (T4) | M2 wall IoU | M2 room mIoU | M2 door F1 |
|---|---|---|---|---|---|---|
| raw sketch | 0.691 | 121.1 | – | – | – | – |
| **pix2pix (M1)** | **0.804** | **119.8** | **0.005** | **0.587** | **0.213** | 0.192 |
| diffusion | 0.377 | 129.2 | 0.867 | 0.414 | 0.098 | **0.287** |

With the same order of compute, the GAN is much better and about 170× faster. The diffusion samples
(`results/diff/diff/m1_diffusion_samples.jpg`) have grey backgrounds and hallucinated wall fragments, the usual sign
of an under-trained pixel diffusion model; it does draw door symbols more often (higher door F1). This supports the
proposal's choice of a conditional GAN for M1 under a student GPU budget.

*Note: two of these jobs first failed on a teammate's Kaggle account because that account has no GPU access
(Kaggle requires phone verification); they were re-run on the main account after the weekly quota reset.*
