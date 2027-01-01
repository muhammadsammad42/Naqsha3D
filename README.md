# Naqsha3D — from a hand-drawn floor-plan sketch to a walkable 3D home

Take a photo of a rough floor-plan sketch. Naqsha3D turns it into a clean plan, an editable plan graph and a furnished
3D house that you can orbit, view from the top and walk through. You can then edit the house in plain English,
Roman Urdu or Urdu ("make the kitchen 2 feet bigger", "bedroom ka farsh walnut wood kar do").

The pipeline is made of five generative models. Three of them (M1–M3) were trained from scratch for this project on
public datasets. The whole app runs on a laptop CPU, and a sketch becomes a furnished 3D house in about 15 seconds.

![Naqsha3D web app showing a furnished demo house in 3D](docs/images/app_demo_orbit.png)

## Screenshots

| Sketch photo → 3D house | Furnished by the M3 LayoutFormer |
|---|---|
| ![Sketch converted to a 3D house, with the M1 and M2 intermediate images in the side panel](docs/images/app_sketch_to_3d.png) | ![The same house after M3 placed the furniture](docs/images/app_sketch_furnished.png) |
| **Top view of the plan** | **Editing in English and Roman Urdu (M4)** |
| ![Top-down view of the demo house](docs/images/app_top_view.png) | ![The edit agent resizing the kitchen and changing a floor finish](docs/images/app_edit_agent.png) |

**What each stage produces.** From left to right: the synthetic test sketch, the M1 clean plan, the M2 room and opening
segmentation, the vectorised plan graph, and the parse laid over the input.

![Pipeline stages on three test sketches](docs/images/pipeline_stages.jpg)

## How it works

```mermaid
flowchart LR
    A[Sketch photo] --> B["M1 Sketch2Plan<br/>pix2pix cGAN"]
    B --> C["M2 PlanParser<br/>multi-task U-Net"]
    C --> D["Vectoriser"]
    D --> E[("Plan graph<br/>rooms · walls · doors · windows")]
    E --> F["M3 LayoutFormer<br/>furniture transformer"]
    F --> G["Three.js 3D viewer<br/>orbit · top · walk"]
    H["M5 textures<br/>SD-Turbo, seamless"] --> G
    I["Text command<br/>EN / Roman Urdu / Urdu"] --> J["M4 EditAgent<br/>LLM function calling + rule parser"]
    J -- edit operations --> E
```

| Model | What it is | Params | Training data |
|---|---|---|---|
| **M1 Sketch2Plan** | pix2pix: U-Net generator + 70×70 PatchGAN, LSGAN + ink-weighted L1 | 30.6 M + 2.8 M | CubiCasa5K plans re-drawn as synthetic hand sketches (6 per plan, 25,200 in total) |
| **M2 PlanParser** | ResNet-34 U-Net with three heads: 12 room/wall classes, 3 opening classes, junction heatmap | 24.5 M | CubiCasa5K images + clean renders, then fine-tuned on M1 output and on raw sketches |
| **M3 LayoutFormer** | 8-layer transformer decoder that places furniture, with cross-attention to a CNN encoding of the room | 20.2 M | ProcTHOR-10K (37.8k furnished rooms) |
| **M4 EditAgent** | Qwen2.5-Instruct calling 12 edit tools, with a fast rule-based parser as default and fallback | pretrained | evaluated on 300 English / Roman Urdu / Urdu commands |
| **M5 Textures** | SD-Turbo with circular padding, so the 22 floor and wall materials tile seamlessly | pretrained | — |

All training ran on Kaggle (2× Tesla T4, mixed precision), about 34 GPU-hours in total.

## Results

Main numbers on the held-out test sets. The full tables, ablations and limitations are in [REPORT.md](REPORT.md), and
the raw metric files are in [results/](results/).

| What was measured | Result |
|---|---|
| M1: SSIM against the true clean plan (raw sketch → M1 output) | 0.710 → **0.821** |
| M2 on CubiCasa5K test images (768 px model) | wall IoU **0.7996**, door F1 **0.886**, window F1 **0.844** |
| Full sketch pipeline after fine-tuning (400 synthetic test sketches) | wall IoU 0.64, room mIoU 0.48 (0.20 before fine-tuning) |
| M3 furniture with rule constraints | **0%** objects outside the room, **0%** collisions, top-down FID 4.72 (real vs real: 6.04) |
| M4 edit accuracy, rule parser / Qwen2.5-7B | **85.0%** / 72.3% exact match |
| Sketch → furnished 3D house on a 6-core laptop CPU | about **15 s** (the target was under 60 s) |
| M1 pix2pix compared with a conditional diffusion model | pix2pix scores better and runs about 170× faster at an equal GPU budget |

**Known limitations.** All sketch metrics come from synthetic sketches, so accuracy on real hand drawings has not been
measured. Exact room-count accuracy is low (15.8%, or 50% within ±1 room) because thin interior walls get lost and
neighbouring rooms merge. Curved walls are not supported.

## Run the app

The app runs on a CPU, so no GPU is needed.

**1. Install**

```bash
git clone https://github.com/muhammadsammad42/Naqsha3D.git
cd Naqsha3D
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**2. Download the trained weights** from the [Releases page](https://github.com/muhammadsammad42/Naqsha3D/releases)
into `weights/`, then unzip `textures.zip` there. With the GitHub CLI:

```bash
gh release download weights -R muhammadsammad42/Naqsha3D -D weights
cd weights && unzip textures.zip && cd ..
```

`weights/` should then contain `m1_sketch2plan_G.pt`, `m2_planparser.pt`, `m2_planparser_768.pt`,
`m2_planparser_ft_m1.pt`, `m2_planparser_ft_m1_recall.pt`, `m2_planparser_ft_sketch.pt`, `m3_layoutformer.pt` and a
`textures/` folder.

**3. Start the server** and open <http://localhost:8000>:

```bash
python -m uvicorn server.app:app --port 8000
```

### Using it

* **Generate:** upload a sketch photo or use the camera, choose the plot size (marla presets) or type the overall width
  in feet, and press **Generate 3D home**. You can try it with the sample sketches in [test_sketches/](test_sketches/).
* **Demo house:** loads a ready-made 10-marla house without a sketch.
* **Explore:** orbit, switch to top view, or double-click a room to walk inside (WASD + mouse, Esc to leave).
* **Correct and edit:** fix a room type with one tap, or type a command. Undo is supported.
* **Export:** GLB or OBJ (for Blender, SketchUp or Revit), a PDF plan to scale, the JSON plan graph, or a share link.

By default, edits use the rule parser, which is fast and was the most accurate in testing. Set `NAQSHA_AGENT=auto` to
also load an LLM in the background (`NAQSHA_LLM`, default `Qwen/Qwen2.5-1.5B-Instruct`; use the 7B model on a GPU).
The app falls back to the rule parser whenever the LLM returns nothing usable.

## Reproduce the training

Every training job ran on Kaggle. `kaggle/build.py` packs the `naqsha3d` package into one script and pushes it as a
Kaggle kernel. Set up the [Kaggle API](https://www.kaggle.com/docs/api) first. The builder takes your username from
`KAGGLE_USER` or from `~/.kaggle/kaggle.json`.

```bash
python kaggle/build.py prep --push                                     # CubiCasa5K -> 512 px labels, clean renders, sketches
python kaggle/build.py m2  --gpu --internet --datasets "" --kernels prep --push
python kaggle/build.py m1  --gpu --internet --datasets "" --kernels prep --push
python kaggle/build.py m3  --gpu --internet --datasets "" --push        # ProcTHOR-10K
python kaggle/build.py m45 --gpu --internet --datasets "" --push        # M4 evaluation + M5 textures
python kaggle/build.py ft   --gpu --internet --datasets <you>/naqsha3d-m1-weights --kernels prep,m2 --push
python kaggle/build.py eval --gpu --internet --datasets <you>/naqsha3d-m1-weights --kernels prep,m2 --push
```

For `ft` and `eval`, first upload `m1_sketch2plan_G.pt` as a Kaggle dataset named `naqsha3d-m1-weights`. Kaggle allows
two GPU sessions at a time per account. To pick the GPU type yourself, push a built job with
`kaggle kernels push -p kaggle/build/<job> --accelerator NvidiaTeslaT4`.

## Project layout

```
naqsha3d/        the ML package
  cubicasa.py      CubiCasa5K SVG parsing and label rasters
  render.py        clean plan renders and the synthetic hand-sketch generator
  models.py        M1, M2 and M3 network definitions
  train_m1.py, train_m2.py, train_m3.py, train_m1_diffusion.py, finetune.py
  vectorize.py     segmentation -> plan graph
  plan.py          plan graph, edit operations, furnishing
  agent.py         M4 edit agent (LLM + rule parser)
  pipeline.py      end-to-end inference engine used by the server
  evaluate.py, metrics.py
server/          FastAPI backend and PDF export
web/             Three.js viewer and UI (no build step)
kaggle/          training job scripts and the Kaggle builder
results/         metrics, training logs and sample images from every run
test_sketches/   sample sketches to try in the app
docs/images/     screenshots used in this README
REPORT.md        full results and discussion
```

## Data and licences

CubiCasa5K is licensed CC BY-NC-SA 3.0 IGO and ProcTHOR-10K is Apache-2.0. SD-Turbo is under the Stability AI
non-commercial research licence and Three.js is MIT. Because of the CubiCasa5K and SD-Turbo terms, Naqsha3D is a
non-commercial research prototype. The CubiCasa5K data itself is not included in this repository.

## Author

**Muhammad Sammad Israr** · Generative AI course project, November 2026
