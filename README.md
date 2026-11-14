# Naqsha3D — sketch → walkable 3D home

Generative-AI course project (Muhammad Abdullah Javed 23I-3010, Muhammad Sammad Israr 23I-3042).
Photograph a hand-drawn floor-plan sketch and get a clean plan, an editable plan graph and a furnished 3D
model you can orbit and walk through, then edit it in English, Roman Urdu or Urdu.

```
sketch photo ─► M1 Sketch2Plan (pix2pix cGAN) ─► M2 PlanParser (multi-task U-Net) ─► vectoriser ─► plan graph
                                                                                              │
          M4 EditAgent (LLM function calling) ◄─ edits ─► plan graph ─► M3 LayoutFormer (furniture) ─► Three.js 3D
                                                                     └► M5 textures (SD-Turbo, tileable)
```

| Model | What | Params | Data | Trained on |
|---|---|---|---|---|
| M1 Sketch2Plan | pix2pix: U-Net G (ngf 48) + 70×70 PatchGAN, LSGAN + ink-weighted L1 | 30.6 M + 2.8 M | CubiCasa5K rendered as synthetic hand sketches (6 per plan) | Kaggle 2×T4 |
| M2 PlanParser | ResNet-34 U-Net, heads: 12 room/wall classes, 3 opening classes, junction heatmap | 24.5 M | CubiCasa5K images + canonical clean renders | Kaggle 2×T4 |
| M3 LayoutFormer | 8-layer transformer decoder, cross-attention to a CNN encoding of the room (floor/door/window raster) + room type | 20.2 M | ProcTHOR-10K (37.8k furnished rooms) | Kaggle T4 |
| M4 EditAgent | Qwen2.5-Instruct prompted with the plan + 12 edit tools (function calling); rule parser fallback | pretrained | 300 EN/Roman-Urdu/Urdu test commands | evaluated on Kaggle |
| M5 Textures | SD-Turbo with circular padding (seamless tiles), 22 materials | pretrained | — | Kaggle T4 |

## Run the app (CPU is fine)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# weights/ must contain m1_sketch2plan_G.pt, m2_planparser.pt, m2_planparser_ft_m1.pt, m2_planparser_ft_sketch.pt,
# m2_planparser_ft_m1_recall.pt, m2_planparser_768.pt, m3_layoutformer.pt and textures/
# (download them from the GitHub releases weights-v1 and weights-v2)
python -m uvicorn server.app:app --port 8000      # open http://localhost:8000
```

* Edits use the rule parser by default (fast, most accurate in our tests). `NAQSHA_AGENT=auto` also loads `NAQSHA_LLM` (default Qwen2.5-1.5B-Instruct; use Qwen2.5-7B-Instruct on a GPU) on CPU
  in the background and falls back to the rule parser when the LLM returns nothing usable.
* Upload a photo, pick the plot size (marla presets) or type the overall width in feet, press **Generate**.
  Double-click a room to walk inside (WASD + mouse, Esc to leave). Room types can be corrected with one tap.
* Export: GLB / OBJ (Blender, SketchUp, Revit), PDF plan to scale, JSON plan graph, shareable `/view/<id>` link.
* **Demo house** loads a 10-marla house without needing a sketch.

## Reproduce training on Kaggle

All training ran on Kaggle (`kaggle/build.py` bundles the `naqsha3d` package into a script and pushes it):

```bash
python kaggle/build.py prep --push                                     # CubiCasa5K -> 512px labels, clean renders, sketches
python kaggle/build.py m2  --gpu --internet --datasets "" --kernels prep --push
python kaggle/build.py m1  --gpu --internet --datasets "" --kernels prep --push
python kaggle/build.py m3  --gpu --internet --datasets "" --push        # ProcTHOR-10K
python kaggle/build.py m45 --gpu --internet --datasets "" --push        # M4 evaluation + M5 textures
python kaggle/build.py ft   --gpu --internet --datasets abdullah36603/naqsha3d-m1-weights --kernels prep,m2 --push
python kaggle/build.py eval --gpu --internet --datasets abdullah36603/naqsha3d-m1-weights --kernels prep,m2 --push
```
(Kaggle allows 2 concurrent GPU sessions per account. Then push with `kaggle kernels push -p kaggle/build/<job> --accelerator NvidiaTeslaT4`.)

## Layout

```
naqsha3d/  cubicasa.py (SVG parsing, labels)  render.py (clean plans + synthetic sketches)  prep.py
           models.py (M1, M2, M3)  data.py  train_m1.py  train_m2.py  train_m3.py  finetune.py
           layout.py + furnish.py (M3 data / constrained sampling)  vectorize.py  plan.py (plan graph + edit ops)
           agent.py (M4)  m4_data.py (M4 test set)  pipeline.py  evaluate.py  metrics.py
server/    FastAPI app + PDF export          web/  Three.js viewer and UI
kaggle/    job scripts + builder             results/  downloaded metrics, logs, samples
REPORT.md  results and discussion
```

## Data and licences
CubiCasa5K is CC BY-NC-SA 3.0 IGO and ProcTHOR-10K is Apache-2.0; both are used for the research prototype only, as
stated in the proposal. Three.js is MIT. SD-Turbo is under the Stability AI non-commercial research licence.
