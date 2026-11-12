"""M4 EditAgent evaluation (pretrained LLMs, prompted with function calling) + M5 tileable texture generation."""
import gc, json, os, subprocess, time
from collections import defaultdict

import torch

OUT = "/kaggle/working/m45"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ M4
from naqsha3d import m4_data
from naqsha3d.agent import LLMAgent, RuleAgent, ops_equal, canonical

g = m4_data.demo_house()
cmds = m4_data.generate()
json.dump(g, open(f"{OUT}/plan_context.json", "w"), indent=1, ensure_ascii=False)
with open(f"{OUT}/commands.jsonl", "w") as f:
    for c in cmds:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")


def score(name, preds):
    acc = defaultdict(list); per_op = defaultdict(list); rows = []
    for c, (p, raw) in zip(cmds, preds):
        ok = ops_equal(p, c["gold"], g)
        acc[c["lang"]].append(ok); acc["all"].append(ok); per_op[c["gold"][0]["op"]].append(ok)
        rows.append({"id": c["id"], "lang": c["lang"], "text": c["text"], "gold": c["gold"], "pred": p, "ok": ok,
                     "raw": raw[:400] if isinstance(raw, str) else ""})
    res = {"model": name, "accuracy": {k: sum(v) / len(v) for k, v in acc.items()},
           "per_op": {k: sum(v) / len(v) for k, v in per_op.items()}}
    print(json.dumps(res), flush=True)
    with open(f"{OUT}/m4_preds_{name.replace('/', '_')}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return res


results = []
rule = RuleAgent()
results.append(score("rules", [rule(g, c["text"]) for c in cmds]))
for name in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
    try:
        t0 = time.time()
        ag = LLMAgent(name, device="cuda")
        preds = ag.batch(g, [c["text"] for c in cmds], bs=12)
        r = score(name, preds); r["seconds_total"] = time.time() - t0; r["sec_per_cmd"] = (time.time() - t0) / len(cmds)
        results.append(r)
        del ag; gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        import traceback; traceback.print_exc()
json.dump(results, open(f"{OUT}/m4_results.json", "w"), indent=1)

# ------------------------------------------------------------------ M5
from diffusers import AutoPipelineForText2Image
from naqsha3d.agent import MATERIALS

pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16).to("cuda")
for m in list(pipe.unet.modules()) + list(pipe.vae.modules()):
    if isinstance(m, torch.nn.Conv2d):
        m.padding_mode = "circular"   # makes the generated texture tile seamlessly
PROMPTS = {
    "oak_parquet": "oak wood parquet floor", "walnut_wood": "dark walnut wooden floor planks",
    "white_marble": "polished white marble floor with soft grey veins", "black_marble": "black marble floor with white veins",
    "beige_tiles": "beige ceramic floor tiles with thin grout lines", "grey_tiles": "grey porcelain floor tiles",
    "blue_tiles": "blue glazed bathroom tiles", "white_tiles": "white glossy square wall tiles with grout",
    "terrazzo": "terrazzo chips floor", "concrete": "smooth grey concrete floor", "brick_pavers": "red brick pavers",
    "grass": "green lawn grass", "grey_carpet": "grey woollen carpet", "warm_white": "warm white painted plaster wall",
    "white": "white painted wall", "cream": "cream painted plaster wall", "sage_green": "sage green painted wall",
    "sky_blue": "light sky blue painted wall", "terracotta": "terracotta painted plaster wall", "brick": "red exposed brick wall",
    "floral_wallpaper": "subtle floral wallpaper pattern", "grey_stone": "grey natural stone cladding",
}
os.makedirs(f"{OUT}/textures", exist_ok=True)
gen = torch.Generator("cuda").manual_seed(0)
t0 = time.time()
for key, desc in PROMPTS.items():
    img = pipe(prompt=f"seamless tileable texture of {desc}, top-down flat view, photorealistic, high detail, even lighting",
               num_inference_steps=2, guidance_scale=0.0, width=512, height=512, generator=gen).images[0]
    img.save(f"{OUT}/textures/{key}.jpg", quality=90)
print("M5 textures:", len(PROMPTS), "in", round(time.time() - t0, 1), "s", flush=True)
json.dump({"model": "stabilityai/sd-turbo", "steps": 2, "size": 512, "tileable": "circular padding",
           "prompts": PROMPTS, "seconds": time.time() - t0}, open(f"{OUT}/m5_info.json", "w"), indent=1)
