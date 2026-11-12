"""M4 EditAgent evaluation (pretrained LLMs, prompted with function calling) + M5 tileable texture generation."""
import gc, json, os, subprocess, time
from collections import defaultdict

import torch

OUT = "/kaggle/working/m4v2"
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
for name in ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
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

