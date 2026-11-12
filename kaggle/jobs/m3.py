import json, os, subprocess, sys, types
print(subprocess.run("pip install -q prior torch-fidelity && pip install -q --no-deps procthor", shell=True,
                     capture_output=True, text=True).stdout[-2000:])
import procthor
db_path = os.path.join(os.path.dirname(procthor.__file__), "databases", "asset-database.json")
mod = types.ModuleType("procthor_db"); mod.asset_db = json.load(open(db_path)); sys.modules["procthor_db"] = mod
from naqsha3d import train_m3
train_m3.main(["--out", "/kaggle/working/m3", "--epochs", "40", "--bs", "128", "--n_eval", "600"])
