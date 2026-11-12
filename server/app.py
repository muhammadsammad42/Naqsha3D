"""Naqsha3D web server: upload a sketch photo, get an editable, furnished 3D home.

Run:  python -m uvicorn server.app:app --port 8000      (from the project root)
Env:  NAQSHA_WEIGHTS (default ./weights), NAQSHA_AGENT = auto | llm | rules, NAQSHA_LLM (HF model id)
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from naqsha3d import plan as P  # noqa: E402
from naqsha3d.agent import MATERIALS, RuleAgent  # noqa: E402
from naqsha3d.pipeline import Naqsha3D, overlay, to_data_url  # noqa: E402

WEIGHTS = os.environ.get("NAQSHA_WEIGHTS", os.path.join(ROOT, "weights"))
PROJECTS = os.path.join(ROOT, "projects")
os.makedirs(PROJECTS, exist_ok=True)

app = FastAPI(title="Naqsha3D")
engine = Naqsha3D(WEIGHTS, threads=max(1, (os.cpu_count() or 2) - 1))
_rules = RuleAgent()
_llm = {"agent": None, "state": "off", "error": None}


def _load_llm():
    mode = os.environ.get("NAQSHA_AGENT", "rules")
    if mode == "rules":
        _llm["state"] = "disabled"; return
    try:
        _llm["state"] = "loading"
        from naqsha3d.agent import LLMAgent
        _llm["agent"] = LLMAgent(os.environ.get("NAQSHA_LLM", "Qwen/Qwen2.5-1.5B-Instruct"), device="cpu")
        _llm["state"] = "ready"
    except Exception as e:  # transformers missing, no network, ...
        _llm["state"] = "unavailable"; _llm["error"] = str(e)[:300]


threading.Thread(target=_load_llm, daemon=True).start()

# ---------------------------------------------------------------------------
# project storage
# ---------------------------------------------------------------------------


def _path(pid):
    if not pid.isalnum():
        raise HTTPException(400, "bad project id")
    return os.path.join(PROJECTS, f"{pid}.json")


def load_project(pid):
    p = _path(pid)
    if not os.path.exists(p):
        raise HTTPException(404, "project not found")
    return json.load(open(p))


def save_project(pr):
    json.dump(pr, open(_path(pr["id"]), "w"))


def new_project(graph, images=None, source="upload"):
    pr = {"id": uuid.uuid4().hex[:10], "created": time.time(), "source": source, "graph": graph, "history": [],
          "log": [], "images": images or {}}
    save_project(pr)
    return pr


def _m3():
    return engine.m3


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/status")
def status():
    tex = sorted(f[:-4] for f in os.listdir(_tex_dir()) if f.endswith(".jpg")) if os.path.isdir(_tex_dir()) else []
    return {**engine.status(), "agent": _llm["state"], "agent_error": _llm["error"], "textures": tex,
            "materials": MATERIALS, "room_types": {k: v[0] for k, v in P.ROOM_TYPES.items()}, "plots": P.PLOTS,
            "furniture": list(P.ITEM_SIZES)}


@app.post("/api/process")
async def process(image: UploadFile = File(...), plot: str = Form(""), width_ft: float = Form(0.0),
                  use_m1: bool = Form(True), furnish: bool = Form(True), seed: int = Form(0)):
    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not read the image")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t0 = time.time()
    try:
        res = engine.run(img, plot=plot or None, width_ft=width_ft or None, use_m1=use_m1, furnish=furnish, seed=seed)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    g = res["graph"]
    g["meta"]["wall_clock_s"] = round(time.time() - t0, 2)
    parse_base = res["clean"] if res["clean"] is not None else res["canvas"]
    images = {"input": to_data_url(res["canvas"], ".jpg"),
              "clean": to_data_url(res["clean"]) if res["clean"] is not None else None,
              "parse": to_data_url(overlay(parse_base, res["room"], res["icon"]), ".jpg")}
    pr = new_project(g, images)
    return {"id": pr["id"], "graph": g, "images": images}


@app.post("/api/demo")
def demo():
    from naqsha3d.m4_data import demo_house
    g = demo_house()
    g["furniture"] = []
    if engine.m3 is not None:
        P.furnish_all(g, *engine.m3, seed=1, device=engine.device)
    pr = new_project(g, source="demo")
    return {"id": pr["id"], "graph": g, "images": {}}


@app.get("/api/project/{pid}")
def get_project(pid: str):
    pr = load_project(pid)
    return {"id": pr["id"], "graph": pr["graph"], "images": pr.get("images", {}), "log": pr.get("log", [])}


class EditReq(BaseModel):
    text: str
    backend: str = "auto"


class OpReq(BaseModel):
    op: dict


def _apply_ops(pr, ops, text=None, backend=None):
    g = pr["graph"]; msgs = []
    for op in ops:
        g, m = P.apply_edit(g, op, m3=_m3(), seed=int(time.time()) % 10000)
        msgs.append(m)
    pr["history"].append(pr["graph"])
    pr["history"] = pr["history"][-30:]
    pr["graph"] = g
    pr["log"].append({"t": time.time(), "text": text, "ops": ops, "messages": msgs, "backend": backend})
    save_project(pr)
    return g, msgs


@app.post("/api/project/{pid}/edit")
def edit(pid: str, req: EditReq):
    pr = load_project(pid)
    g = pr["graph"]
    ops, used = [], "rules"
    t0 = time.time()
    if req.backend != "rules" and _llm["agent"] is not None:
        try:
            ops, raw = _llm["agent"](g, req.text); used = _llm["agent"].name
        except Exception:
            ops = []
    if not ops:
        ops, _ = _rules(g, req.text); used = "rules" if used == "rules" else used + "+rules"
    if not ops:
        return {"ok": False, "message": "Sorry, I could not understand that edit. Try e.g. 'make the kitchen 2 feet bigger'.",
                "backend": used, "ops": []}
    try:
        g, msgs = _apply_ops(pr, ops, req.text, used)
    except P.EditError as e:
        return {"ok": False, "message": str(e), "ops": ops, "backend": used}
    return {"ok": True, "graph": g, "ops": ops, "message": "; ".join(msgs), "backend": used,
            "seconds": round(time.time() - t0, 2)}


@app.post("/api/project/{pid}/op")
def op(pid: str, req: OpReq):
    pr = load_project(pid)
    try:
        g, msgs = _apply_ops(pr, [req.op], None, "ui")
    except P.EditError as e:
        return {"ok": False, "message": str(e)}
    return {"ok": True, "graph": g, "message": "; ".join(msgs)}


@app.post("/api/project/{pid}/furnish")
def furnish(pid: str, seed: int = 0):
    pr = load_project(pid)
    if engine.m3 is None:
        raise HTTPException(503, "M3 weights not found")
    g = json.loads(json.dumps(pr["graph"]))
    P.furnish_all(g, *engine.m3, seed=seed or int(time.time()) % 10000, device=engine.device)
    pr["history"].append(pr["graph"]); pr["graph"] = g; save_project(pr)
    return {"ok": True, "graph": g}


@app.post("/api/project/{pid}/undo")
def undo(pid: str):
    pr = load_project(pid)
    if not pr["history"]:
        return {"ok": False, "message": "nothing to undo", "graph": pr["graph"]}
    pr["graph"] = pr["history"].pop()
    pr["log"].append({"t": time.time(), "text": "undo"})
    save_project(pr)
    return {"ok": True, "graph": pr["graph"], "message": "undone"}


@app.get("/api/project/{pid}/pdf")
def pdf(pid: str):
    from server.pdf import plan_pdf
    pr = load_project(pid)
    return Response(plan_pdf(pr["graph"], title=f"Naqsha3D plan {pid}"), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="naqsha3d_{pid}.pdf"'})


@app.get("/api/project/{pid}/json")
def pjson(pid: str):
    pr = load_project(pid)
    return Response(json.dumps(pr["graph"], indent=1), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="naqsha3d_{pid}.json"'})


# ---------------------------------------------------------------------------
# static files
# ---------------------------------------------------------------------------
def _tex_dir():
    for root, dirs, files in os.walk(WEIGHTS):
        if os.path.basename(root) == "textures":
            return root
    return os.path.join(WEIGHTS, "textures")


@app.get("/textures/{name}")
def texture(name: str):
    p = os.path.join(_tex_dir(), os.path.basename(name))
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "max-age=86400"})


WEB = os.path.join(ROOT, "web")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", response_class=HTMLResponse)
@app.get("/view/{pid}", response_class=HTMLResponse)
def index(pid: str | None = None):
    return HTMLResponse(open(os.path.join(WEB, "index.html"), encoding="utf-8").read())
