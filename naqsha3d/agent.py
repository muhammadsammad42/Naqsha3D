"""M4 EditAgent: natural-language (English / Urdu / Roman Urdu) edit requests -> JSON edit operations.

Backends
  * LLMAgent  : a pretrained instruction-tuned LLM (default Qwen2.5-Instruct) prompted with the plan context and
                the fixed tool set via native function calling (no fine-tuning).
  * RuleAgent : a keyword/regex parser used as a fallback and as the evaluation baseline.
"""
from __future__ import annotations

import json
import re

from .plan import EDIT_OPS, FT, ROOM_TYPES

MATERIALS = {
    "floor": ["oak_parquet", "walnut_wood", "white_marble", "black_marble", "beige_tiles", "grey_tiles", "blue_tiles",
              "white_tiles", "terrazzo", "concrete", "brick_pavers", "grass", "grey_carpet"],
    "wall": ["warm_white", "white", "cream", "sage_green", "sky_blue", "terracotta", "brick", "floral_wallpaper",
             "white_tiles", "grey_stone"],
}
FURNITURE = ["Bed", "Sofa", "ArmChair", "DiningTable", "Chair", "CoffeeTable", "SideTable", "Dresser", "Desk", "TVStand",
             "FloorLamp", "Toilet", "Bathtub", "Fridge", "CounterTop", "Shelf", "HousePlant", "Stool", "Sink", "Wardrobe"]
SIDES = ["north", "south", "east", "west"]

# ---------------------------------------------------------------------------
# Tool schemas (function calling)
# ---------------------------------------------------------------------------
_room = {"type": "string", "description": "room name exactly as written in the room list, e.g. 'Bedroom 2' or 'Kitchen'"}
TOOLS = [
    {"name": "resize_room", "description": "Make a room bigger or smaller by moving one of its walls.",
     "parameters": {"type": "object", "properties": {
         "room": _room,
         "side": {"type": "string", "enum": SIDES, "description": "wall to move; omit if the user did not say"},
         "delta_m": {"type": "number", "description": "metres; positive = bigger, negative = smaller; 1 ft = 0.3048 m; "
                                                      "use 0.6 (or -0.6) if no amount is given"}},
         "required": ["room", "delta_m"]}},
    {"name": "set_room_type", "description": "Change what a room is used for.",
     "parameters": {"type": "object", "properties": {"room": _room, "type": {"type": "string", "enum": list(ROOM_TYPES)}},
                    "required": ["room", "type"]}},
    {"name": "rename_room", "description": "Give a room a custom label.",
     "parameters": {"type": "object", "properties": {"room": _room, "name": {"type": "string"}}, "required": ["room", "name"]}},
    {"name": "add_furniture", "description": "Add one piece of furniture to a room.",
     "parameters": {"type": "object", "properties": {"room": _room, "category": {"type": "string", "enum": FURNITURE}},
                    "required": ["room", "category"]}},
    {"name": "remove_furniture", "description": "Remove furniture from a room (omit category to empty the room).",
     "parameters": {"type": "object", "properties": {"room": _room, "category": {"type": "string", "enum": FURNITURE}},
                    "required": ["room"]}},
    {"name": "move_furniture", "description": "Move a piece of furniture inside its room.",
     "parameters": {"type": "object", "properties": {"room": _room, "category": {"type": "string", "enum": FURNITURE},
                                                    "direction": {"type": "string", "enum": SIDES},
                                                    "distance_m": {"type": "number", "description": "default 0.5"}},
                    "required": ["room", "category", "direction"]}},
    {"name": "rotate_furniture", "description": "Rotate a piece of furniture.",
     "parameters": {"type": "object", "properties": {"room": _room, "category": {"type": "string", "enum": FURNITURE},
                                                    "degrees": {"type": "number", "description": "default 90"}},
                    "required": ["room", "category"]}},
    {"name": "refurnish_room", "description": "Generate a new furniture arrangement for a room.",
     "parameters": {"type": "object", "properties": {"room": _room}, "required": ["room"]}},
    {"name": "set_material", "description": "Change the floor or wall finish of one room or of all rooms.",
     "parameters": {"type": "object", "properties": {
         "room": {"type": "string", "description": "room name from the room list, or 'all'"},
         "surface": {"type": "string", "enum": ["floor", "wall"]},
         "material": {"type": "string", "enum": sorted(set(MATERIALS["floor"] + MATERIALS["wall"]))}},
         "required": ["room", "surface", "material"]}},
    {"name": "add_opening", "description": "Add a door or a window to a wall of a room.",
     "parameters": {"type": "object", "properties": {"room": _room, "kind": {"type": "string", "enum": ["door", "window"]},
                                                    "side": {"type": "string", "enum": SIDES},
                                                    "width_m": {"type": "number"}},
                    "required": ["room", "kind", "side"]}},
    {"name": "remove_opening", "description": "Remove a door or a window from a room.",
     "parameters": {"type": "object", "properties": {"room": _room, "kind": {"type": "string", "enum": ["door", "window"]},
                                                    "side": {"type": "string", "enum": SIDES}},
                    "required": ["room", "kind"]}},
    {"name": "set_wall_height", "description": "Change the ceiling / wall height of the house.",
     "parameters": {"type": "object", "properties": {"height_m": {"type": "number"}}, "required": ["height_m"]}},
]
assert {t["name"] for t in TOOLS} == set(EDIT_OPS)


def plan_context(g) -> str:
    lines = ["Rooms (north is the top of the drawing):"]
    for r in g["rooms"]:
        items = sorted({f["category"] for f in g["furniture"] if f["room"] == r["id"]})
        lines.append(f"- \"{r['name']}\" (type {r['type']}, {r['area']:.1f} m2, floor {r.get('floor')}, wall {r.get('wall')})"
                     + (f"; furniture: {', '.join(items)}" if items else ""))
    lines.append(f"Wall height: {g.get('wall_height', 3.0)} m")
    return "\n".join(lines)


SYSTEM = """You are the edit agent of Naqsha3D, a tool that turns house sketches into 3D models.
Translate the user's request into one or more calls of the provided functions. The user may write in English,
Urdu (اردو) or Roman Urdu. Rules:
- Refer to rooms by their exact name from the room list (e.g. "Bedroom 2"). Translate Urdu room names:
  بیڈروم 2 = "Bedroom 2", باتھ روم 1 = "Bathroom 1", کچن = "Kitchen", ڈرائنگ روم = "Drawing Room", لاؤنج = "TV Lounge".
- Include an optional argument (side, distance, width, degrees) ONLY if the user explicitly said it.
- North = top of the drawing (upar / اوپر), south = bottom (neeche / نیچے), east = right (dayen / دائیں), west = left (bayen / بائیں).
- Lengths are in metres; convert feet (1 ft = 0.3048 m). Bigger/wider/barra => positive delta_m, smaller/chhota => negative.
- If no amount is given for resizing use 0.6 (bigger) or -0.6 (smaller). Omit optional arguments the user did not give.
- Drawing room = drawing, TV lounge / lounge = living, washroom/toilet = bath, store = storage, servant quarter = servant_quarter.
Only call functions; do not answer in prose."""


# ---------------------------------------------------------------------------
# Output parsing / canonicalisation
# ---------------------------------------------------------------------------
def parse_tool_calls(text: str):
    ops = []
    blocks = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not blocks:
        blocks = re.findall(r"(\{[^{}]*\"name\"[^{}]*\{[^{}]*\}[^{}]*\})", text, re.S)
    for b in blocks:
        try:
            d = json.loads(b)
        except Exception:
            continue
        name = d.get("name"); args = d.get("arguments") or d.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if name in EDIT_OPS:
            for k in ("side", "direction"):
                if isinstance(args.get(k), str) and args[k].lower() not in SIDES:
                    v = _find(args[k].lower(), _SIDE_WORDS)
                    if v:
                        args[k] = v
            ops.append({"op": name, **args})
    return ops


_DEFAULTS = {"move_furniture": {"distance_m": 0.5}, "rotate_furniture": {"degrees": 90}}


def canonical(op: dict, g=None) -> dict:
    """Normalise an op for exact-match comparison (defaults filled, ids resolved, case folded)."""
    from .plan import find_room
    o = {k: v for k, v in op.items() if v is not None and v != ""}
    for k, v in _DEFAULTS.get(o.get("op"), {}).items():
        o.setdefault(k, v)
    if "room" in o and g is not None and str(o["room"]).lower() != "all":
        r = find_room(g, o["room"])
        o["room"] = r["id"] if r else str(o["room"])
    for k in ("category",):
        if k in o:
            o[k] = str(o[k]).lower().replace(" ", "")
    for k in ("side", "direction", "surface", "kind", "type", "material"):
        if k in o:
            o[k] = str(o[k]).lower().replace(" ", "_")
    for k in ("delta_m", "distance_m", "degrees", "height_m", "width_m"):
        if k in o:
            try:
                o[k] = round(float(o[k]), 2)
            except Exception:
                pass
    if o.get("op") == "rename_room" and "name" in o:
        o["name"] = str(o["name"]).strip().lower()
    return o


def ops_equal(pred, gold, g=None, tol=0.06):
    if len(pred) != len(gold):
        return False
    for p, q in zip(pred, gold):
        p, q = canonical(p, g), canonical(q, g)
        if set(p) != set(q):
            return False
        for k in q:
            if isinstance(q[k], (int, float)) and isinstance(p[k], (int, float)):
                if abs(p[k] - q[k]) > tol * max(1, abs(q[k])) and k != "degrees":
                    return False
                if k == "degrees" and (p[k] - q[k]) % 360 != 0:
                    return False
            elif p[k] != q[k]:
                return False
    return True


# ---------------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------------
class LLMAgent:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", device=None, dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype or (torch.float16 if self.device != "cpu" else torch.float32),
            device_map="auto" if self.device != "cpu" else None)
        if self.device == "cpu":
            self.model.to("cpu")
        self.model.eval()
        self.name = model_name

    def prompt(self, g, text):
        msgs = [{"role": "system", "content": SYSTEM + "\n\n" + plan_context(g)}, {"role": "user", "content": text}]
        tools = [{"type": "function", "function": t} for t in TOOLS]
        return self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)

    def __call__(self, g, text, max_new_tokens=160):
        import torch
        p = self.prompt(g, text)
        ids = self.tok(p, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        raw = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
        return parse_tool_calls(raw), raw

    def batch(self, g, texts, max_new_tokens=160, bs=16):
        import torch
        self.tok.padding_side = "left"
        res = []
        for i in range(0, len(texts), bs):
            ps = [self.prompt(g, t) for t in texts[i:i + bs]]
            enc = self.tok(ps, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.eos_token_id)
            for j in range(len(ps)):
                raw = self.tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=False)
                res.append((parse_tool_calls(raw), raw))
        return res


# ---------------------------------------------------------------------------
# Rule-based backend (fallback + baseline)
# ---------------------------------------------------------------------------
_TYPE_WORDS = {
    "drawing": ["drawing room", "drawing", "ڈرائنگ روم", "ڈرائنگ"],
    "living": ["tv lounge", "lounge", "living room", "living", "لاؤنج", "ٹی وی لاؤنج"],
    "dining": ["dining", "ڈائننگ"],
    "kitchen": ["kitchen", "kitchin", "باورچی خانہ", "باورچی خانے", "کچن"],
    "bedroom": ["bedroom", "bed room", "kamra", "kamray", "کمرہ", "کمرے", "بیڈروم", "بیڈ روم", "سونے کا کمرہ"],
    "bath": ["bathroom", "washroom", "toilet", "bath", "غسل خانہ", "غسل خانے", "باتھ روم", "واش روم"],
    "storage": ["store", "storage", "اسٹور", "سٹور"],
    "car_porch": ["car porch", "porch", "پورچ", "کار پورچ"],
    "garage": ["garage", "گیراج"],
    "servant_quarter": ["servant quarter", "servant", "سرونٹ کوارٹر", "نوکر"],
    "entry": ["entry", "entrance", "داخلہ"],
    "outdoor": ["terrace", "balcony", "ٹیرس", "بالکونی"],
    "lawn": ["lawn", "garden", "لان", "باغ"],
    "stairs": ["stairs", "staircase", "سیڑھی", "سیڑھیاں"],
}
_SIDE_WORDS = {"north": ["north", "top", "upar", "uper", "شمال", "اوپر"], "south": ["south", "bottom", "neeche", "niche", "جنوب", "نیچے"],
               "east": ["east", "right", "dayen", "daen", "مشرق", "دائیں"], "west": ["west", "left", "bayen", "baen", "مغرب", "بائیں"]}
_MAT_WORDS = {"white_marble": ["white marble", "marble", "سفید ماربل", "ماربل"], "black_marble": ["black marble", "کالا ماربل"],
              "oak_parquet": ["wood", "wooden", "oak", "parquet", "لکڑی"], "walnut_wood": ["walnut", "dark wood"],
              "beige_tiles": ["beige tile"], "grey_tiles": ["grey tile", "gray tile"], "blue_tiles": ["blue tile"],
              "white_tiles": ["white tile", "tiles", "ٹائل"], "terrazzo": ["terrazzo", "chips", "چپس"], "concrete": ["concrete", "cement", "سیمنٹ"],
              "grey_carpet": ["carpet", "قالین"], "grass": ["grass", "گھاس"], "brick_pavers": ["paver", "brick floor"],
              "sage_green": ["green", "سبز"], "sky_blue": ["blue", "نیلا", "نیلی"], "cream": ["cream", "کریم"],
              "terracotta": ["terracotta", "orange"], "brick": ["brick", "اینٹ"], "floral_wallpaper": ["wallpaper", "وال پیپر"],
              "warm_white": ["off white", "off-white", "warm white"], "white": ["white", "سفید"], "grey_stone": ["stone", "پتھر"]}
_FURN_WORDS = {"Bed": ["bed", "palang", "پلنگ", "بیڈ"], "Sofa": ["sofa", "couch", "صوفہ", "صوفے"], "ArmChair": ["armchair", "arm chair"],
               "DiningTable": ["dining table", "ڈائننگ ٹیبل"], "Chair": ["chair", "kursi", "کرسی"], "CoffeeTable": ["coffee table", "center table", "centre table"],
               "SideTable": ["side table"], "Dresser": ["dresser", "dressing table", "ڈریسنگ"], "Desk": ["desk", "study table"],
               "TVStand": ["tv stand", "tv unit", "tv table"], "FloorLamp": ["lamp", "لیمپ"], "Toilet": ["commode", "toilet seat", "کموڈ"],
               "Bathtub": ["bathtub", "bath tub", "tub", "باتھ ٹب"], "Fridge": ["fridge", "refrigerator", "فریج"],
               "CounterTop": ["counter", "کاؤنٹر"], "Shelf": ["shelf", "rack", "شیلف"], "HousePlant": ["plant", "پودا", "پودے"],
               "Stool": ["stool"], "Sink": ["sink", "basin", "سنک"], "Wardrobe": ["wardrobe", "almari", "cupboard", "الماری"]}
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "half": 0.5, "ek": 1, "do": 2, "teen": 3,
              "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "آدھا": 0.5}


def _find(text, table):
    best, pos = None, 10 ** 9
    for key, words in table.items():
        for w in sorted(words, key=len, reverse=True):
            m = re.search(r"(?<![\w])" + re.escape(w) + r"(?![\w])", text)
            if m and (m.start() < pos or (m.start() == pos and len(w) > len(best[1]))):
                best, pos = (key, w), m.start()
    return best[0] if best else None


class RuleAgent:
    name = "rules"

    def _room(self, g, t):
        from .plan import find_room
        m = re.search(r"\b(r\d+)\b", t)
        if m:
            return m.group(1)
        typ = _find(t, _TYPE_WORDS)
        num = re.search(r"(?:bedroom|bed room|bathroom|washroom|kamra|room|بیڈروم|کمرہ|کمرے|باتھ روم|غسل خانہ)\s*(?:no\.?|number|نمبر)?\s*(\d+)", t)
        if typ and num:
            r = find_room(g, f"{ROOM_TYPES[typ][0]} {num.group(1)}")
            if r:
                return r["id"]
        if typ:
            r = find_room(g, typ)
            return r["id"] if r else None
        return None

    def _amount(self, t):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(ft|feet|foot|'|فٹ|m\b|meter|metre|میٹر)", t)
        if not m:
            for w, v in _NUM_WORDS.items():
                if re.search(r"(?<![\w])" + re.escape(w) + r"\s*(feet|foot|ft|فٹ|meter|metre|میٹر)", t):
                    unit = re.search(r"(?<![\w])" + re.escape(w) + r"\s*(feet|foot|ft|فٹ|meter|metre|میٹر)", t).group(1)
                    return v * (FT if unit in ("feet", "foot", "ft", "فٹ") else 1)
            return None
        v = float(m.group(1)); unit = m.group(2)
        return v * FT if unit in ("ft", "feet", "foot", "'", "فٹ") else v

    def __call__(self, g, text):
        t = text.lower().strip()
        room = self._room(g, t)
        side = _find(t, _SIDE_WORDS)
        furn = _find(t, _FURN_WORDS)
        amt = self._amount(t)
        bigger = re.search(r"bigger|larger|enlarge|increase|widen|extend|expand|bara|bada|barha|wasee|بڑا|بڑی|وسیع|بڑھا", t)
        smaller = re.search(r"smaller|reduce|shrink|decrease|narrow|chhota|chota|kam|چھوٹا|چھوٹی|کم", t)
        if re.search(r"height|ceiling|unchai|اونچائی|چھت", t) and amt:
            return [{"op": "set_wall_height", "height_m": round(amt, 2)}], ""
        if re.search(r"floor|farsh|فرش", t) or re.search(r"wall|deewar|دیوار|paint|رنگ", t):
            mat = _find(t, _MAT_WORDS)
            if mat and not re.search(r"door|window|darwaza|khirki|دروازہ|کھڑکی", t):
                surf = "floor" if re.search(r"floor|farsh|فرش", t) else "wall"
                if re.search(r"\b(all|every|whole|saare|sab)\b|تمام|سب|پورے", t):
                    room = "all"
                return [{"op": "set_material", "room": room or "all", "surface": surf, "material": mat}], ""
        if re.search(r"door|darwaza|دروازہ|دروازے|window|khirki|کھڑکی", t):
            kind = "window" if re.search(r"window|khirki|کھڑکی", t) else "door"
            if re.search(r"remove|delete|close|band|hata|ہٹا|بند|ختم", t):
                op = {"op": "remove_opening", "room": room, "kind": kind}
                if side:
                    op["side"] = side
                return [op], ""
            op = {"op": "add_opening", "room": room, "kind": kind, "side": side or "north"}
            if amt:
                op["width_m"] = round(amt, 2)
            return [op], ""
        if re.search(r"rename|call it|name it|naam|نام", t):
            m = re.search(r"(?:rename .*? (?:to|as)|call it|name it|naam)\s+['\"]?([^'\"]+)['\"]?", t)
            if m and room:
                return [{"op": "rename_room", "room": room, "name": m.group(1).strip()}], ""
        if re.search(r"refurnish|new layout|rearrange|re-arrange|naya layout|نیا|ترتیب", t) and room:
            return [{"op": "refurnish_room", "room": room}], ""
        if furn:
            if re.search(r"remove|delete|take out|hata|nikal|ہٹا|نکال", t):
                return [{"op": "remove_furniture", "room": room, "category": furn}], ""
            if re.search(r"rotate|turn|ghuma|گھما", t):
                m = re.search(r"(\d+)\s*(?:deg|degree|°|ڈگری)", t)
                return [{"op": "rotate_furniture", "room": room, "category": furn, "degrees": float(m.group(1)) if m else 90}], ""
            if re.search(r"move|shift|push|khiska|سرکا|منتقل|le jao", t) and side:
                op = {"op": "move_furniture", "room": room, "category": furn, "direction": side}
                if amt:
                    op["distance_m"] = round(amt, 2)
                return [op], ""
            if re.search(r"add|put|place|rakh|laga|رکھ|لگا|ڈال|شامل", t):
                return [{"op": "add_furniture", "room": room, "category": furn}], ""
        if re.search(r"remove all furniture|empty|khali|خالی", t) and room:
            return [{"op": "remove_furniture", "room": room}], ""
        conv = re.search(r"(?:make|convert|turn|change|bana|بنا|تبدیل).*", t)
        if conv:
            # "convert bedroom 3 into a store" -> the type after into/to/mein
            m = re.search(r"(?:into|to|in|as|mein|میں|کو)\s+(?:a |an |the )?(.+)$", t)
            tgt = _find(m.group(1), _TYPE_WORDS) if m else None
            if tgt and room and (bigger is None and smaller is None):
                return [{"op": "set_room_type", "room": room, "type": tgt}], ""
        if (bigger or smaller) and room:
            d = amt if amt else 0.6
            op = {"op": "resize_room", "room": room, "delta_m": round(-d if smaller and not bigger else d, 2)}
            if side:
                op["side"] = side
            return [op], ""
        return [], ""


def make_agent(kind="auto", model_name=None):
    if kind in ("auto", "llm"):
        try:
            return LLMAgent(model_name or "Qwen/Qwen2.5-1.5B-Instruct")
        except Exception as e:  # pragma: no cover
            if kind == "llm":
                raise
            print("LLM unavailable, falling back to rules:", e)
    return RuleAgent()
