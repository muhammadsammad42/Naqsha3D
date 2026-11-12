"""Evaluation set for M4 EditAgent: a fixed 10-marla house plan and ~270 commands (English, Roman Urdu, Urdu)
with gold JSON operations. Run `python -m naqsha3d.m4_data out_dir` to write plan_context.json + commands.jsonl."""
from __future__ import annotations

import json
import os
import random
import sys

from .plan import FT, _finish_rooms


def demo_house():
    """A typical 10-marla (35x65 ft) double-unit ground floor, in metres (x east, y south)."""
    def rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    T = 0.23
    rooms = [  # id, type, polygon (inner faces)
        ("r0", "drawing", rect(0.23, 0.23, 4.5, 4.2)),
        ("r1", "living", rect(4.73, 0.23, 9.6, 5.5)),
        ("r2", "kitchen", rect(0.23, 4.43, 3.2, 7.4)),
        ("r3", "bedroom", rect(0.23, 7.63, 4.5, 11.6)),
        ("r4", "bedroom", rect(6.0, 7.63, 10.44, 11.6)),
        ("r5", "bedroom", rect(0.23, 13.43, 4.5, 17.6)),
        ("r6", "bath", rect(4.73, 7.63, 5.77, 9.6)),
        ("r7", "bath", rect(4.73, 9.83, 5.77, 11.6)),
        ("r8", "bath", rect(4.73, 13.43, 6.4, 15.2)),
        ("r9", "car_porch", rect(6.63, 13.43, 10.44, 19.57)),
        ("r10", "storage", rect(3.43, 4.43, 4.5, 7.4)),
        ("r11", "dining", rect(4.73, 5.73, 10.44, 7.4)),
    ]
    walls = []
    def W(a, b):
        walls.append({"id": f"w{len(walls)}", "a": a, "b": b, "thickness": T})
    W([0.115, 0.115], [10.555, 0.115]); W([10.555, 0.115], [10.555, 19.685]); W([0.115, 0.115], [0.115, 17.715])
    W([0.115, 17.715], [6.515, 17.715]); W([6.515, 13.315], [6.515, 19.685]); W([6.515, 19.685], [10.555, 19.685])
    W([4.615, 0.115], [4.615, 11.715]); W([0.115, 4.315], [4.615, 4.315]); W([0.115, 7.515], [10.555, 7.515])
    W([3.315, 4.315], [3.315, 7.515]); W([4.615, 5.615], [10.555, 5.615]); W([0.115, 11.715], [10.555, 11.715])
    W([5.885, 7.515], [5.885, 11.715]); W([4.615, 9.715], [5.885, 9.715]); W([0.115, 13.315], [10.555, 13.315])
    W([4.615, 13.315], [4.615, 17.715]); W([4.615, 15.315], [6.515, 15.315])
    rooms_d = [{"id": i, "type": t, "polygon": p} for i, t, p in rooms]
    g = {"version": 1, "units": "m", "wall_height": 3.0, "walls": walls, "openings": [], "rooms": rooms_d,
         "furniture": [], "meta": {"source": "demo 10-marla house"}}
    _finish_rooms(g)
    names = {"r0": "Drawing Room", "r1": "TV Lounge", "r2": "Kitchen", "r3": "Bedroom 1", "r4": "Bedroom 2",
             "r5": "Bedroom 3", "r6": "Bathroom 1", "r7": "Bathroom 2", "r8": "Bathroom 3", "r9": "Car Porch",
             "r10": "Store", "r11": "Dining"}
    for r in g["rooms"]:
        r["name"] = names[r["id"]]
    furn = {"r3": ["Bed", "Wardrobe", "SideTable"], "r4": ["Bed", "Dresser"], "r5": ["Bed", "Desk", "Chair"],
            "r1": ["Sofa", "TVStand", "CoffeeTable"], "r0": ["Sofa", "ArmChair", "CoffeeTable"],
            "r2": ["Fridge", "CounterTop"], "r11": ["DiningTable", "Chair"], "r6": ["Toilet", "Sink"],
            "r7": ["Toilet", "Sink"], "r8": ["Toilet", "Sink"]}
    k = 0
    for rid, cats in furn.items():
        r = next(x for x in g["rooms"] if x["id"] == rid)
        cx = sum(p[0] for p in r["polygon"]) / 4; cy = sum(p[1] for p in r["polygon"]) / 4
        for j, c in enumerate(cats):
            g["furniture"].append({"id": f"f{k}", "room": rid, "category": c, "x": round(cx + 0.3 * j, 2), "y": round(cy, 2),
                                   "w": 0.8, "d": 0.6, "angle": 0}); k += 1
    # doors and windows
    ops = [("door", "w7", 2.0), ("door", "w6", 2.5), ("door", "w8", 2.0), ("door", "w8", 8.0), ("door", "w12", 1.0),
           ("door", "w12", 3.2), ("window", "w0", 2.0), ("window", "w0", 7.0), ("window", "w2", 9.5), ("window", "w2", 15.5),
           ("window", "w1", 9.5), ("door", "w14", 2.0), ("door", "w15", 1.0), ("door", "w3", 3.0)]
    for i, (t, w, pos) in enumerate(ops):
        g["openings"].append({"id": f"{'d' if t == 'door' else 'win'}{i}", "type": t, "wall": w, "t": pos,
                              "width": 0.9 if t == "door" else 1.5, "height": 2.1 if t == "door" else 1.2,
                              "sill": 0.0 if t == "door" else 0.9})
    return g


# ---------------------------------------------------------------------------
ROOMS = {  # id -> surface forms per language
    "r0": {"en": ["the drawing room", "drawing room"], "ru": ["drawing room"], "ur": ["ڈرائنگ روم"]},
    "r1": {"en": ["the TV lounge", "the lounge"], "ru": ["TV lounge", "lounge"], "ur": ["ٹی وی لاؤنج", "لاؤنج"]},
    "r2": {"en": ["the kitchen", "kitchen"], "ru": ["kitchen"], "ur": ["کچن", "باورچی خانہ"]},
    "r3": {"en": ["bedroom 1"], "ru": ["bedroom 1"], "ur": ["بیڈروم 1"]},
    "r4": {"en": ["bedroom 2", "the second bedroom (bedroom 2)"], "ru": ["bedroom 2"], "ur": ["بیڈروم 2"]},
    "r5": {"en": ["bedroom 3"], "ru": ["bedroom 3"], "ur": ["بیڈروم 3"]},
    "r6": {"en": ["bathroom 1"], "ru": ["washroom 1", "bathroom 1"], "ur": ["باتھ روم 1"]},
    "r7": {"en": ["bathroom 2"], "ru": ["bathroom 2"], "ur": ["باتھ روم 2"]},
    "r8": {"en": ["bathroom 3"], "ru": ["bathroom 3"], "ur": ["باتھ روم 3"]},
    "r9": {"en": ["the car porch"], "ru": ["car porch", "porch"], "ur": ["کار پورچ", "پورچ"]},
    "r10": {"en": ["the store room", "the store"], "ru": ["store"], "ur": ["اسٹور"]},
    "r11": {"en": ["the dining area", "the dining room"], "ru": ["dining"], "ur": ["ڈائننگ"]},
}
SIDE = {"north": {"en": ["north", "top"], "ru": ["north", "upar wali"], "ur": ["شمال", "اوپر والی"]},
        "south": {"en": ["south", "bottom"], "ru": ["south", "neeche wali"], "ur": ["جنوب", "نیچے والی"]},
        "east": {"en": ["east", "right"], "ru": ["east", "dayen"], "ur": ["مشرق", "دائیں"]},
        "west": {"en": ["west", "left"], "ru": ["west", "bayen"], "ur": ["مغرب", "بائیں"]}}
NUM = {1: {"en": "1", "ru": "ek", "ur": "ایک"}, 2: {"en": "2", "ru": "do", "ur": "دو"}, 3: {"en": "3", "ru": "teen", "ur": "تین"},
       4: {"en": "4", "ru": "chaar", "ur": "چار"}}
FURN = {"Bed": {"en": "bed", "ru": "bed", "ur": "بیڈ"}, "Sofa": {"en": "sofa", "ru": "sofa", "ur": "صوفہ"},
        "Chair": {"en": "chair", "ru": "kursi", "ur": "کرسی"}, "Wardrobe": {"en": "wardrobe", "ru": "almari", "ur": "الماری"},
        "HousePlant": {"en": "plant", "ru": "plant", "ur": "پودا"}, "Desk": {"en": "study desk", "ru": "study table", "ur": "اسٹڈی ٹیبل"},
        "DiningTable": {"en": "dining table", "ru": "dining table", "ur": "ڈائننگ ٹیبل"}, "TVStand": {"en": "TV stand", "ru": "TV unit", "ur": "ٹی وی اسٹینڈ"},
        "Fridge": {"en": "fridge", "ru": "fridge", "ur": "فریج"}, "Dresser": {"en": "dressing table", "ru": "dressing table", "ur": "ڈریسنگ ٹیبل"},
        "CoffeeTable": {"en": "coffee table", "ru": "center table", "ur": "سینٹر ٹیبل"}, "Sink": {"en": "sink", "ru": "sink", "ur": "سنک"}}
TYPES = {"storage": {"en": "a store", "ru": "store", "ur": "اسٹور"}, "bedroom": {"en": "a bedroom", "ru": "bedroom", "ur": "بیڈروم"},
         "dining": {"en": "a dining room", "ru": "dining room", "ur": "ڈائننگ روم"}, "drawing": {"en": "a drawing room", "ru": "drawing room", "ur": "ڈرائنگ روم"},
         "servant_quarter": {"en": "a servant quarter", "ru": "servant quarter", "ur": "سرونٹ کوارٹر"}, "kitchen": {"en": "a kitchen", "ru": "kitchen", "ur": "کچن"},
         "bath": {"en": "a bathroom", "ru": "washroom", "ur": "باتھ روم"}}
MATS = {"white_marble": {"en": "white marble", "ru": "white marble", "ur": "سفید ماربل"},
        "oak_parquet": {"en": "oak wood", "ru": "wooden", "ur": "لکڑی کا"},
        "grey_tiles": {"en": "grey tiles", "ru": "grey tiles", "ur": "گرے ٹائلز"},
        "terrazzo": {"en": "terrazzo", "ru": "chips", "ur": "چپس"},
        "sage_green": {"en": "sage green", "ru": "green", "ur": "سبز"},
        "sky_blue": {"en": "sky blue", "ru": "light blue", "ur": "ہلکا نیلا"},
        "cream": {"en": "cream", "ru": "cream", "ur": "کریم"},
        "grey_carpet": {"en": "grey carpet", "ru": "carpet", "ur": "قالین"}}


def _pick(rng, x):
    return rng.choice(x) if isinstance(x, list) else x


def generate(seed=0):
    rng = random.Random(seed)
    out = []

    def add(lang, text, gold):
        out.append({"id": len(out), "lang": lang, "text": text, "gold": gold})

    room_ids = list(ROOMS)
    for L in ("en", "ru", "ur"):
        R = lambda rid: _pick(rng, ROOMS[rid][L])
        # ---- resize (26)
        for k in range(26):
            rid = rng.choice(["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r11", "r9", "r10"])
            big = rng.random() < 0.65
            n = rng.choice([None, 1, 2, 3])
            side = rng.choice([None, None, "north", "south", "east", "west"])
            delta = (n * FT if n else 0.6) * (1 if big else -1)
            gold = {"op": "resize_room", "room": rid, "delta_m": round(delta, 2)}
            if side:
                gold["side"] = side
            if L == "en":
                amount = f" by {n} feet" if n else ""
                s = f" on the {_pick(rng, SIDE[side]['en'])} side" if side else ""
                text = rng.choice([f"make {R(rid)} {'bigger' if big else 'smaller'}{amount}{s}",
                                   f"{'extend' if big else 'reduce'} {R(rid)}{amount}{s}",
                                   f"can you {'enlarge' if big else 'shrink'} {R(rid)}{s}{amount}?"])
            elif L == "ru":
                amount = f" {NUM[n]['ru']} feet" if n else ""
                s = f" {_pick(rng, SIDE[side]['ru'])} side se" if side else ""
                text = rng.choice([f"{R(rid)} ko{s}{amount} {'bara' if big else 'chhota'} kar do",
                                   f"{R(rid)}{s}{amount} {'barhao' if big else 'kam karo'}"])
            else:
                amount = f" {NUM[n]['ur']} فٹ" if n else ""
                s = f" {_pick(rng, SIDE[side]['ur'])} طرف سے" if side else ""
                text = rng.choice([f"{R(rid)} کو{s}{amount} {'بڑا' if big else 'چھوٹا'} کر دیں",
                                   f"{R(rid)}{s}{amount} {'بڑھا دیں' if big else 'کم کر دیں'}"])
            add(L, text, [gold])
        # ---- set_room_type (10)
        for k in range(10):
            rid = rng.choice(["r0", "r3", "r4", "r5", "r10", "r11", "r2"])
            cur = {"r0": "drawing", "r3": "bedroom", "r4": "bedroom", "r5": "bedroom", "r10": "storage", "r11": "dining", "r2": "kitchen"}[rid]
            t = rng.choice([t for t in TYPES if t != cur])
            text = {"en": rng.choice([f"convert {R(rid)} into {TYPES[t]['en']}", f"turn {R(rid)} into {TYPES[t]['en']}",
                                      f"use {R(rid)} as {TYPES[t]['en']}"]),
                    "ru": rng.choice([f"{R(rid)} ko {TYPES[t]['ru']} bana do", f"{R(rid)} ko {TYPES[t]['ru']} mein convert karo"]),
                    "ur": rng.choice([f"{R(rid)} کو {TYPES[t]['ur']} بنا دیں", f"{R(rid)} کو {TYPES[t]['ur']} میں تبدیل کریں"])}[L]
            add(L, text, [{"op": "set_room_type", "room": rid, "type": t}])
        # ---- rename (5)
        for k in range(5):
            rid = rng.choice(["r3", "r4", "r5", "r0", "r1"])
            nm = rng.choice(["Master Bedroom", "Kids Room", "Guest Room", "Study", "Ammi's Room"])
            text = {"en": rng.choice([f"rename {R(rid)} to {nm}", f"call {R(rid)} '{nm}'"]),
                    "ru": f"{R(rid)} ka naam {nm} rakh do", "ur": f"{R(rid)} کا نام {nm} رکھ دیں"}[L]
            add(L, text, [{"op": "rename_room", "room": rid, "name": nm}])
        # ---- add furniture (10)
        for k in range(10):
            rid, c = rng.choice([("r3", "Wardrobe"), ("r4", "Desk"), ("r5", "Wardrobe"), ("r1", "HousePlant"), ("r0", "HousePlant"),
                                 ("r11", "Chair"), ("r2", "Fridge"), ("r4", "Chair"), ("r1", "Sofa"), ("r6", "Sink")])
            text = {"en": rng.choice([f"add a {FURN[c]['en']} to {R(rid)}", f"put a {FURN[c]['en']} in {R(rid)}",
                                      f"place one {FURN[c]['en']} in {R(rid)}"]),
                    "ru": rng.choice([f"{R(rid)} mein {FURN[c]['ru']} rakh do", f"{R(rid)} mein aik {FURN[c]['ru']} laga do"]),
                    "ur": rng.choice([f"{R(rid)} میں {FURN[c]['ur']} رکھ دیں", f"{R(rid)} میں ایک {FURN[c]['ur']} لگا دیں"])}[L]
            add(L, text, [{"op": "add_furniture", "room": rid, "category": c}])
        # ---- remove furniture (8)
        for k in range(8):
            rid, c = rng.choice([("r3", "Wardrobe"), ("r4", "Dresser"), ("r5", "Desk"), ("r1", "CoffeeTable"),
                                 ("r0", "Sofa"), ("r11", "Chair"), ("r5", "Chair"), (None, None)])
            if rid is None:
                rid = rng.choice(["r3", "r4", "r1"])
                text = {"en": f"remove all furniture from {R(rid)}", "ru": f"{R(rid)} ko khali kar do",
                        "ur": f"{R(rid)} کو خالی کر دیں"}[L]
                add(L, text, [{"op": "remove_furniture", "room": rid}]); continue
            text = {"en": rng.choice([f"remove the {FURN[c]['en']} from {R(rid)}", f"delete the {FURN[c]['en']} in {R(rid)}"]),
                    "ru": f"{R(rid)} se {FURN[c]['ru']} hata do", "ur": f"{R(rid)} سے {FURN[c]['ur']} ہٹا دیں"}[L]
            add(L, text, [{"op": "remove_furniture", "room": rid, "category": c}])
        # ---- move furniture (8)
        for k in range(8):
            rid, c = rng.choice([("r3", "Bed"), ("r4", "Bed"), ("r5", "Bed"), ("r1", "Sofa"), ("r0", "Sofa"), ("r11", "DiningTable"),
                                 ("r1", "TVStand"), ("r2", "Fridge")])
            side = rng.choice(SIDES_ := ["north", "south", "east", "west"])
            n = rng.choice([None, 1, 2])
            gold = {"op": "move_furniture", "room": rid, "category": c, "direction": side}
            if n:
                gold["distance_m"] = round(n * FT, 2)
            sw = _pick(rng, SIDE[side][L])
            text = {"en": f"move the {FURN[c]['en']} in {R(rid)} to the {sw}" + (f" by {n} feet" if n else ""),
                    "ru": f"{R(rid)} mein {FURN[c]['ru']} ko {sw} taraf" + (f" {NUM[n]['ru']} feet" if n else "") + " khiska do",
                    "ur": f"{R(rid)} میں {FURN[c]['ur']} کو {sw} طرف" + (f" {NUM[n]['ur']} فٹ" if n else "") + " سرکا دیں"}[L]
            add(L, text, [gold])
        # ---- rotate (5)
        for k in range(5):
            rid, c = rng.choice([("r3", "Bed"), ("r4", "Bed"), ("r1", "Sofa"), ("r11", "DiningTable"), ("r0", "Sofa")])
            deg = rng.choice([90, 180, None])
            gold = {"op": "rotate_furniture", "room": rid, "category": c}
            if deg:
                gold["degrees"] = deg
            text = {"en": f"rotate the {FURN[c]['en']} in {R(rid)}" + (f" by {deg} degrees" if deg else ""),
                    "ru": f"{R(rid)} ka {FURN[c]['ru']}" + (f" {deg} degree" if deg else "") + " ghuma do",
                    "ur": f"{R(rid)} کا {FURN[c]['ur']}" + (f" {deg} ڈگری" if deg else "") + " گھما دیں"}[L]
            add(L, text, [gold])
        # ---- refurnish (5)
        for k in range(5):
            rid = rng.choice(["r0", "r1", "r3", "r4", "r5", "r2"])
            text = {"en": rng.choice([f"rearrange the furniture in {R(rid)}", f"give {R(rid)} a new furniture layout"]),
                    "ru": f"{R(rid)} ka furniture naye tareeqe se set karo", "ur": f"{R(rid)} کا فرنیچر نئی ترتیب سے لگائیں"}[L]
            add(L, text, [{"op": "refurnish_room", "room": rid}])
        # ---- materials (10)
        for k in range(10):
            surf = rng.choice(["floor", "wall"])
            mat = rng.choice(["white_marble", "oak_parquet", "grey_tiles", "terrazzo", "grey_carpet"] if surf == "floor"
                             else ["sage_green", "sky_blue", "cream"])
            rid = rng.choice(["all", "r0", "r1", "r3", "r2"])
            where = {"en": "all rooms" if rid == "all" else R(rid), "ru": "saare ghar" if rid == "all" else R(rid),
                     "ur": "پورے گھر" if rid == "all" else R(rid)}[L]
            if L == "en":
                text = f"change the {surf} of {where} to {MATS[mat]['en']}" if surf == "floor" else f"paint the walls of {where} {MATS[mat]['en']}"
            elif L == "ru":
                text = f"{where} ka farsh {MATS[mat]['ru']} kar do" if surf == "floor" else f"{where} ki deewaron ka rang {MATS[mat]['ru']} kar do"
            else:
                text = f"{where} کا فرش {MATS[mat]['ur']} کر دیں" if surf == "floor" else f"{where} کی دیواروں کا رنگ {MATS[mat]['ur']} کر دیں"
            add(L, text, [{"op": "set_material", "room": rid, "surface": surf, "material": mat}])
        # ---- add opening (6)
        for k in range(6):
            rid = rng.choice(["r1", "r3", "r4", "r5", "r2", "r0"])
            kind = rng.choice(["door", "window"]); side = rng.choice(["north", "south", "east", "west"])
            sw = _pick(rng, SIDE[side][L])
            kw = {"door": {"en": "door", "ru": "darwaza", "ur": "دروازہ"}, "window": {"en": "window", "ru": "khirki", "ur": "کھڑکی"}}[kind][L]
            text = {"en": f"add a {kw} on the {sw} wall of {R(rid)}", "ru": f"{R(rid)} ki {sw} deewar mein {kw} bana do",
                    "ur": f"{R(rid)} کی {sw} دیوار میں {kw} بنا دیں"}[L]
            add(L, text, [{"op": "add_opening", "room": rid, "kind": kind, "side": side}])
        # ---- remove opening (4)
        for k in range(4):
            rid = rng.choice(["r1", "r3", "r0", "r2"]); kind = rng.choice(["door", "window"])
            kw = {"door": {"en": "door", "ru": "darwaza", "ur": "دروازہ"}, "window": {"en": "window", "ru": "khirki", "ur": "کھڑکی"}}[kind][L]
            text = {"en": f"remove the {kw} of {R(rid)}", "ru": f"{R(rid)} ki {kw} band kar do", "ur": f"{R(rid)} کی {kw} بند کر دیں"}[L]
            add(L, text, [{"op": "remove_opening", "room": rid, "kind": kind}])
        # ---- wall height (3)
        for k in range(3):
            ft = rng.choice([10, 11, 12])
            text = {"en": f"set the ceiling height to {ft} feet", "ru": f"chhat ki unchai {ft} feet kar do",
                    "ur": f"چھت کی اونچائی {ft} فٹ کر دیں"}[L]
            add(L, text, [{"op": "set_wall_height", "height_m": round(ft * FT, 2)}])
    return out


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/m4"
    os.makedirs(out, exist_ok=True)
    json.dump(demo_house(), open(os.path.join(out, "plan_context.json"), "w"), indent=1, ensure_ascii=False)
    cmds = generate()
    with open(os.path.join(out, "commands.jsonl"), "w") as f:
        for c in cmds:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(cmds), Counter(c["lang"] for c in cmds), Counter(c["gold"][0]["op"] for c in cmds))


if __name__ == "__main__":
    main()
