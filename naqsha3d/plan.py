"""The editable plan graph: scaling to metres, room naming, furnishing and the fixed set of edit operations.

Plan graph (all lengths in metres; X to the east, Y to the south, i.e. image "down" = south):
{
  "version": 1, "units": "m", "wall_height": 3.0,
  "walls":    [{"id","a":[x,y],"b":[x,y],"thickness"}],
  "openings": [{"id","type":"door"|"window"|"open" (doorless passage, full height),"wall":<wall id>,"t":<centre distance from a>,"width","height","sill"}],
  "rooms":    [{"id","type","name","polygon":[[x,y],...],"area","floor","wall"}],
  "furniture":[{"id","room","category","x","y","w","d","angle"}],
  "meta": {...}
}
"""
from __future__ import annotations

import copy
import math

import numpy as np

FT = 0.3048

# Pakistani room types are first-class citizens (proposal: local design priors)
ROOM_TYPES = {
    #  type              display name        M3 room type   floor material   wall material
    "bedroom":         ("Bedroom",          "Bedroom",     "oak_parquet",   "warm_white"),
    "living":          ("TV Lounge",        "LivingRoom",  "beige_tiles",   "warm_white"),
    "drawing":         ("Drawing Room",     "LivingRoom",  "white_marble",  "cream"),
    "dining":          ("Dining",           "LivingRoom",  "white_marble",  "cream"),
    "kitchen":         ("Kitchen",          "Kitchen",     "grey_tiles",    "white"),
    "bath":            ("Bathroom",         "Bathroom",    "blue_tiles",    "white_tiles"),
    "entry":           ("Entry",            None,          "white_marble",  "warm_white"),
    "storage":         ("Store",            None,          "concrete",      "white"),
    "garage":          ("Garage",           None,          "concrete",      "white"),
    "car_porch":       ("Car Porch",        None,          "brick_pavers",  "brick"),
    "servant_quarter": ("Servant Quarter",  "Bedroom",     "concrete",      "white"),
    "outdoor":         ("Terrace",          None,          "brick_pavers",  "white"),
    "lawn":            ("Lawn",             None,          "grass",         "brick"),
    "stairs":          ("Stairs",           None,          "white_marble",  "warm_white"),
    "other":           ("Room",             None,          "beige_tiles",   "warm_white"),
}

# Plot presets (feet). 1 marla taken as 225 sq ft (common for private housing schemes).
PLOTS = {"3_marla": (20, 34), "5_marla": (25, 45), "7_marla": (30, 52), "8_marla": (30, 60),
         "10_marla": (35, 65), "1_kanal": (50, 90), "2_kanal": (75, 120)}

DIRS = {"north": np.array([0.0, -1.0]), "south": np.array([0.0, 1.0]),
        "east": np.array([1.0, 0.0]), "west": np.array([-1.0, 0.0])}


# ---------------------------------------------------------------------------
# Construction from the pixel-space vector graph
# ---------------------------------------------------------------------------
# Auto scale. A door is the one element drawn at a near-standard real size, so the median door width is the ruler.
# On 30 CubiCasa test sketches, 0.80 m / median detected door width puts 93% of houses within 20% of their true
# size (median +6%; the best fit is 0.76 m), while the old rule (drawn wall band = 0.23 m) made houses 45-80% of
# their real width, because sketched and predicted wall bands are 2-3x thicker than real walls. The band rule is
# kept as a fallback, recalibrated (0.38 m fitted on the same plans).
DOOR_M = 0.80
WALL_BAND_M = 0.38
# Real wall thickness used for the 3D model and room interiors (Pakistani brick: 9" main walls, 4.5" partitions).
WALL_M, PARTITION_M = 0.23, 0.115


def estimate_scale(g_px, plot=None, width_ft=None):
    pts = np.array([p for w in g_px["walls"] for p in (w["a"], w["b"])]) if g_px["walls"] else np.zeros((2, 2))
    span = np.ptp(pts, 0) + 1e-6
    if width_ft:
        return float(width_ft) * FT / span[0], "known_width"
    if plot and plot in PLOTS:
        a, b = sorted(PLOTS[plot]); lo, hi = sorted(span)
        return math.sqrt((a * FT / lo) * (b * FT / hi)), "plot_" + plot
    doors = [o["width"] for o in g_px.get("openings", []) if o["type"] == "door"]
    if len(doors) >= 2:
        s = DOOR_M / max(float(np.median(doors)), 1.0)
        if 5 <= span.max() * s <= 60:
            return s, "door_width"
    s = WALL_BAND_M / max(g_px.get("wall_thickness_px", 4.0), 1.0)
    if 5 <= span.max() * s <= 60:
        return s, "wall_thickness"
    return 15.0 / span.max(), "default_15m"


def _real_thickness(t_px, t_med):
    """Drawn/predicted wall bands are much thicker than real walls; keep only thick vs thin."""
    return WALL_M if t_px >= 0.75 * t_med else PARTITION_M


def from_pixels(g_px, plot=None, width_ft=None, wall_height=3.0):
    s, how = estimate_scale(g_px, plot, width_ft)
    g = {"version": 1, "units": "m", "wall_height": wall_height, "walls": [], "openings": [], "rooms": [],
         "furniture": [], "meta": {"m_per_px": s, "scale_from": how, "angle": g_px.get("angle", 0.0)}}
    t_med = float(np.median([w["thickness"] for w in g_px["walls"]])) if g_px["walls"] else 1.0
    for i, w in enumerate(g_px["walls"]):
        g["walls"].append({"id": f"w{i}", "a": _r(np.asarray(w["a"]) * s), "b": _r(np.asarray(w["b"]) * s),
                           "thickness": _real_thickness(w["thickness"], t_med)})
    for i, o in enumerate(g_px["openings"]):
        if o["type"] == "open":
            g["openings"].append({"id": f"op{i}", "type": "open", "wall": f"w{o['wall']}", "t": round(o["t"] * s, 3),
                                  "width": round(float(max(o["width"] * s, 0.3)), 3), "height": wall_height, "sill": 0.0})
            continue
        door = o["type"] == "door"
        g["openings"].append({"id": f"{'d' if door else 'win'}{i}", "type": o["type"], "wall": f"w{o['wall']}",
                              "t": round(o["t"] * s, 3), "width": round(float(np.clip(o["width"] * s, 0.5, 3.0)), 3),
                              "height": 2.1 if door else 1.2, "sill": 0.0 if door else 0.9})
    for i, r in enumerate(g_px["rooms"]):
        g["rooms"].append({"id": f"r{i}", "type": r["type"], "polygon": [_r(np.asarray(p) * s) for p in r["polygon"]]})
    _finish_rooms(g)
    if g["walls"] and g["rooms"]:
        # room interiors were cut out between the (too thick) predicted wall bands; re-cut them between real walls
        before = copy.deepcopy(g["rooms"])
        rebuild_rooms(g)
        if len(g["rooms"]) < 0.7 * len(before):  # thinner walls opened gaps and merged rooms: keep the original cut
            g["rooms"] = before
        _finish_rooms(g)
    return g


def _r(p):
    return [round(float(p[0]), 3), round(float(p[1]), 3)]


def _poly_area(poly):
    p = np.asarray(poly, float)
    return float(abs(0.5 * (np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))))


def _finish_rooms(g, keep_names=False):
    """Areas, default materials and human-readable names numbered in reading order."""
    for r in g["rooms"]:
        r["area"] = round(_poly_area(r["polygon"]), 2)
        info = ROOM_TYPES.get(r["type"], ROOM_TYPES["other"])
        r.setdefault("floor", info[2]); r.setdefault("wall", info[3])
    order = sorted(g["rooms"], key=lambda r: (round(np.mean(np.asarray(r["polygon"])[:, 1]) / 2), np.mean(np.asarray(r["polygon"])[:, 0])))
    counts = {}
    for r in order:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    seen = {}
    for r in order:
        if keep_names and r.get("custom_name"):
            continue
        seen[r["type"]] = seen.get(r["type"], 0) + 1
        base = ROOM_TYPES.get(r["type"], ROOM_TYPES["other"])[0]
        r["name"] = f"{base} {seen[r['type']]}" if counts[r["type"]] > 1 else base


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def get(g, kind, ident):
    for e in g[kind]:
        if e["id"] == ident:
            return e
    return None


def find_room(g, ref):
    """Resolve a room reference: id ('r3'), exact name ('Bedroom 2') or type ('kitchen' -> largest)."""
    if ref is None:
        return None
    ref_s = str(ref).strip().lower()
    for r in g["rooms"]:
        if r["id"].lower() == ref_s or r.get("name", "").lower() == ref_s:
            return r
    cands = [r for r in g["rooms"] if r["type"] == ref_s or ROOM_TYPES.get(r["type"], ("",))[0].lower() == ref_s]
    return max(cands, key=lambda r: r["area"]) if cands else None


def wall_geom(w):
    a, b = np.asarray(w["a"], float), np.asarray(w["b"], float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    return a, b, L, u


def opening_segment(g, o):
    w = get(g, "walls", o["wall"])
    a, b, L, u = wall_geom(w)
    return a + u * (o["t"] - o["width"] / 2), a + u * (o["t"] + o["width"] / 2)


def room_side_walls(g, room, side, tol=0.12):
    """Walls bounding `room` on the given compass side."""
    P = np.asarray(room["polygon"], float)
    d = DIRS[side]
    ext = (P @ d).max()  # extreme coordinate of the room in that direction
    lo, hi = _perp_extent(P, d)
    out = []
    for w in g["walls"]:
        a, b, L, u = wall_geom(w)
        if abs(u @ d) > 0.2:  # wall must run perpendicular to the direction
            continue
        c = (a @ d + b @ d) / 2
        if abs(c - (ext + w["thickness"] / 2)) <= w["thickness"] / 2 + tol:
            s0, s1 = sorted((a @ _perp(d), b @ _perp(d)))
            if s1 > lo + 0.05 and s0 < hi - 0.05:
                out.append(w)
    return out


def _perp(d):
    return np.array([-d[1], d[0]])


def _perp_extent(P, d):
    q = P @ _perp(d)
    return q.min(), q.max()


def neighbour_across(g, room, side, probe=0.6):
    P = np.asarray(room["polygon"], float)
    d = DIRS[side]
    lo, hi = _perp_extent(P, d)
    mid = _perp(d) * (lo + hi) / 2 + d * ((P @ d).max() + probe)
    from shapely.geometry import Point, Polygon
    for r in g["rooms"]:
        if r is not room and Polygon(r["polygon"]).buffer(0.05).contains(Point(*mid)):
            return r
    return None


# ---------------------------------------------------------------------------
# Re-deriving rooms after wall edits
# ---------------------------------------------------------------------------
def rebuild_rooms(g, res=0.05):
    from shapely.geometry import Polygon
    from .vectorize import rooms_from_walls
    pts = np.array([p for w in g["walls"] for p in (w["a"], w["b"])])
    mn = pts.min(0) - 1.0; mx = pts.max(0) + 1.0
    shape = (int((mx[1] - mn[1]) / res) + 1, int((mx[0] - mn[0]) / res) + 1)
    new = rooms_from_walls(g["walls"], shape, scale=1 / res, origin=mn, min_area_px=int(0.8 / res ** 2))
    old = [(r, Polygon(r["polygon"]).buffer(0)) for r in g["rooms"]]
    used = set(); rooms = []
    next_id = max([int(r["id"][1:]) for r in g["rooms"]] + [-1]) + 1
    for poly, _, _ in new:
        P = Polygon(poly).buffer(0)
        best, bo = None, 0.0
        for r, Q in old:
            if r["id"] in used:
                continue
            ov = P.intersection(Q).area
            if ov > bo:
                best, bo = r, ov
        if best is not None and bo > 0.3 * min(P.area, Polygon(best["polygon"]).area):
            used.add(best["id"])
            nr = {**best, "polygon": [_r(p) for p in poly]}
        else:
            nr = {"id": f"r{next_id}", "type": "other", "polygon": [_r(p) for p in poly]}; next_id += 1
        rooms.append(nr)
    g["rooms"] = rooms
    alive = {r["id"] for r in rooms}
    g["furniture"] = [f for f in g["furniture"] if f["room"] in alive]
    _finish_rooms(g, keep_names=True)
    _drop_outside_furniture(g)


def _drop_outside_furniture(g):
    from shapely.geometry import Polygon
    from .layout import footprint
    keep = []
    polys = {r["id"]: Polygon(r["polygon"]).buffer(0.05) for r in g["rooms"]}
    for f in g["furniture"]:
        F = Polygon(footprint(f))
        P = polys.get(f["room"])
        if P is not None and F.area > 0 and F.difference(P).area / F.area < 0.2:
            keep.append(f)
    g["furniture"] = keep


# ---------------------------------------------------------------------------
# Furnishing with M3
# ---------------------------------------------------------------------------
def room_openings_local(g, room, kind, tol=0.35):
    from shapely.geometry import LineString, Polygon
    P = Polygon(room["polygon"]).exterior
    segs = []
    kinds = (kind, "open") if kind == "door" else (kind,)  # keep open passages clear like doors
    for o in g["openings"]:
        if o["type"] not in kinds:
            continue
        a, b = opening_segment(g, o)
        if P.distance(LineString([a, b])) <= tol:
            segs.append((a, b))
    return segs


def furnish_room(g, room, model, vocab, seed=0, device="cpu"):
    from .furnish import sample_layout
    m3_type = ROOM_TYPES.get(room["type"], ROOM_TYPES["other"])[1]
    g["furniture"] = [f for f in g["furniture"] if f["room"] != room["id"]]
    if m3_type is None or model is None:
        return []
    P = np.asarray(room["polygon"], float)
    mn = P.min(0)
    if np.ptp(P, 0).max() > 12.6:
        return []
    loc = lambda segs: [((np.asarray(a) - mn).tolist(), (np.asarray(b) - mn).tolist()) for a, b in segs]
    objs = sample_layout(model, vocab, m3_type, (P - mn).tolist(), loc(room_openings_local(g, room, "door")),
                         loc(room_openings_local(g, room, "window")), constraints=True, seed=seed, device=device)
    nid = _next_num(g["furniture"], "f")
    out = []
    for k, o in enumerate(objs):
        f = {"id": f"f{nid + k}", "room": room["id"], "category": o["category"], "x": round(o["x"] + mn[0], 3),
             "y": round(o["y"] + mn[1], 3), "w": round(o["w"], 3), "d": round(o["d"], 3), "angle": o["angle"]}
        out.append(f)
    g["furniture"].extend(out)
    return out


def furnish_all(g, model, vocab, seed=0, device="cpu"):
    for i, r in enumerate(g["rooms"]):
        furnish_room(g, r, model, vocab, seed=seed + i, device=device)


def _next_num(items, prefix):
    nums = [int(x["id"][len(prefix):]) for x in items if x["id"].startswith(prefix) and x["id"][len(prefix):].isdigit()]
    return max(nums + [-1]) + 1


# ---------------------------------------------------------------------------
# Edit operations (the fixed tool set exposed to the M4 EditAgent)
# ---------------------------------------------------------------------------
EDIT_OPS = {
    "resize_room": "Grow (delta_m>0) or shrink (delta_m<0) a room by moving the wall on one side. args: room, side?, delta_m?",
    "set_room_type": "Change the type of a room. args: room, type",
    "rename_room": "Give a room a custom name. args: room, name",
    "add_furniture": "Add an item of furniture to a room. args: room, category",
    "remove_furniture": "Remove furniture from a room. args: room, category? (all furniture if omitted)",
    "move_furniture": "Move furniture in a direction. args: room, category, direction, distance_m?",
    "rotate_furniture": "Rotate furniture. args: room, category, degrees",
    "refurnish_room": "Generate a new furniture layout for a room with M3. args: room",
    "set_material": "Change the floor or wall finish. args: room ('all' for every room), surface (floor|wall), material",
    "add_opening": "Add a door or window on a side of a room. args: room, kind (door|window), side, width_m?",
    "remove_opening": "Remove a door or window on a side of a room. args: room, kind, side?",
    "set_wall_height": "Change the storey height. args: height_m",
}
SIDES = list(DIRS)


class EditError(ValueError):
    pass


def apply_edit(g, op, m3=None, seed=0):
    """Apply one edit operation (dict with key 'op'); returns (new_graph, message)."""
    g = copy.deepcopy(g)
    name = op.get("op")
    room = find_room(g, op.get("room")) if op.get("room") not in (None, "all") else None
    if name in ("resize_room", "set_room_type", "rename_room", "add_furniture", "remove_furniture", "move_furniture",
                "rotate_furniture", "refurnish_room", "add_opening", "remove_opening") and room is None:
        raise EditError(f"unknown room {op.get('room')!r}")

    if name == "resize_room":
        delta = float(op.get("delta_m", 0.6))
        side = op.get("side") or _auto_side(g, room, delta)
        if side not in DIRS:
            raise EditError(f"bad side {side}")
        walls = room_side_walls(g, room, side)
        if not walls:
            raise EditError(f"no wall found on the {side} side of {room['name']}")
        d = DIRS[side] * delta
        old_lines = [(wall_geom(w)[0] @ DIRS[side]) for w in walls]
        moved = {w["id"] for w in walls}
        # where a moved wall continues collinearly into a wall that stays, insert a jog (connector) wall
        nid = _next_num(g["walls"], "w")
        connectors = set()
        for w in walls:
            a, b, L, u = wall_geom(w)
            for E in (a, b):
                for o in g["walls"]:
                    if o["id"] in moved:
                        continue
                    oa, ob, oL, ou = wall_geom(o)
                    if abs(abs(ou @ u) - 1) > 1e-3:
                        continue
                    if min(np.linalg.norm(oa - E), np.linalg.norm(ob - E)) <= max(w["thickness"], o["thickness"]) / 2 + 0.05:
                        g["walls"].append({"id": f"w{nid}", "a": _r(E), "b": _r(E + d), "thickness": w["thickness"]})
                        connectors.add(f"w{nid}"); nid += 1
                        break
        for w in walls:
            w["a"] = _r(np.asarray(w["a"]) + d); w["b"] = _r(np.asarray(w["b"]) + d)
        # perpendicular walls that end on a moved wall follow it
        for w in g["walls"]:
            if w["id"] in moved or w["id"] in connectors:
                continue
            a, b, L, u = wall_geom(w)
            if abs(u @ DIRS[side]) < 0.8:
                continue
            for key in ("a", "b"):
                p = np.asarray(w[key], float)
                for mw, line in zip(walls, old_lines):
                    ma, mb, ML, mu = wall_geom(mw)
                    along = (p - (ma - d)) @ mu
                    if abs(p @ DIRS[side] - line) <= mw["thickness"] / 2 + 0.12 and -0.15 <= along <= ML + 0.15:
                        w[key] = _r(p + d)
                        break
        # furniture standing against the moved wall moves with it
        P = np.asarray(room["polygon"], float); ext = (P @ DIRS[side]).max()
        for f in g["furniture"]:
            if f["room"] == room["id"] and abs((np.array([f["x"], f["y"]]) @ DIRS[side]) + max(f["w"], f["d"]) / 2 - ext) < 0.4:
                f["x"] = round(f["x"] + d[0], 3); f["y"] = round(f["y"] + d[1], 3)
        rid = room["id"]
        rebuild_rooms(g)
        nr = get(g, "rooms", rid)
        verb = "enlarged" if delta > 0 else "reduced"
        return g, f"{room['name']} {verb} by {abs(delta):.2f} m on the {side} side" + (f" (now {nr['area']:.1f} m²)" if nr else "")

    if name == "set_room_type":
        t = str(op.get("type", "")).lower().replace(" ", "_")
        if t not in ROOM_TYPES:
            raise EditError(f"unknown room type {t!r}")
        room["type"] = t; room.pop("custom_name", None)
        info = ROOM_TYPES[t]; room["floor"], room["wall"] = info[2], info[3]
        _finish_rooms(g, keep_names=True)
        if m3 is not None:
            furnish_room(g, room, *m3, seed=seed)
        else:
            g["furniture"] = [f for f in g["furniture"] if f["room"] != room["id"]]
        return g, f"{room['id']} is now a {info[0]}"

    if name == "rename_room":
        room["name"] = str(op.get("name", room["name"]))[:40]; room["custom_name"] = True
        return g, f"renamed to {room['name']}"

    if name == "add_furniture":
        cat = op.get("category")
        f = _place_item(g, room, cat)
        if f is None:
            raise EditError(f"no free space for {cat} in {room['name']}")
        return g, f"added {cat} to {room['name']}"

    if name == "remove_furniture":
        cat = op.get("category")
        before = len(g["furniture"])
        g["furniture"] = [f for f in g["furniture"] if not (f["room"] == room["id"] and (cat is None or f["category"].lower() == str(cat).lower()))]
        n = before - len(g["furniture"])
        if n == 0:
            raise EditError(f"no {cat or 'furniture'} in {room['name']}")
        return g, f"removed {n} item(s) from {room['name']}"

    if name in ("move_furniture", "rotate_furniture"):
        items = [f for f in g["furniture"] if f["room"] == room["id"] and f["category"].lower() == str(op.get("category", "")).lower()]
        if not items:
            raise EditError(f"no {op.get('category')} in {room['name']}")
        f = max(items, key=lambda f: f["w"] * f["d"])
        if name == "move_furniture":
            dvec = DIRS.get(op.get("direction"))
            if dvec is None:
                raise EditError("direction must be north/south/east/west")
            dist = float(op.get("distance_m", 0.5))
            f["x"] = round(f["x"] + dvec[0] * dist, 3); f["y"] = round(f["y"] + dvec[1] * dist, 3)
            _clamp_into_room(f, room)
            return g, f"moved {f['category']} {op.get('direction')}"
        f["angle"] = (f["angle"] + float(op.get("degrees", 90))) % 360
        _clamp_into_room(f, room)
        return g, f"rotated {f['category']}"

    if name == "refurnish_room":
        if m3 is None:
            raise EditError("furniture model (M3) not loaded")
        objs = furnish_room(g, room, *m3, seed=seed)
        return g, f"new layout with {len(objs)} items for {room['name']}"

    if name == "set_material":
        surf = op.get("surface", "floor")
        if surf not in ("floor", "wall"):
            raise EditError("surface must be floor or wall")
        targets = g["rooms"] if op.get("room") in (None, "all") else [find_room(g, op["room"])]
        if None in targets:
            raise EditError(f"unknown room {op.get('room')!r}")
        for r in targets:
            r[surf] = str(op.get("material"))
        return g, f"{surf} set to {op.get('material')}"

    if name == "add_opening":
        kind = op.get("kind", "door"); side = op.get("side")
        if side not in DIRS:
            raise EditError("side must be north/south/east/west")
        walls = room_side_walls(g, room, side)
        if not walls:
            raise EditError(f"no wall on the {side} side of {room['name']}")
        w = max(walls, key=lambda w: wall_geom(w)[2])
        a, b, L, u = wall_geom(w)
        width = float(op.get("width_m", 0.9 if kind == "door" else 1.2))
        P = np.asarray(room["polygon"], float)
        lo, hi = sorted(((P - a) @ u).min(keepdims=True).tolist() + ((P - a) @ u).max(keepdims=True).tolist())
        t = float(np.clip((max(lo, 0) + min(hi, L)) / 2, width / 2, L - width / 2))
        nid = _next_num([o for o in g["openings"] if o["type"] == kind], "d" if kind == "door" else "win")
        g["openings"].append({"id": f"{'d' if kind == 'door' else 'win'}{nid}x", "type": kind, "wall": w["id"], "t": round(t, 3),
                              "width": width, "height": 2.1 if kind == "door" else 1.2, "sill": 0.0 if kind == "door" else 0.9})
        return g, f"added a {kind} on the {side} side of {room['name']}"

    if name == "remove_opening":
        kind = op.get("kind", "door"); side = op.get("side")
        sides = [side] if side else SIDES
        wall_ids = {w["id"] for s in sides for w in room_side_walls(g, room, s)}
        from shapely.geometry import LineString, Polygon
        P = Polygon(room["polygon"])
        cands = [o for o in g["openings"] if o["type"] == kind and o["wall"] in wall_ids
                 and P.exterior.distance(LineString(opening_segment(g, o))) < 0.4]
        if not cands:
            raise EditError(f"no {kind} found on that side of {room['name']}")
        g["openings"] = [o for o in g["openings"] if o["id"] != cands[0]["id"]]
        return g, f"removed a {kind} from {room['name']}"

    if name == "set_wall_height":
        h = float(op.get("height_m", 3.0))
        if not 2.2 <= h <= 6:
            raise EditError("height must be between 2.2 and 6 m")
        g["wall_height"] = h
        return g, f"wall height set to {h:.2f} m"

    raise EditError(f"unknown operation {name!r}")


def _auto_side(g, room, delta):
    """Pick the side to move: take space from (or give to) the largest neighbouring room, else an outside wall."""
    best, bs = None, -1.0
    for s in SIDES:
        if not room_side_walls(g, room, s):
            continue
        nb = neighbour_across(g, room, s)
        score = nb["area"] if nb is not None and nb["type"] not in ("bath",) else 0.5
        if score > bs:
            best, bs = s, score
    return best or "east"


# default footprints (w, d in metres) for items users ask for by name
ITEM_SIZES = {"Bed": (1.6, 2.0), "Sofa": (2.0, 0.9), "ArmChair": (0.8, 0.8), "DiningTable": (1.6, 0.9),
              "Chair": (0.45, 0.5), "CoffeeTable": (1.0, 0.6), "SideTable": (0.5, 0.5), "Dresser": (1.2, 0.5),
              "Desk": (1.2, 0.6), "TVStand": (1.5, 0.45), "FloorLamp": (0.4, 0.4), "Toilet": (0.45, 0.7),
              "Bathtub": (1.7, 0.75), "Fridge": (0.75, 0.7), "CounterTop": (1.8, 0.6), "Shelf": (1.0, 0.4),
              "HousePlant": (0.45, 0.45), "Stool": (0.4, 0.4), "Sink": (0.6, 0.5), "GarbageCan": (0.35, 0.35),
              "Wardrobe": (1.5, 0.6), "ShelvingUnit": (1.0, 0.4)}


def _place_item(g, room, cat):
    """Rule-based placement of a single requested item: against a wall, without collisions."""
    from shapely.geometry import Polygon
    from .layout import footprint
    w, d = ITEM_SIZES.get(cat, (0.8, 0.6))
    R = Polygon(room["polygon"])
    placed = [Polygon(footprint(f)) for f in g["furniture"] if f["room"] == room["id"]]
    P = np.asarray(room["polygon"], float)
    mn, mx = P.min(0), P.max(0)
    # candidate positions: back against a wall, front (+local z) facing into the room, then the centre
    cands = []
    for t in np.linspace(0.15, 0.85, 8):
        cands += [({"x": mn[0] + t * (mx[0] - mn[0]), "y": mn[1] + d / 2 + 0.05, "angle": 0}),
                  ({"x": mn[0] + t * (mx[0] - mn[0]), "y": mx[1] - d / 2 - 0.05, "angle": 180}),
                  ({"x": mn[0] + d / 2 + 0.05, "y": mn[1] + t * (mx[1] - mn[1]), "angle": 90}),
                  ({"x": mx[0] - d / 2 - 0.05, "y": mn[1] + t * (mx[1] - mn[1]), "angle": 270})]
    cands.append({"x": (mn[0] + mx[0]) / 2, "y": (mn[1] + mx[1]) / 2, "angle": 0})
    for c in cands:
        f = {"category": cat, "w": w, "d": d, **c}
        F = Polygon(footprint(f))
        if F.difference(R).area / F.area > 0.02:
            continue
        if any(F.intersection(p).area > 0.01 for p in placed):
            continue
        f = {"id": f"f{_next_num(g['furniture'], 'f')}", "room": room["id"], **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()}}
        g["furniture"].append(f)
        return f
    return None


def _clamp_into_room(f, room):
    from shapely.geometry import Polygon
    from .layout import footprint
    R = Polygon(room["polygon"])
    for _ in range(20):
        F = Polygon(footprint(f))
        if F.difference(R).area / max(F.area, 1e-6) < 0.02:
            return
        c = np.array(R.centroid.coords[0]); p = np.array([f["x"], f["y"]])
        p = p + (c - p) * 0.15
        f["x"], f["y"] = round(float(p[0]), 3), round(float(p[1]), 3)
