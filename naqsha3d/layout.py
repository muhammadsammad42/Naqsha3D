"""Furniture layout data (ProcTHOR-10K), room rasterisation and layout metrics for M3 LayoutFormer.

Conventions (shared with the 3D viewer):
  * plan coordinates X (right), Y (down in the image / +z in three.js) in metres;
  * an object is (category, x, y, w, d, angle) where (x,y) is the footprint centre, w the extent along
    the object's local x-axis and d along its local z-axis (front). For angle a (degrees),
    local x -> (cos a, -sin a) and local z -> (sin a, cos a), identical to three.js rotation.y = a.
"""
from __future__ import annotations

import math
import random

import cv2
import numpy as np

RASTER = 64          # room raster resolution
RES = 0.2            # metres per raster pixel (64 px = 12.8 m)


def footprint(o):
    a = math.radians(o["angle"])
    ux = np.array([math.cos(a), -math.sin(a)]); uz = np.array([math.sin(a), math.cos(a)])
    c = np.array([o["x"], o["y"]])
    hw, hd = o["w"] / 2, o["d"] / 2
    return np.array([c - ux * hw - uz * hd, c + ux * hw - uz * hd, c + ux * hw + uz * hd, c - ux * hw + uz * hd])


def room_raster(poly, doors=(), windows=()):
    """3x64x64 float raster of a room given in room-local metres (min corner at 0,0)."""
    r = np.zeros((3, RASTER, RASTER), np.float32)
    s = 1 / RES
    m = np.zeros((RASTER, RASTER), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly) * s * 4).astype(np.int32)], 1, shift=2)
    r[0] = m
    for ch, segs in ((1, doors), (2, windows)):
        mm = np.zeros((RASTER, RASTER), np.uint8)
        for a, b in segs:
            cv2.line(mm, tuple(np.round(np.asarray(a) * s).astype(int)), tuple(np.round(np.asarray(b) * s).astype(int)), 1, 2)
        r[ch] = mm
    return r


def normalise_room(poly, doors, windows, objs):
    poly = np.asarray(poly, float)
    mn = poly.min(0)
    sh = lambda p: (np.asarray(p, float) - mn).tolist()
    return (sh(poly), [(sh(a), sh(b)) for a, b in doors], [(sh(a), sh(b)) for a, b in windows],
            [{**o, "x": o["x"] - mn[0], "y": o["y"] - mn[1]} for o in objs])


def augment_room(room, rng: random.Random):
    """Random dihedral transform (rotation by k*90 deg, optional mirror) of a normalised room sample."""
    k = rng.randrange(4); flip = rng.random() < 0.5
    def T(p):
        x, y = p
        if flip:
            x = -x
        for _ in range(k):
            x, y = -y, x
        return [x, y]
    def Tang(a):
        if flip:
            a = -a
        return (a - 90 * k) % 360   # rotating the frame by +90 (x,y)->(-y,x) turns heading a into a-90
    poly = [T(p) for p in room["poly"]]
    doors = [(T(a), T(b)) for a, b in room["doors"]]
    wins = [(T(a), T(b)) for a, b in room["windows"]]
    objs = [{**o, "x": T((o["x"], o["y"]))[0], "y": T((o["x"], o["y"]))[1], "angle": Tang(o["angle"])} for o in room["objects"]]
    poly, doors, wins, objs = normalise_room(poly, doors, wins, objs)
    return {**room, "poly": poly, "doors": doors, "windows": wins, "objects": objs}


# ---------------------------------------------------------------------------
# ProcTHOR-10K extraction
# ---------------------------------------------------------------------------
def _wall_seg(wall_id):
    # "wall|<room>|x0|z0|x1|z1"
    t = wall_id.split("|")
    return np.array([float(t[2]), float(t[3])]), np.array([float(t[4]), float(t[5])])


def _hole_seg(item):
    p0, p1 = _wall_seg(item["wall0"])
    u = p1 - p0; L = np.linalg.norm(u); u = u / max(L, 1e-6)
    hp = item["holePolygon"]
    a, b = hp[0]["x"], hp[1]["x"]
    return (p0 + u * a).tolist(), (p0 + u * b).tolist()


def extract_procthor(houses, asset_db, min_height_ok=0.3):
    """Turn ProcTHOR houses into a list of room samples with floor-standing objects."""
    from shapely.geometry import Point, Polygon
    aid = {}
    for typ, assets in asset_db.items():
        for a in assets:
            bb = a.get("boundingBox") or {}
            aid[a["assetId"]] = (typ, bb.get("x", 0), bb.get("y", 0), bb.get("z", 0))
    out = []
    for h in houses:
        rooms = {}
        for r in h["rooms"]:
            poly = [(p["x"], p["z"]) for p in r["floorPolygon"]]
            rooms[r["id"]] = {"type": r["roomType"], "poly": poly, "P": Polygon(poly), "doors": [], "windows": [], "objects": []}
        for d in h.get("doors", []):
            try:
                seg = _hole_seg(d)
            except Exception:
                continue
            for k in ("room0", "room1"):
                if d.get(k) in rooms:
                    rooms[d[k]]["doors"].append(seg)
        for w in h.get("windows", []):
            try:
                seg = _hole_seg(w)
            except Exception:
                continue
            if w.get("room0") in rooms:
                rooms[w["room0"]]["windows"].append(seg)
        for o in h.get("objects", []):
            if o["assetId"] not in aid:
                continue
            typ, bx, by, bz = aid[o["assetId"]]
            pos = o["position"]
            if pos["y"] - by / 2 > min_height_ok or bx * bz < 0.01:
                continue  # wall-mounted / tiny
            pt = Point(pos["x"], pos["z"])
            for rid, r in rooms.items():
                if r["P"].contains(pt):
                    r["objects"].append({"category": typ, "x": pos["x"], "y": pos["z"], "w": bx, "d": bz,
                                         "angle": round(o.get("rotation", {}).get("y", 0) / 90) * 90 % 360})
                    break
        for r in rooms.values():
            poly, doors, wins, objs = normalise_room(r["poly"], r["doors"], r["windows"], r["objects"])
            out.append({"type": r["type"], "poly": poly, "doors": doors, "windows": wins, "objects": objs})
    return out


# ---------------------------------------------------------------------------
# Layout metrics
# ---------------------------------------------------------------------------
def layout_stats(poly, objs, overlap_thr=0.1, outside_thr=0.1):
    from shapely.geometry import Polygon
    R = Polygon(poly).buffer(0.02)
    fps = [Polygon(footprint(o)) for o in objs]
    n_out = sum(1 for f in fps if f.area > 0 and f.difference(R).area / f.area > outside_thr)
    n_col = 0; pairs = 0
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            pairs += 1
            inter = fps[i].intersection(fps[j]).area
            if inter / max(min(fps[i].area, fps[j].area), 1e-6) > overlap_thr:
                n_col += 1
    collided = set()
    for i in range(len(fps)):
        for j in range(len(fps)):
            if i != j and fps[i].intersection(fps[j]).area / max(min(fps[i].area, fps[j].area), 1e-6) > overlap_thr:
                collided.add(i)
    return {"n": len(objs), "n_out": n_out, "n_collide_obj": len(collided), "n_pairs": pairs, "n_collide_pairs": n_col}


def render_topdown(poly, objs, categories, size=128, extent=12.8):
    """RGB top-down render used for FID between real and generated layouts."""
    img = np.full((size, size, 3), 255, np.uint8)
    s = size / extent
    cv2.fillPoly(img, [np.round(np.asarray(poly) * s * 4).astype(np.int32)], (200, 200, 200), shift=2)
    rs = np.random.RandomState(0)
    pal = rs.randint(0, 200, (len(categories), 3))
    for o in objs:
        c = pal[categories.index(o["category"])] if o["category"] in categories else (0, 0, 0)
        cv2.fillPoly(img, [np.round(footprint(o) * s * 4).astype(np.int32)], tuple(int(v) for v in c), shift=2)
    return img
