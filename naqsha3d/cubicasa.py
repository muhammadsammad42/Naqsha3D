"""CubiCasa5K SVG annotation parsing, normalisation and label rasterisation.

An annotation ("ann") is a plain dict that is JSON serialisable:
    {"W","H": canvas size,
     "walls":    [{"poly": [[x,y],...], "external": bool}],
     "openings": [{"type": "door"|"window", "poly": [[x,y],...]}],
     "rooms":    [{"cls": str, "label": int, "poly": [[x,y],...]}],
     "railings": [{"poly": [...]}],
     "furniture":[{"cls": str, "poly": [4 pts], "cx","cy","w","d","angle"}]}
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

# ---------------------------------------------------------------------------
# Class definitions
# ---------------------------------------------------------------------------
ROOM_CLASSES = ["background", "outdoor", "wall", "kitchen", "living", "bedroom",
                "bath", "entry", "railing", "storage", "garage", "other"]
ICON_CLASSES = ["background", "window", "door"]

# CubiCasa space names -> our room label (follows the CubiCasa5K reference mapping)
_SPACE_MAP = {
    "Outdoor": 1, "Kitchen": 3, "LivingRoom": 4, "Dining": 4, "EatingArea": 4, "Lounge": 4,
    "Bedroom": 5, "Bath": 6, "Sauna": 6, "Entry": 7, "DraughtLobby": 7, "HallWay": 7,
    "Storage": 9, "Closet": 9, "DressingRoom": 9, "Garage": 10, "CarPort": 10,
}


def space_label(cls_attr: str) -> tuple[str, int]:
    toks = cls_attr.split()
    name = toks[1] if len(toks) > 1 else "Undefined"
    return name, _SPACE_MAP.get(name, 11)


# ---------------------------------------------------------------------------
# SVG parsing
# ---------------------------------------------------------------------------
_NS = "{http://www.w3.org/2000/svg}"


def _parse_transform(t: str | None) -> np.ndarray:
    m = np.eye(3)
    if not t:
        return m
    for kind, args in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", t):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        if kind == "matrix" and len(v) == 6:
            a, b, c, d, e, f = v
            mm = np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        elif kind == "translate":
            mm = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif kind == "scale":
            sx = v[0]; sy = v[1] if len(v) > 1 else sx
            mm = np.diag([sx, sy, 1.0])
        elif kind == "rotate":
            r = math.radians(v[0]); c_, s_ = math.cos(r), math.sin(r)
            mm = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]])
            if len(v) == 3:
                tx, ty = v[1], v[2]
                mm = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]]) @ mm @ np.array([[1, 0, -tx], [0, 1, -ty], [0, 0, 1]])
        else:
            continue
        m = m @ mm
    return m


def _points(el) -> np.ndarray | None:
    p = el.get("points")
    if not p:
        return None
    v = [float(x) for x in re.split(r"[\s,]+", p.strip()) if x]
    if len(v) < 6:
        return None
    pts = np.array(v[: len(v) // 2 * 2]).reshape(-1, 2)
    # drop duplicated closing point
    if len(pts) > 3 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    return pts


def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h = np.c_[pts, np.ones(len(pts))]
    return (h @ m.T)[:, :2]


def _first_poly(g, m):
    for ch in g:
        if ch.tag == _NS + "polygon":
            p = _points(ch)
            if p is not None:
                return _apply(m, p)
    return None


def _boundary_poly(g, m):
    for ch in g.iter(_NS + "g"):
        if (ch.get("class") or "").strip() == "BoundaryPolygon":
            for pe in ch.iter(_NS + "polygon"):
                p = _points(pe)
                if p is not None:
                    return _apply(m @ _parse_transform(ch.get("transform")), p)
    return None


def parse_svg(path: str) -> dict:
    root = ET.parse(path).getroot()
    W = float(root.get("width", 0) or 0)
    H = float(root.get("height", 0) or 0)
    ann = {"W": W, "H": H, "walls": [], "openings": [], "rooms": [], "railings": [], "furniture": []}

    def walk(el, m):
        for ch in el:
            if ch.tag != _NS + "g":
                continue
            cm = m @ _parse_transform(ch.get("transform"))
            cls = (ch.get("class") or "").strip()
            first = cls.split()[0] if cls else ""
            if first == "Wall":
                p = _first_poly(ch, cm)
                if p is not None:
                    ann["walls"].append({"poly": p.tolist(), "external": "External" in cls})
                walk(ch, cm)  # openings are nested inside walls
                continue
            if first in ("Door", "Window"):
                p = _first_poly(ch, cm)
                if p is not None:
                    ann["openings"].append({"type": first.lower(), "poly": p.tolist()})
                continue
            if first == "Space":
                p = _first_poly(ch, cm)
                if p is not None and len(p) >= 3:
                    name, lab = space_label(cls)
                    ann["rooms"].append({"cls": name, "label": lab, "poly": p.tolist()})
                walk(ch, cm)
                continue
            if first == "Railing":
                p = _first_poly(ch, cm)
                if p is not None:
                    ann["railings"].append({"poly": p.tolist()})
                continue
            if first == "FixedFurniture":
                toks = cls.split()
                name = toks[-1] if len(toks) > 1 else "Unknown"
                p = _boundary_poly(ch, cm)
                if p is not None and len(p) >= 4:
                    ann["furniture"].append(_furn_from_poly(name, p[:4]))
                continue
            walk(ch, cm)

    walk(root, np.eye(3))
    return ann


def _furn_from_poly(name, p):
    p = np.asarray(p, float)
    c = p.mean(0)
    e1 = p[1] - p[0]
    e2 = p[3] - p[0]
    w = float(np.linalg.norm(e1)); d = float(np.linalg.norm(e2))
    ang = float(math.atan2(e1[1], e1[0]))
    return {"cls": name, "poly": p.tolist(), "cx": float(c[0]), "cy": float(c[1]),
            "w": w, "d": d, "angle": ang}


# ---------------------------------------------------------------------------
# Normalisation to a square canvas
# ---------------------------------------------------------------------------
def content_bbox(ann: dict) -> tuple[float, float, float, float]:
    pts = [np.asarray(w["poly"]) for w in ann["walls"]] + [np.asarray(r["poly"]) for r in ann["rooms"]]
    if not pts:
        return 0, 0, ann["W"], ann["H"]
    a = np.concatenate(pts, 0)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def normalise(ann: dict, size: int = 512, margin: float = 0.04):
    """Return (new_ann, affine 2x3) mapping svg coordinates into a size x size canvas."""
    x0, y0, x1, y1 = content_bbox(ann)
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    s = size * (1 - 2 * margin) / max(bw, bh)
    ox = (size - bw * s) / 2 - x0 * s
    oy = (size - bh * s) / 2 - y0 * s
    A = np.array([[s, 0, ox], [0, s, oy]])
    return transform_ann(ann, A, size, size), A


def transform_ann(ann: dict, A: np.ndarray, W: int, H: int) -> dict:
    A = np.asarray(A, float)
    s = math.sqrt(abs(np.linalg.det(A[:, :2])))

    def tp(p):
        p = np.asarray(p, float)
        return (p @ A[:, :2].T + A[:, 2]).tolist()

    out = {"W": W, "H": H, "scale": ann.get("scale", 1.0) * s}
    out["walls"] = [{**w, "poly": tp(w["poly"])} for w in ann["walls"]]
    out["openings"] = [{**o, "poly": tp(o["poly"])} for o in ann["openings"]]
    out["rooms"] = [{**r, "poly": tp(r["poly"])} for r in ann["rooms"]]
    out["railings"] = [{**r, "poly": tp(r["poly"])} for r in ann.get("railings", [])]
    out["furniture"] = [_furn_from_poly(f["cls"], tp(f["poly"])) for f in ann.get("furniture", [])]
    return out


# ---------------------------------------------------------------------------
# Label rasterisation
# ---------------------------------------------------------------------------
def rasterise(ann: dict):
    """Room/wall label map (uint8), icon map (uint8) and junction points (N,2)."""
    import cv2
    W, H = int(ann["W"]), int(ann["H"])
    room = np.zeros((H, W), np.uint8)
    # larger rooms first so that nested small spaces stay visible
    rooms = sorted(ann["rooms"], key=lambda r: -abs(_area(r["poly"])))
    for r in rooms:
        cv2.fillPoly(room, [_ip(r["poly"])], int(r["label"]))
    for r in ann.get("railings", []):
        cv2.fillPoly(room, [_ip(r["poly"])], 8)
    for w in ann["walls"]:
        cv2.fillPoly(room, [_ip(w["poly"])], 2)
    icon = np.zeros((H, W), np.uint8)
    for o in ann["openings"]:
        cv2.fillPoly(icon, [_ip(o["poly"])], 1 if o["type"] == "window" else 2)
    return room, icon, wall_junctions(ann)


def wall_junctions(ann: dict) -> np.ndarray:
    """Corners of the union of wall polygons (targets for the junction heatmap head)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = []
    for w in ann["walls"]:
        try:
            p = Polygon(w["poly"])
            if not p.is_valid:
                p = p.buffer(0)
            if p.area > 0:
                polys.append(p)
        except Exception:
            pass
    if not polys:
        return np.zeros((0, 2))
    u = unary_union(polys).simplify(1.0)
    geoms = getattr(u, "geoms", [u])
    pts = []
    for g in geoms:
        if g.geom_type != "Polygon":
            continue
        for ring in [g.exterior, *g.interiors]:
            c = np.asarray(ring.coords)[:-1]
            n = len(c)
            for i in range(n):
                a, b, d = c[i - 1], c[i], c[(i + 1) % n]
                v1, v2 = a - b, d - b
                den = np.linalg.norm(v1) * np.linalg.norm(v2)
                if den < 1e-6:
                    continue
                if abs(np.dot(v1, v2) / den) < 0.95:  # real corner, not a collinear vertex
                    pts.append(b)
    return np.asarray(pts).reshape(-1, 2)


def junction_heatmap(pts: np.ndarray, H: int, W: int, sigma: float = 2.0) -> np.ndarray:
    hm = np.zeros((H, W), np.float32)
    r = int(3 * sigma)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)).astype(np.float32)
    for x, y in np.asarray(pts).reshape(-1, 2):
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - r), min(W, xi + r + 1)
        y0, y1 = max(0, yi - r), min(H, yi + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        gx0, gy0 = x0 - (xi - r), y0 - (yi - r)
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g[gy0:gy0 + y1 - y0, gx0:gx0 + x1 - x0])
    return hm


def _ip(p):
    return np.round(np.asarray(p)).astype(np.int32).reshape(-1, 1, 2)


def _area(p):
    p = np.asarray(p)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def load_image_normalised(img_path: str, A: np.ndarray, size: int = 512) -> np.ndarray:
    """Warp the original CubiCasa raster into the normalised canvas (white padding)."""
    import cv2
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    A = np.asarray(A, np.float64)
    s = A[0, 0]
    if s < 1:  # area-downsample first to avoid aliasing of thin lines, then translate
        h, w = img.shape[:2]
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        A = np.array([[nw / w, 0, 0], [0, nh / h, 0]]) * 0 + np.array([[1.0, 0, A[0, 2]], [0, 1.0, A[1, 2]]])
        A[0, 0] = s * w / nw; A[1, 1] = s * h / nh
    return cv2.warpAffine(img, A, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
