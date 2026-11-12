"""Rendering of annotations into (a) canonical clean plans and (b) synthetic hand sketches.

Both renderers share the same door geometry so that M1 (sketch -> clean plan) learns a
deterministic mapping. All coordinates are in canvas pixels.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .cubicasa import _ip


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def rect_axes(poly):
    """Approximate a (near) rectangle by centre, long-axis unit vector, length and thickness."""
    p = np.asarray(poly, np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(p)
    a = math.radians(ang)
    u = np.array([math.cos(a), math.sin(a)])
    if w < h:
        w, h = h, w
        u = np.array([-u[1], u[0]])
    return np.array([cx, cy]), u, float(w), float(h)


def door_geometry(poly):
    """Hinge point, closed-leaf end point and open-leaf end point for a door opening."""
    c, u, L, t = rect_axes(poly)
    n = np.array([-u[1], u[0]])
    # deterministic swing side: towards the canvas centre-ish (+n if n points "down/right")
    s = 1.0 if (n[0] + n[1]) >= 0 else -1.0
    hinge = c - u * L / 2 + n * s * t / 2
    closed_end = c + u * L / 2 + n * s * t / 2
    open_end = hinge + n * s * L
    return hinge, closed_end, open_end, L


def _arc_points(center, p_from, p_to, n=16):
    a0 = math.atan2(p_from[1] - center[1], p_from[0] - center[0])
    a1 = math.atan2(p_to[1] - center[1], p_to[0] - center[0])
    d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    r = np.linalg.norm(np.asarray(p_from) - center)
    ts = np.linspace(0, 1, n)
    return np.stack([center[0] + r * np.cos(a0 + d * ts), center[1] + r * np.sin(a0 + d * ts)], 1)


def wall_union(ann, cut_doors=True, cut_windows=False):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    def P(p):
        g = Polygon(p)
        return g if g.is_valid else g.buffer(0)
    walls = [P(w["poly"]) for w in ann["walls"] if len(w["poly"]) >= 3]
    u = unary_union([w for w in walls if not w.is_empty])
    cuts = [P(o["poly"]).buffer(0.5) for o in ann["openings"]
            if (o["type"] == "door" and cut_doors) or (o["type"] == "window" and cut_windows)]
    if cuts:
        u = u.difference(unary_union(cuts))
    return u


def _rings(geom):
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon" or g.is_empty:
            continue
        out.append(np.asarray(g.exterior.coords))
        out.extend(np.asarray(i.coords) for i in g.interiors)
    return out


# ---------------------------------------------------------------------------
# Canonical clean plan (target of M1, input domain of M2)
# ---------------------------------------------------------------------------
def render_clean(ann, size=None) -> np.ndarray:
    """Grayscale uint8 image: black walls, window and door symbols, white background."""
    W, H = int(ann["W"]), int(ann["H"])
    img = np.full((H, W), 255, np.uint8)
    for w in ann["walls"]:
        cv2.fillPoly(img, [_ip(w["poly"])], 0, lineType=cv2.LINE_AA)
    for r in ann.get("railings", []):
        cv2.polylines(img, [_ip(r["poly"])], True, 90, 1, cv2.LINE_AA)
    for o in ann["openings"]:
        if o["type"] == "window":
            cv2.fillPoly(img, [_ip(o["poly"])], 255)
            cv2.polylines(img, [_ip(o["poly"])], True, 0, 1, cv2.LINE_AA)
            c, u, L, t = rect_axes(o["poly"])
            a, b = c - u * L / 2, c + u * L / 2
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 0, 1, cv2.LINE_AA)
        else:
            cv2.fillPoly(img, [_ip(o["poly"])], 255)
            hinge, closed_end, open_end, L = door_geometry(o["poly"])
            cv2.line(img, tuple(np.round(hinge).astype(int)), tuple(np.round(open_end).astype(int)), 0, 1, cv2.LINE_AA)
            arc = _arc_points(hinge, open_end, closed_end)
            cv2.polylines(img, [np.round(arc).astype(np.int32).reshape(-1, 1, 2)], False, 110, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Synthetic hand sketches (input of M1)
# ---------------------------------------------------------------------------
class SketchStyle:
    def __init__(self, rng: np.random.Generator):
        r = rng
        self.wall_mode = r.choice(["outline", "outline", "poche", "single"], p=[0.35, 0.15, 0.25, 0.25])
        self.width = r.uniform(0.8, 2.6)
        self.wobble = r.uniform(0.0, 1.6)
        self.overshoot = r.uniform(0, 7)
        self.retrace = r.uniform(0, 0.5)
        self.break_p = r.uniform(0, 0.12)
        self.ink = r.uniform(0.55, 1.0)
        self.door_arc_p = r.uniform(0.4, 1.0)
        self.labels = r.random() < 0.6
        self.furniture_doodles = r.random() < 0.4
        self.dims = r.random() < 0.3
        self.grid = r.random() < 0.25
        self.hatch_spacing = r.uniform(3, 7)
        self.pen = r.random() < 0.3  # pen (bluish/black ink) vs pencil (graphite)


def _stroke(ink, p0, p1, st: SketchStyle, rng, width=None, value=1.0):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 0.5:
        return
    u = d / L; n = np.array([-u[1], u[0]])
    # overshoot / undershoot at both ends
    e0 = rng.uniform(-1.5, st.overshoot); e1 = rng.uniform(-1.5, st.overshoot)
    a = p0 - u * e0; b = p1 + u * e1
    # slight angular error
    ang = rng.normal(0, 0.006)
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    mid = (a + b) / 2
    a = mid + rot @ (a - mid); b = mid + rot @ (b - mid)
    k = max(2, int(L / 12) + 2)
    ts = np.linspace(0, 1, k)
    off = np.cumsum(rng.normal(0, st.wobble * 0.5, k)); off -= np.linspace(off[0], off[-1], k)
    off += rng.normal(0, st.wobble * 0.3, k)
    pts = a[None] + (b - a)[None] * ts[:, None] + n[None] * off[:, None]
    w = width if width is not None else st.width
    segs = [pts]
    if rng.random() < st.break_p and L > 25:
        cut = rng.uniform(0.25, 0.75); g = rng.uniform(2, 7) / L
        i0 = int(k * (cut - g)); i1 = int(k * (cut + g)) + 1
        segs = [pts[: max(i0, 1)], pts[min(i1, k - 1):]]
    for s in segs:
        if len(s) >= 2:
            cv2.polylines(ink, [np.round(s * 4).astype(np.int32).reshape(-1, 1, 2)], False,
                          float(value * rng.uniform(0.75, 1.0)), max(1, int(round(w))), cv2.LINE_AA, shift=2)
    if rng.random() < st.retrace:
        sh = n * rng.normal(0, 0.9)
        cv2.polylines(ink, [np.round((pts + sh) * 4).astype(np.int32).reshape(-1, 1, 2)], False,
                      float(value * rng.uniform(0.4, 0.8)), 1, cv2.LINE_AA, shift=2)


def _poly_strokes(ink, ring, st, rng, **kw):
    ring = np.asarray(ring)
    for i in range(len(ring) - 1):
        _stroke(ink, ring[i], ring[i + 1], st, rng, **kw)


def _hatch(ink, geom, st, rng):
    """Diagonal hatching inside wall polygons (poche style)."""
    H, W = ink.shape
    mask = np.zeros((H, W), np.uint8)
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon":
            continue
        cv2.fillPoly(mask, [np.round(np.asarray(g.exterior.coords)).astype(np.int32)], 1)
        for i in g.interiors:
            cv2.fillPoly(mask, [np.round(np.asarray(i.coords)).astype(np.int32)], 0)
    lines = np.zeros((H, W), np.float32)
    sp = st.hatch_spacing
    ang = rng.choice([1, -1])
    for c in np.arange(-H, W + H, sp):
        p0 = (c, 0); p1 = (c + ang * H, H)
        cv2.line(lines, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), float(rng.uniform(0.5, 0.9)), 1, cv2.LINE_AA)
    if rng.random() < 0.4:  # solid pencil fill instead of hatching
        lines = np.full((H, W), rng.uniform(0.45, 0.8), np.float32)
    np.maximum(ink, lines * mask, out=ink)


_LABELS = ["BED", "BED 1", "BED 2", "M.BED", "KITCHEN", "KIT", "LOUNGE", "T.V", "DRAWING", "DINING", "BATH",
           "WC", "TOILET", "STORE", "PORCH", "CAR PORCH", "LAWN", "STAIRS", "ENTRY", "HALL", "LIVING", "D/D", "UP"]


def _text(ink, txt, org, scale, rng):
    font = rng.choice([cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN])
    layer = np.zeros(ink.shape, np.uint8)  # putText needs 8-bit images
    cv2.putText(layer, txt, (int(org[0]), int(org[1])), int(font), scale, 255, 1, cv2.LINE_AA)
    np.maximum(ink, layer.astype(np.float32) / 255 * float(rng.uniform(0.5, 0.95)), out=ink)


def _paper(H, W, rng, st):
    base = rng.uniform(0.82, 1.0)
    tint = np.array([1.0, rng.uniform(0.96, 1.0), rng.uniform(0.88, 1.0)]) * base
    img = np.ones((H, W, 3), np.float32) * tint
    # lighting gradient / shadow
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rng.normal(0, 1, 2)
    grad = (xx / W - 0.5) * gx + (yy / H - 0.5) * gy
    img *= (1 - 0.12 * rng.random() * (grad - grad.min()) / (np.ptp(grad) + 1e-6))[..., None]
    # paper texture
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), rng.uniform(0.6, 2.5))
    img *= (1 + 0.025 * noise)[..., None]
    if st.grid:
        g = np.zeros((H, W), np.float32)
        sp = rng.uniform(10, 22)
        for c in np.arange(rng.uniform(0, sp), max(H, W), sp):
            cv2.line(g, (int(c), 0), (int(c), H), 1.0, 1); cv2.line(g, (0, int(c)), (W, int(c)), 1.0, 1)
        col = np.array([0.35, 0.15, 0.0]) * rng.uniform(0.3, 0.8)  # light blue-ish lines
        img -= g[..., None] * col
    return img


def render_sketch(ann, rng: np.random.Generator | None = None, style: SketchStyle | None = None) -> np.ndarray:
    """RGB uint8 synthetic photo of a hand-drawn sketch of the annotated plan."""
    rng = rng or np.random.default_rng()
    st = style or SketchStyle(rng)
    W, H = int(ann["W"]), int(ann["H"])
    ink = np.zeros((H, W), np.float32)

    u = wall_union(ann, cut_doors=True)
    if st.wall_mode in ("outline", "poche"):
        for ring in _rings(u.simplify(0.8)):
            _poly_strokes(ink, ring, st, rng)
        if st.wall_mode == "poche":
            _hatch(ink, u, st, rng)
    else:  # single heavy centre-line strokes per wall
        for w in ann["walls"]:
            c, uu, L, t = rect_axes(w["poly"])
            a, b = c - uu * L / 2, c + uu * L / 2
            _stroke(ink, a, b, st, rng, width=max(2, min(t * rng.uniform(0.4, 0.9), 6)))
        # erase door gaps (sketchers leave openings)
        for o in ann["openings"]:
            if o["type"] == "door":
                cv2.fillPoly(ink, [_ip(o["poly"])], 0)

    for o in ann["openings"]:
        c, uu, L, t = rect_axes(o["poly"])
        n = np.array([-uu[1], uu[0]])
        if o["type"] == "window":
            r = rng.random()
            if st.wall_mode == "single":
                cv2.fillPoly(ink, [_ip(o["poly"])], 0)
            if r < 0.5:  # thin double / triple lines across the opening
                for off in ([-t / 2, 0, t / 2] if rng.random() < 0.6 else [-t / 4, t / 4]):
                    _stroke(ink, c - uu * L / 2 + n * off, c + uu * L / 2 + n * off, st, rng, width=1)
            elif r < 0.85:
                ring = np.asarray(o["poly"] + [o["poly"][0]])
                _poly_strokes(ink, ring, st, rng, width=1)
                _stroke(ink, c - uu * L / 2, c + uu * L / 2, st, rng, width=1)
            # else: window omitted (sloppy sketch)
        else:
            hinge, closed_end, open_end, L = door_geometry(o["poly"])
            if rng.random() < st.door_arc_p:
                _stroke(ink, hinge, open_end, st, rng, width=1)
                arc = _arc_points(hinge, open_end, closed_end, n=12)
                arc = arc + rng.normal(0, st.wobble * 0.4, arc.shape)
                cv2.polylines(ink, [np.round(arc * 4).astype(np.int32).reshape(-1, 1, 2)], False,
                              float(rng.uniform(0.4, 0.85)), 1, cv2.LINE_AA, shift=2)

    for r in ann.get("railings", []):
        if rng.random() < 0.6:
            _poly_strokes(ink, np.asarray(r["poly"] + [r["poly"][0]]), st, rng, width=1, value=0.6)

    # distractors that architects add to sketches but that are not part of the clean plan
    if st.labels or st.furniture_doodles:
        for rm in ann["rooms"]:
            p = np.asarray(rm["poly"]); c = p.mean(0)
            span = np.ptp(p, 0)
            if min(span) < 25:
                continue
            if st.labels and rng.random() < 0.8:
                txt = rng.choice(_LABELS)
                if rng.random() < 0.4:
                    txt = f"{rng.integers(8, 20)}x{rng.integers(8, 20)}"
                _text(ink, txt, c + rng.normal(0, 4, 2) - [len(txt) * 3, 0], rng.uniform(0.3, 0.55), rng)
            if st.furniture_doodles and rng.random() < 0.5:
                fw, fh = span * rng.uniform(0.15, 0.35, 2)
                q = c + rng.uniform(-0.25, 0.25, 2) * span
                rect = np.array([[q[0] - fw / 2, q[1] - fh / 2], [q[0] + fw / 2, q[1] - fh / 2],
                                 [q[0] + fw / 2, q[1] + fh / 2], [q[0] - fw / 2, q[1] + fh / 2], [q[0] - fw / 2, q[1] - fh / 2]])
                _poly_strokes(ink, rect, st, rng, width=1, value=0.5)
    if st.dims:
        x0, y0 = np.min([np.min(np.asarray(w["poly"]), 0) for w in ann["walls"]], 0) if ann["walls"] else (20, 20)
        x1, y1 = np.max([np.max(np.asarray(w["poly"]), 0) for w in ann["walls"]], 0) if ann["walls"] else (W - 20, H - 20)
        yd = max(4, y0 - rng.uniform(6, 12))
        _stroke(ink, (x0, yd), (x1, yd), st, rng, width=1, value=0.5)
        _text(ink, f"{rng.integers(20, 60)}'-{rng.integers(0, 11)}\"", ((x0 + x1) / 2 - 15, yd - 2), 0.35, rng)

    # low-frequency elastic distortion of the drawing (hand is not a ruler)
    ink = _elastic(ink, rng, amp=rng.uniform(0, 2.5), sigma=rng.uniform(40, 90))
    ink = np.clip(ink, 0, 1)

    paper = _paper(H, W, rng, st)
    if st.pen:
        col = np.array([rng.uniform(0.75, 0.95), rng.uniform(0.75, 0.95), rng.uniform(0.6, 0.9)])
    else:
        g = rng.uniform(0.55, 0.85)
        col = np.array([g, g, g * rng.uniform(0.95, 1.02)])
    img = (paper * (1 - (ink * st.ink)[..., None] * col[None, None])).astype(np.float32)

    # camera: small perspective warp, blur, noise, jpeg
    img = _perspective(img, rng, strength=rng.uniform(0, 0.02))
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    img = img + rng.normal(0, rng.uniform(0, 0.025), img.shape).astype(np.float32)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])
        img = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return img


def _elastic(img, rng, amp=2.0, sigma=60.0):
    if amp <= 0.05:
        return img
    H, W = img.shape[:2]
    dx = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigma)
    dx *= amp / (np.abs(dx).max() + 1e-6); dy *= amp / (np.abs(dy).max() + 1e-6)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _perspective(img, rng, strength=0.02):
    if strength <= 0.002:
        return img
    H, W = img.shape[:2]
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = (src + rng.uniform(-strength, strength, (4, 2)) * [W, H]).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
