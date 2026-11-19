"""Vectorisation: M2 label maps -> structured, editable plan graph.

Version-1 strategy (as in the proposal): snap walls to the dominant orientation and extract axis-aligned wall
segments; openings are attached to their host wall; rooms are the closed faces left between the walls and are
typed by majority vote of the M2 room segmentation.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .cubicasa import ROOM_CLASSES

# default room type names used in the plan graph (M2 classes -> app types)
M2_TO_TYPE = {1: "outdoor", 3: "kitchen", 4: "living", 5: "bedroom", 6: "bath", 7: "entry", 9: "storage",
              10: "garage", 11: "other"}


# ---------------------------------------------------------------------------
def dominant_angle(mask: np.ndarray) -> float:
    """Dominant wall direction (degrees in [-45,45)) from the gradient orientation histogram."""
    m = mask.astype(np.float32)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sel = mag > 0.5
    if sel.sum() < 50:
        return 0.0
    ang = np.degrees(np.arctan2(gy[sel], gx[sel])) % 90
    hist, edges = np.histogram(ang, bins=90, range=(0, 90), weights=mag[sel])
    hist = np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5) / 5, "valid")
    a = (np.argmax(hist) + 0.5)
    return float(a - 90 if a >= 45 else a)


def _rotate(img, angle, interp=cv2.INTER_NEAREST):
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderValue=0), M


def wall_thickness(mask):
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    from skimage.morphology import skeletonize
    sk = skeletonize(mask > 0)
    v = dt[sk]
    return float(min(float(np.median(v)) * 2, 40.0)) if len(v) else 4.0


def _run_lengths(mask, axis):
    """Length of the horizontal (axis=1) or vertical (axis=0) run of foreground pixels through each pixel."""
    m = mask if axis == 1 else mask.T
    out = np.zeros(m.shape, np.int32)
    for r in range(m.shape[0]):
        row = m[r]
        if not row.any():
            continue
        d = np.diff(np.r_[0, row.astype(np.int8), 0])
        s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        for a, b in zip(s, e):
            out[r, a:b] = b - a
    return out if axis == 1 else out.T


def _axis_segments(cls_mask, horizontal, min_len=6):
    """Segments from a mask of pixels already classified as horizontal (or vertical) wall."""
    m = cls_mask if horizontal else cls_mask.T
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    segs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < min_len:
            continue
        comp = lab[y:y + h, x:x + w] == i
        cols = np.nonzero(comp.any(0))[0]
        centers = np.array([np.nonzero(comp[:, c])[0].mean() for c in cols])
        thick = np.array([comp[:, c].sum() for c in cols])
        tc = max(1.5, float(np.median(thick)))
        start = 0
        for j in range(1, len(cols) + 1):
            if j == len(cols) or abs(centers[j] - centers[j - 1]) > max(1.5, tc * 0.6) or cols[j] - cols[j - 1] > 2:
                c0, c1 = cols[start], cols[j - 1]
                if c1 - c0 + 1 >= min_len:
                    yc = float(np.median(centers[start:j])) + y
                    t = float(max(1.5, np.median(thick[start:j])))
                    segs.append([yc, float(x + c0), float(x + c1 + 1), t])
                start = j
    return segs  # [c (y for H / x for V), s0, s1, thickness]


def _skeleton_diagonals(wall, t_med, lo=15.0, hi=75.0):
    """Straight, clearly oblique skeleton branches -> diagonal wall segments (bay windows, cut corners).
    Done before the H/V run-length split, which turns a thick band at ~20-35 deg into a staircase of short
    horizontal pieces. Returns (segments, mask of their wall pixels)."""
    from skimage.morphology import skeletonize
    sk = skeletonize(wall > 0).astype(np.uint8)
    nb = cv2.filter2D(sk, cv2.CV_16S, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    junc = ((sk > 0) & (nb >= 3)).astype(np.uint8)
    br = sk.copy(); br[cv2.dilate(junc, np.ones((3, 3), np.uint8)) > 0] = 0
    dt = cv2.distanceTransform(wall.astype(np.uint8), cv2.DIST_L2, 3)
    n, lab = cv2.connectedComponents(br, connectivity=8)
    min_len = max(12.0, 1.5 * t_med)
    segs, band = [], np.zeros_like(wall, np.uint8)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < min_len:
            continue
        # a branch can bend without branching (e.g. the outline of a bay): split it into straight pieces
        path = _trace(set(zip(xs.tolist(), ys.tolist())))
        poly = cv2.approxPolyDP(np.asarray(path, np.int32).reshape(-1, 1, 2), max(2.0, 0.25 * t_med), False)
        poly = poly.reshape(-1, 2).astype(float)
        for a, b in zip(poly[:-1], poly[1:]):
            d = b - a; L = float(np.linalg.norm(d))
            ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
            if L < min_len or not lo <= ang <= hi:
                continue
            u = d / L
            a2, b2 = a - 2 * u, b + 2 * u  # pixels removed around junctions
            m = np.zeros_like(band); cv2.line(m, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 1, 1)
            t = float(max(1.5, 2 * np.median(dt[m > 0])))
            segs.append({"a": a2.tolist(), "b": b2.tolist(), "thickness": t})
            cv2.line(band, tuple(np.round(a2).astype(int)), tuple(np.round(b2).astype(int)), 1, int(round(t)) + 2)
    return segs, band.astype(bool)


def _trace(pix):
    """Order the pixels of a thin (skeleton) curve from one end to the other."""
    nbr = lambda p: [(p[0] + dx, p[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
                     if (p[0] + dx, p[1] + dy) in pix]
    ends = [p for p in pix if len(nbr(p)) == 1]
    cur = min(ends) if ends else min(pix)
    path, seen = [cur], {cur}
    while True:
        nx = [q for q in nbr(cur) if q not in seen]
        if not nx:
            return path
        cur = nx[0]; path.append(cur); seen.add(cur)


def _diag_segments(mask, min_len=10):
    """Elongated leftover components (non axis-aligned walls) -> oriented segments."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i][4] < 12:
            continue
        ys, xs = np.nonzero(lab == i)
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
        L, T = max(w, h), min(w, h)
        if L < min_len or L < 2.5 * max(T, 1):
            continue
        a = math.radians(ang if w >= h else ang + 90)
        u = np.array([math.cos(a), math.sin(a)])
        if min(abs(u[0]), abs(u[1])) < 0.17:  # nearly axis-aligned: handled elsewhere
            continue
        c = np.array([cx, cy])
        out.append({"a": (c - u * L / 2).tolist(), "b": (c + u * L / 2).tolist(), "thickness": float(max(T, 1.5))})
    return out


def _merge_collinear(segs, tol_c=2.5, gap=3):
    segs = sorted(segs, key=lambda s: (round(s[0]), s[1]))
    out = []
    for s in segs:
        for o in out:
            if abs(o[0] - s[0]) <= tol_c and s[1] <= o[2] + gap and s[2] >= o[1] - gap:
                L1, L2 = o[2] - o[1], s[2] - s[1]
                o[0] = (o[0] * L1 + s[0] * L2) / (L1 + L2); o[3] = (o[3] * L1 + s[3] * L2) / (L1 + L2)
                o[1] = min(o[1], s[1]); o[2] = max(o[2], s[2])
                break
        else:
            out.append(list(s))
    return out


def _snap(H, V, extra=3.0):
    """Move endpoints of H/V segments onto the centre-lines of perpendicular segments (L and T junctions)."""
    for _ in range(2):
        for A, B in ((H, V), (V, H)):
            for s in A:
                for e in (1, 2):
                    p = s[e]
                    best, bd = None, 1e9
                    for o in B:
                        tol = o[3] / 2 + s[3] / 2 + extra
                        d = abs(o[0] - p)
                        if d <= tol and o[1] - tol <= s[0] <= o[2] + tol and d < bd:
                            best, bd = o, d
                    if best is not None:
                        s[e] = best[0]
                        # extend the perpendicular wall to reach this wall's centre-line if it stops short
                        if s[0] < best[1]:
                            best[1] = s[0]
                        if s[0] > best[2]:
                            best[2] = s[0]
    return H, V


def _close_gaps(walls, shape, max_gap=14):
    """Snap / extend free wall ends onto the nearest other wall centre-line or endpoint within max_gap px."""
    W = [dict(w, a=np.asarray(w["a"], float), b=np.asarray(w["b"], float)) for w in walls]
    def on_seg(p, w):
        a, b = w["a"], w["b"]; d = b - a; L2 = float(d @ d)
        t = 0.0 if L2 < 1e-9 else float(np.clip((p - a) @ d / L2, 0, 1))
        q = a + t * d
        return q, float(np.linalg.norm(p - q))
    for i, w in enumerate(W):
        for e in ("a", "b"):
            p = w[e]
            other = w["b"] if e == "a" else w["a"]
            u = p - other; L = np.linalg.norm(u)
            if L < 1e-6:
                continue
            u = u / L
            connected = False
            for j, o in enumerate(W):
                if j == i:
                    continue
                q, d = on_seg(p, o)
                if d <= o["thickness"] / 2 + w["thickness"] / 2 + 1.5:
                    connected = True; break
            if connected:
                continue
            # ray-march forward along the wall direction until we touch another wall
            best = None
            for j, o in enumerate(W):
                if j == i:
                    continue
                oa, ob = o["a"], o["b"]; od = ob - oa
                M = np.array([u, -od]).T
                if abs(np.linalg.det(M)) < 1e-6:
                    continue
                s_, t_ = np.linalg.solve(M, oa - p)
                if 0 <= s_ <= max_gap and -0.05 <= t_ <= 1.05:
                    if best is None or s_ < best:
                        best = s_
            if best is not None:
                w[e] = p + u * best
    return [{**w, "a": w["a"].tolist(), "b": w["b"].tolist()} for w in W]


def _bridge_door_gaps(walls, max_gap=36.0):
    """A short gap between two collinear wall ends is a doorway (sketches and M1 draw doors as gaps).
    Adds a bridging wall segment for each such gap; returns (walls, indices of bridge walls)."""
    W = [dict(w, a=np.asarray(w["a"], float), b=np.asarray(w["b"], float)) for w in walls]
    bridges, done = [], set()
    n0 = len(W)
    for i in range(n0):
        w = W[i]
        for e in ("a", "b"):
            p = w[e]; other = w["b"] if e == "a" else w["a"]
            u = p - other; L = np.linalg.norm(u)
            if L < 1e-6:
                continue
            u /= L
            best = None
            for j in range(n0):
                o = W[j]
                if j == i or (min(i, j), max(i, j)) in done:
                    continue
                ou = o["b"] - o["a"]; oL = np.linalg.norm(ou)
                if oL < 1e-6 or abs(abs(ou @ u) / oL - 1) > 0.02:
                    continue
                for q in (o["a"], o["b"]):
                    d = q - p; s_ = d @ u; lat = abs(d @ np.array([-u[1], u[0]]))
                    if 1.0 < s_ <= max_gap and lat <= (w["thickness"] + o["thickness"]) / 2 + 1.0:
                        if best is None or s_ < best[0]:
                            best = (s_, j, q)
            if best is not None:
                s_, j, q = best
                done.add((min(i, j), max(i, j)))
                W.append({"a": p.copy(), "b": p + u * s_, "thickness": (w["thickness"] + W[j]["thickness"]) / 2})
                bridges.append(len(W) - 1)
    return [{**w, "a": np.asarray(w["a"]).tolist(), "b": np.asarray(w["b"]).tolist()} for w in W], bridges


def _wall_raster(walls, shape, scale=1.0, origin=(0, 0)):
    """Rasterise wall segments (given in units) into a mask with `scale` px per unit."""
    m = np.zeros(shape, np.uint8)
    for w in walls:
        a = (np.asarray(w["a"]) - origin) * scale; b = (np.asarray(w["b"]) - origin) * scale
        t = max(w["thickness"] * scale, 1.0)
        d = b - a; L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        u = d / L; n = np.array([-u[1], u[0]])
        a2, b2 = a - u * t / 2, b + u * t / 2
        poly = np.array([a2 + n * t / 2, b2 + n * t / 2, b2 - n * t / 2, a2 - n * t / 2])
        cv2.fillPoly(m, [np.round(poly * 4).astype(np.int32)], 1, shift=2)
    return m


def rooms_from_walls(walls, shape, scale=1.0, origin=(0, 0), min_area_px=60, close_px=0):
    """Closed faces between walls: list of (polygon in units, component mask, area_px)."""
    wm = _wall_raster(walls, shape, scale, origin)
    if close_px:
        wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    free = (1 - wm).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    H, W = shape
    rooms = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue  # exterior
        if area < min_area_px:
            continue
        comp = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(float)
        poly = c / scale + np.asarray(origin)
        rooms.append((poly, comp, int(area)))
    return rooms


# ---------------------------------------------------------------------------
def vectorize(room_lab: np.ndarray, icon_lab: np.ndarray, room_prob: np.ndarray | None = None,
              min_room_px: int = 60, wall_prob: np.ndarray | None = None, wall_thr: float = 0.5,
              door_gap: float | None = None, open_frac: float = 0.5):
    """Convert label maps (HxW) into a plan graph in *pixel* units (see plan.to_metres for scaling)."""
    H, W = room_lab.shape
    # thin walls are often lost by arg-max; a lower threshold on the wall probability recovers them
    wall_px = (wall_prob > wall_thr) if wall_prob is not None else (room_lab == 2)
    wall = (wall_px | (icon_lab > 0)).astype(np.uint8)
    wall = cv2.morphologyEx(wall, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    angle = dominant_angle(wall)
    rot = abs(angle) > 1.0
    if rot:
        wall_r, M = _rotate(wall, angle)
        room_r, _ = _rotate(room_lab, angle)
        icon_r, _ = _rotate(icon_lab, angle)
    else:
        wall_r, room_r, icon_r, M = wall, room_lab, icon_lab, None

    t_med = wall_thickness(wall_r) if wall_r.any() else 4.0
    diag, diag_band = _skeleton_diagonals(wall_r, t_med)
    rh = _run_lengths(wall_r, 1); rv = _run_lengths(wall_r, 0)
    wb = (wall_r > 0) & ~diag_band
    hmask = wb & (rh >= 1.4 * rv) & (rh >= 6)
    vmask = wb & (rv >= 1.4 * rh) & (rv >= 6)
    rest = wb & ~cv2.dilate((hmask | vmask).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    Hs = _merge_collinear(_axis_segments(hmask, True))
    Vs = _merge_collinear(_axis_segments(vmask, False))
    Hs, Vs = _snap(Hs, Vs)
    walls = []
    for c, s0, s1, t in Hs:
        if s1 - s0 >= 4:
            walls.append({"a": [s0, c], "b": [s1, c], "thickness": t})
    for c, s0, s1, t in Vs:
        if s1 - s0 >= 4:
            walls.append({"a": [c, s0], "b": [c, s1], "thickness": t})
    walls += diag + _diag_segments(rest)
    walls, bridges = _bridge_door_gaps(walls, max_gap=door_gap if door_gap else max(36.0, 7 * t_med))
    walls = _close_gaps(walls, wall_r.shape)

    # ---------------- openings ----------------
    openings = []
    for cls, typ in ((1, "window"), (2, "door")):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((icon_r == cls).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i][4] < 6:
                continue
            ys, xs = np.nonzero(lab == i)
            pts = np.c_[xs, ys].astype(float)
            best, bi = 0, -1
            for k, w in enumerate(walls):
                a, b = np.asarray(w["a"]), np.asarray(w["b"])
                u = (b - a) / max(np.linalg.norm(b - a), 1e-6); nrm = np.array([-u[1], u[0]])
                rel = pts - a
                along = rel @ u; across = np.abs(rel @ nrm)
                inside = (along >= -2) & (along <= np.linalg.norm(b - a) + 2) & (across <= w["thickness"] / 2 + 3)
                if inside.sum() > best:
                    best, bi = inside.sum(), k
            if bi < 0 or best < 0.3 * len(pts):
                continue
            w = walls[bi]
            a, b = np.asarray(w["a"]), np.asarray(w["b"])
            L = np.linalg.norm(b - a); u = (b - a) / max(L, 1e-6)
            along = (pts - a) @ u
            lo, hi = float(np.clip(np.percentile(along, 2), 0, L)), float(np.clip(np.percentile(along, 98), 0, L))
            if hi - lo < 2:
                continue
            openings.append({"type": typ, "wall": bi, "t": (lo + hi) / 2, "width": hi - lo, "src": "icon"})

    # Gaps between collinear wall ends. On 30 CubiCasa test sketches only 5 of 242 such gaps were doors (M2's door
    # icons already find ~95% of doors), so a gap is never a door. A gap drawn over wall pixels is a wall that segment
    # extraction broke -> plain wall. A gap over empty floor is an open passage -> it still separates the rooms but
    # gets a full-height "open" opening, so no wall is built there.
    wall_d = cv2.dilate(wall_r, np.ones((3, 3), np.uint8))
    for bi in bridges:
        if any(o["wall"] == bi for o in openings):
            continue
        w = walls[bi]; a, b = np.asarray(w["a"], float), np.asarray(w["b"], float)
        L = float(np.linalg.norm(b - a))
        n = max(int(L), 2)
        q = np.round(a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(int)
        q[:, 0] = q[:, 0].clip(0, W - 1); q[:, 1] = q[:, 1].clip(0, H - 1)
        if wall_d[q[:, 1], q[:, 0]].mean() < open_frac:
            openings.append({"type": "open", "wall": bi, "t": L / 2, "width": L, "src": "gap"})

    # ---------------- rooms ----------------
    rooms = []
    for poly, comp, area in rooms_from_walls(walls, (H, W), min_area_px=min_room_px):
        labs = room_r[comp > 0]
        labs = labs[(labs != 2) & (labs != 0) & (labs != 8)]
        # enclosed by walls -> it is a room; type from M2 only when M2 labelled enough of it
        cls = int(np.bincount(labs, minlength=12).argmax()) if len(labs) >= 0.15 * area else 11
        rooms.append({"type": M2_TO_TYPE.get(cls, "other"), "polygon": poly.tolist(), "area_px": area})

    graph = {"walls": walls, "openings": openings, "rooms": rooms, "angle": angle, "wall_thickness_px": t_med}
    if rot:  # map back into the original image frame
        Minv = cv2.invertAffineTransform(M)
        tp = lambda p: (Minv[:, :2] @ np.asarray(p, float) + Minv[:, 2]).tolist()
        for w in walls:
            w["a"], w["b"] = tp(w["a"]), tp(w["b"])
        for r in rooms:
            r["polygon"] = [tp(p) for p in r["polygon"]]
    return graph
