"""End-to-end inference: sketch photo -> clean plan (M1) -> parsed plan (M2) -> plan graph -> furnished (M3)."""
from __future__ import annotations

import base64
import os
import time

import cv2
import numpy as np
import torch

from . import plan as P
from .models import PlanParser, Sketch2PlanG
from .vectorize import vectorize

SIZE = 512


def find_weights(weights_dir, name):
    for root, _, files in os.walk(weights_dir):
        if name in files:
            return os.path.join(root, name)
    return None


def normalise_photo(img_rgb: np.ndarray, margin=0.04, size: int = SIZE) -> np.ndarray:
    """Crop a phone photo / scan to the drawing and fit it into a 512x512 canvas (same framing as training)."""
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    s = 1024 / max(h, w)
    if s < 1:
        img_rgb = cv2.resize(img_rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        h, w = g.shape
    # flatten illumination, then find ink
    bg = cv2.medianBlur(cv2.dilate(g, np.ones((7, 7), np.uint8)), 21)
    flat = cv2.divide(g, bg, scale=255)
    ink = (flat < 200).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        if stats[i][4] >= 30:  # ignore specks
            keep[lab == i] = 1
    ys, xs = np.nonzero(keep)
    if len(xs) < 50:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, x1 = np.percentile(xs, [0.2, 99.8]); y0, y1 = np.percentile(ys, [0.2, 99.8])
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    sc = size * (1 - 2 * margin) / max(bw, bh)
    A = np.array([[sc, 0, (size - bw * sc) / 2 - x0 * sc], [0, sc, (size - bh * sc) / 2 - y0 * sc]])
    border = tuple(int(v) for v in np.median(img_rgb.reshape(-1, 3), 0))
    return cv2.warpAffine(img_rgb, A, (size, size), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


class Naqsha3D:
    def __init__(self, weights_dir="weights", device=None, threads=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if threads:
            torch.set_num_threads(threads)
        self.m1 = self.m2 = self.m3 = None
        p = find_weights(weights_dir, "m1_sketch2plan_G.pt")
        if p:
            self.m1 = Sketch2PlanG().to(self.device).eval()
            self.m1.load_state_dict(torch.load(p, map_location=self.device))
        p = find_weights(weights_dir, "m2_planparser.pt")
        if p:
            self.m2 = PlanParser(pretrained=False).to(self.device).eval()
            self.m2.load_state_dict(torch.load(p, map_location=self.device))
        # fine-tuned parsers for the hybrid pipeline (geometry from M1 output, semantics from the raw sketch)
        # recall-tuned M1-branch parser (room-count job) is preferred when present
        self.m2_m1 = self._load_m2(find_weights(weights_dir, "m2_planparser_ft_m1_recall.pt")
                                   or find_weights(weights_dir, "m2_planparser_ft_m1.pt"))
        # vectoriser settings selected on the validation split (results/rc/rc/roomcount_results.json)
        self.wall_thr = float(os.environ.get("NAQSHA_WALL_THR", 0.2))
        self.min_room_px = int(os.environ.get("NAQSHA_MIN_ROOM_PX", 120))
        self.m2_sk = self._load_m2(find_weights(weights_dir, "m2_planparser_ft_sketch.pt"))
        self.icon_mode = os.environ.get("NAQSHA_ICONS", "union")
        # 768 px parser for clean CAD plans (M1 switched off)
        self.m2_768 = self._load_m2(find_weights(weights_dir, "m2_planparser_768.pt"))
        p = find_weights(weights_dir, "m3_layoutformer.pt")
        if p:
            from .furnish import load_layoutformer
            self.m3 = load_layoutformer(p, self.device)

    def _load_m2(self, p):
        if not p:
            return None
        m = PlanParser(pretrained=False).to(self.device).eval()
        m.load_state_dict(torch.load(p, map_location=self.device))
        return m

    def status(self):
        return {"m1": self.m1 is not None, "m2": self.m2 is not None, "m3": self.m3 is not None,
                "hybrid": self.m2_m1 is not None and self.m2_sk is not None,
                "m2_768": self.m2_768 is not None, "device": str(self.device)}

    @torch.no_grad()
    def clean(self, canvas_rgb):
        x = torch.from_numpy(canvas_rgb).permute(2, 0, 1).float()[None].to(self.device) / 127.5 - 1
        y = self.m1(x)[0, 0]
        return ((y.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()

    @torch.no_grad()
    def parse(self, img, model=None):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        m = model or self.m2
        # test-time augmentation: average with the horizontally flipped prediction
        o1 = m(x); o2 = m(torch.flip(x, [3]))
        room = (o1["room"].softmax(1) + torch.flip(o2["room"], [3]).softmax(1)) / 2
        self._last_wall_prob = room[0, 2].cpu().numpy()
        icon = (o1["icon"].softmax(1) + torch.flip(o2["icon"], [3]).softmax(1)) / 2
        junc = (torch.sigmoid(o1["junction"]) + torch.flip(torch.sigmoid(o2["junction"]), [3])) / 2
        return room[0].argmax(0).byte().cpu().numpy(), icon[0].argmax(0).byte().cpu().numpy(), junc[0, 0].cpu().numpy()

    def run(self, img_rgb, plot=None, width_ft=None, use_m1=True, furnish=True, seed=0, input_is_canvas=False):
        if self.m2 is None:
            raise RuntimeError("M2 weights not found")
        t = {}
        t0 = time.time()
        canvas = img_rgb if input_is_canvas else normalise_photo(img_rgb)
        t["normalise"] = time.time() - t0
        hybrid = use_m1 and self.m1 is not None and self.m2_m1 is not None and self.m2_sk is not None
        if use_m1 and self.m1 is not None:
            t0 = time.time(); clean = self.clean(canvas); t["m1"] = time.time() - t0
            parse_in = clean
        else:
            clean = None; parse_in = canvas
        t0 = time.time()
        if hybrid:
            rm1, im1, junc = self.parse(parse_in, self.m2_m1)
            wall_prob = self._last_wall_prob
            rsk, isk, _ = self.parse(canvas, self.m2_sk)
            room = rsk.copy(); room[rsk == 2] = 0; room[wall_prob > self.wall_thr] = 2
            icon = {"m1": im1, "sketch": isk}.get(self.icon_mode, np.where(im1 > 0, im1, isk))
        elif clean is None and self.m2_768 is not None and not input_is_canvas:
            hi = normalise_photo(img_rgb, size=768)
            room, icon, junc = self.parse(hi, self.m2_768)
            room = cv2.resize(room, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            icon = cv2.resize(icon, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        else:
            room, icon, junc = self.parse(parse_in)
        t["m2"] = time.time() - t0
        t0 = time.time()
        if hybrid:
            g_px = vectorize(room, icon, wall_prob=wall_prob, wall_thr=self.wall_thr, min_room_px=self.min_room_px)
        else:
            g_px = vectorize(room, icon)
        t["vectorize"] = time.time() - t0
        g = P.from_pixels(g_px, plot=plot, width_ft=width_ft)
        if furnish and self.m3 is not None:
            t0 = time.time(); P.furnish_all(g, *self.m3, seed=seed, device=self.device); t["m3"] = time.time() - t0
        g["meta"]["timings_s"] = {k: round(v, 3) for k, v in t.items()}
        g["meta"]["total_s"] = round(sum(t.values()), 3)
        g["meta"]["parser"] = "hybrid" if hybrid else ("m1+m2" if clean is not None else "m2")
        return {"graph": g, "canvas": canvas, "clean": clean, "room": room, "icon": icon}


def overlay(img, room, icon):
    pal = np.array([[255, 255, 255], [180, 220, 180], [20, 20, 20], [255, 200, 120], [250, 230, 160], [180, 200, 255],
                    [150, 230, 240], [230, 200, 230], [120, 120, 120], [210, 210, 170], [200, 200, 200], [230, 230, 230]], np.uint8)
    base = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    ov = (0.45 * base + 0.55 * pal[room]).astype(np.uint8)
    ov[icon == 1] = (40, 110, 255); ov[icon == 2] = (230, 60, 40)
    return ov


def to_data_url(img_rgb_or_gray, fmt=".png"):
    im = img_rgb_or_gray
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(fmt, im)
    mime = "image/png" if fmt == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()
