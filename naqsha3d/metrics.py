"""Evaluation metrics for plan parsing and image generation."""
from __future__ import annotations

import cv2
import numpy as np

ROOM_EVAL = [1, 3, 4, 5, 6, 7, 9, 10, 11]  # room classes used for room mIoU (excludes bg, wall, railing)


class SegMeter:
    def __init__(self, n_room=12):
        self.inter = np.zeros(n_room); self.union = np.zeros(n_room)
        self.icon = {1: [0, 0, 0], 2: [0, 0, 0]}  # tp, fp, fn
        self.icon_px = {1: [0, 0], 2: [0, 0]}
        self.n = 0

    def update(self, room_pred, room_gt, icon_pred=None, icon_gt=None):
        for c in range(len(self.inter)):
            p = room_pred == c; g = room_gt == c
            self.inter[c] += np.logical_and(p, g).sum(); self.union[c] += np.logical_or(p, g).sum()
        if icon_pred is not None:
            for c in (1, 2):
                tp, fp, fn = instance_match(icon_pred == c, icon_gt == c)
                self.icon[c][0] += tp; self.icon[c][1] += fp; self.icon[c][2] += fn
                p = icon_pred == c; g = icon_gt == c
                self.icon_px[c][0] += np.logical_and(p, g).sum(); self.icon_px[c][1] += np.logical_or(p, g).sum()
        self.n += 1

    def summary(self):
        iou = self.inter / np.maximum(self.union, 1)
        out = {"wall_iou": float(iou[2]), "room_miou": float(np.mean([iou[c] for c in ROOM_EVAL if self.union[c] > 0])),
               "class_iou": iou.round(4).tolist(), "n": self.n}
        for c, name in ((1, "window"), (2, "door")):
            tp, fp, fn = self.icon[c]
            p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
            out[f"{name}_precision"] = p; out[f"{name}_recall"] = r
            out[f"{name}_f1"] = 2 * p * r / max(p + r, 1e-9)
            out[f"{name}_pixel_iou"] = self.icon_px[c][0] / max(self.icon_px[c][1], 1)
        return out


def instance_match(pred_mask, gt_mask, iou_thr=0.3, min_area=4):
    """Greedy one-to-one matching of connected components; returns (tp, fp, fn)."""
    npred, lp = cv2.connectedComponents(pred_mask.astype(np.uint8))
    ngt, lg = cv2.connectedComponents(gt_mask.astype(np.uint8))
    ap = np.bincount(lp.ravel(), minlength=npred)
    ag = np.bincount(lg.ravel(), minlength=ngt)
    joint = np.bincount((lp.astype(np.int64) * ngt + lg).ravel(), minlength=npred * ngt).reshape(npred, ngt)
    inter = joint[1:, 1:].astype(np.float64)
    keep = ap[1:] >= min_area
    inter = inter[keep]
    union = ap[1:][keep][:, None] + ag[None, 1:] - inter
    iou = inter / np.maximum(union, 1)
    n_pred, n_gt = iou.shape
    tp = 0
    if n_pred and n_gt:
        order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]
        up, ug = set(), set()
        for i, j in order:
            if iou[i, j] < iou_thr:
                break
            if i in up or j in ug:
                continue
            up.add(i); ug.add(j); tp += 1
    return tp, n_pred - tp, n_gt - tp


def ssim(a, b):
    """SSIM between two grayscale uint8 images (gaussian window, as in Wang et al. 2004)."""
    a = a.astype(np.float64); b = b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    saa = blur(a * a) - mu_a ** 2; sbb = blur(b * b) - mu_b ** 2; sab = blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(m.mean())
