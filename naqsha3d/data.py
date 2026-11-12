"""PyTorch datasets over the normalised CubiCasa5K export produced by naqsha3d.prep."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .cubicasa import junction_heatmap


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _affine_aug(rng, size, rot=True, scale=(0.8, 1.2)):
    """Random rotation by multiples of 90 deg, flip, zoom and shift as a 2x3 matrix."""
    c = size / 2
    k = rng.integers(0, 4) if rot else 0
    s = rng.uniform(*scale)
    flip = rng.random() < 0.5
    a = k * np.pi / 2
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    if flip:
        R = R @ np.array([[-1, 0], [0, 1]])
    t = np.array([c, c]) - R @ np.array([c, c]) + rng.uniform(-0.06, 0.06, 2) * size
    return np.c_[R, t]


class PlanDataset(Dataset):
    """Samples for M2 (PlanParser).

    mode: 'img' (original CubiCasa raster), 'clean' (canonical render), 'sketch' (synthetic sketch),
          or 'mix' (img/clean 50:50). Returns image tensor in [0,1] and label maps.
    """

    def __init__(self, root, split, mode="mix", augment=True, size=512, seed=0):
        self.root, self.split, self.mode, self.augment, self.size = root, split, mode, augment, size
        self.recs = read_jsonl(os.path.join(root, f"{split}.jsonl"))
        self.seed = seed

    def __len__(self):
        return len(self.recs)

    def path(self, r, suffix):
        return os.path.join(self.root, self.split, f"{r['i']:04d}_{suffix}")

    def load_input(self, r, mode, rng):
        if mode == "img":
            im = cv2.cvtColor(cv2.imread(self.path(r, "img.jpg")), cv2.COLOR_BGR2RGB)
        elif mode == "clean":
            im = cv2.cvtColor(cv2.imread(self.path(r, "clean.png"), 0), cv2.COLOR_GRAY2RGB)
        else:
            k = int(rng.integers(0, r.get("n_sketch", 1)))
            im = cv2.cvtColor(cv2.imread(self.path(r, f"sk{k}.jpg")), cv2.COLOR_BGR2RGB)
        return im

    def __getitem__(self, idx):
        r = self.recs[idx]
        rng = np.random.default_rng(None if self.augment else self.seed + idx)
        mode = self.mode
        if mode == "mix":
            mode = "img" if rng.random() < 0.5 else "clean"
        im = self.load_input(r, mode, rng)
        room = cv2.imread(self.path(r, "room.png"), 0)
        icon = cv2.imread(self.path(r, "icon.png"), 0)
        junc = np.asarray(r["junctions"], np.float32).reshape(-1, 2)
        S = self.size
        if self.augment:
            A = _affine_aug(rng, S)
            im = cv2.warpAffine(im, A, (S, S), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
            room = cv2.warpAffine(room, A, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
            icon = cv2.warpAffine(icon, A, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
            junc = junc @ A[:, :2].T + A[:, 2] if len(junc) else junc
            im = _photometric(im, rng)
        hm = junction_heatmap(junc, S, S, sigma=2.0)
        x = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(room.astype(np.int64)), torch.from_numpy(icon.astype(np.int64)), torch.from_numpy(hm)[None]


def _photometric(im, rng):
    im = im.astype(np.float32)
    if rng.random() < 0.3:
        g = im.mean(2, keepdims=True); im = np.repeat(g, 3, 2)
    a = rng.uniform(0.8, 1.2); b = rng.uniform(-20, 20)
    im = (im - 128) * a + 128 + b
    if rng.random() < 0.2:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.2:
        im = im + rng.normal(0, 6, im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)


class SketchPairDataset(Dataset):
    """Samples for M1 (Sketch2Plan): synthetic sketch (RGB, [-1,1]) -> clean plan (1ch, [-1,1])."""

    def __init__(self, root, split, augment=True, size=512, seed=0):
        self.root, self.split, self.augment, self.size, self.seed = root, split, augment, size, seed
        self.recs = read_jsonl(os.path.join(root, f"{split}.jsonl"))

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        r = self.recs[idx]
        rng = np.random.default_rng(None if self.augment else self.seed + idx)
        k = int(rng.integers(0, r.get("n_sketch", 1))) if self.augment else 0
        base = os.path.join(self.root, self.split, f"{r['i']:04d}_")
        sk = cv2.cvtColor(cv2.imread(base + f"sk{k}.jpg"), cv2.COLOR_BGR2RGB)
        cl = cv2.imread(base + "clean.png", 0)
        if self.augment:  # only lossless dihedral transforms so that the target stays crisp
            kk = int(rng.integers(0, 4))
            sk = np.rot90(sk, kk); cl = np.rot90(cl, kk)
            if rng.random() < 0.5:
                sk = sk[:, ::-1]; cl = cl[:, ::-1]
            sk = np.ascontiguousarray(sk); cl = np.ascontiguousarray(cl)
        x = torch.from_numpy(sk).permute(2, 0, 1).float() / 127.5 - 1
        y = torch.from_numpy(cl)[None].float() / 127.5 - 1
        return x, y
