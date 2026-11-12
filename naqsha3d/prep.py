"""Build the normalised 512px CubiCasa5K dataset used by M1 and M2.

Output layout (OUT/<split>/):
    <i>_img.jpg     original CubiCasa raster warped into the canvas (RGB)
    <i>_clean.png   canonical clean plan (M1 target)
    <i>_room.png    room/wall labels (ROOM_CLASSES)
    <i>_icon.png    opening labels (ICON_CLASSES)
    <i>_sk<k>.jpg   synthetic sketch variants (6 for train, 1 fixed for val/test)
OUT/<split>.jsonl  one record per sample: id, normalised annotation, junctions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import cv2
import numpy as np

from . import cubicasa as C
from . import render as R

SIZE = 512


def _seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def process(args):
    root, out, split, i, pid, n_sketch, size = args
    global SIZE
    SIZE = size
    d = os.path.join(root, pid.strip("/"))
    try:
        ann = C.parse_svg(os.path.join(d, "model.svg"))
        if len(ann["walls"]) < 3:
            return None
        n, A = C.normalise(ann, SIZE)
        room, icon, junc = C.rasterise(n)
        img = C.load_image_normalised(os.path.join(d, "F1_scaled.png"), A, SIZE)
        clean = R.render_clean(n)
        base = os.path.join(out, split, f"{i:04d}")
        cv2.imwrite(base + "_img.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(base + "_clean.png", clean)
        cv2.imwrite(base + "_room.png", room)
        cv2.imwrite(base + "_icon.png", icon)
        for k in range(n_sketch):
            sk = R.render_sketch(n, np.random.default_rng(_seed(pid) * 16 + k))
            cv2.imwrite(base + f"_sk{k}.jpg", cv2.cvtColor(sk, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return {"i": i, "id": pid, "ann": _round(n), "junctions": np.round(junc, 2).tolist(), "n_sketch": n_sketch}
    except Exception:
        sys.stderr.write(f"FAILED {pid}\n{traceback.format_exc()}\n")
        return None


def _round(ann):
    def rp(p):
        return [[round(x, 2), round(y, 2)] for x, y in p]
    out = dict(ann)
    for k in ("walls", "openings", "rooms", "railings"):
        out[k] = [{**e, "poly": rp(e["poly"])} for e in ann[k]]
    out["furniture"] = [{**f, "poly": rp(f["poly"])} for f in ann["furniture"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train_sketches", type=int, default=6)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--no_sketches", action="store_true", help="labels/images only (e.g. for high-res M2)")
    ap.add_argument("--splits", default="train,val,test")
    a = ap.parse_args(argv)
    for split in a.splits.split(","):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
        ids = [l.strip() for l in open(os.path.join(a.root, f"{split}.txt")) if l.strip()]
        if a.limit:
            ids = ids[: a.limit]
        ns = 0 if a.no_sketches else (a.train_sketches if split == "train" else 1)
        jobs = [(a.root, a.out, split, i, pid, ns, a.size) for i, pid in enumerate(ids)]
        t = time.time()
        recs = []
        with Pool(a.workers) as pool:
            for j, r in enumerate(pool.imap_unordered(process, jobs, chunksize=4)):
                if r is not None:
                    recs.append(r)
                if j % 200 == 0:
                    print(f"{split} {j}/{len(jobs)} {time.time() - t:.0f}s", flush=True)
        recs.sort(key=lambda r: r["i"])
        with open(os.path.join(a.out, f"{split}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"{split}: {len(recs)}/{len(ids)} ok in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
