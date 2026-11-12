"""Train M1 Sketch2Plan (pix2pix conditional GAN): synthetic hand sketch -> clean plan.

Loss: LSGAN adversarial loss + lambda * ink-weighted L1 (dark wall pixels are sparse, so they get extra weight).
After training, the generator is run on all fixed test sketches; SSIM and FID against the ground-truth clean
plans are reported and the outputs are saved for the downstream M1-vs-direct ablation.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import SketchPairDataset
from .metrics import ssim
from .models import PatchD, Sketch2PlanG, init_weights, n_params


def to_u8(t):
    return ((t.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()


@torch.no_grad()
def run_generator(G, loader, dev, save_dir=None, start=0):
    G.eval()
    outs, gts, k = [], [], start
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            p = G(x.to(dev)).float()
        p8, y8 = to_u8(p[:, 0]), to_u8(y[:, 0])
        for i in range(len(p8)):
            if save_dir:
                cv2.imwrite(os.path.join(save_dir, f"{k:04d}.png"), p8[i])
            k += 1
        outs.append(p8); gts.append(y8)
    G.train()
    return np.concatenate(outs), np.concatenate(gts)


def fid_score(fake_u8, real_u8, dev):
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except Exception as e:  # pragma: no cover
        print("FID unavailable:", e); return None
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(dev)
    def batches(a):
        for i in range(0, len(a), 32):
            t = torch.from_numpy(a[i:i + 32])[:, None].repeat(1, 3, 1, 1)
            yield torch.nn.functional.interpolate(t.float(), size=299, mode="bilinear").clamp(0, 255).byte().to(dev)
    for b in batches(real_u8):
        fid.update(b, real=True)
    for b in batches(fake_u8):
        fid.update(b, real=False)
    return float(fid.compute())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=100.0)
    ap.add_argument("--ngf", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--time_budget_h", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    tr = SketchPairDataset(a.data, "train", augment=True)
    va = SketchPairDataset(a.data, "val", augment=False)
    te = SketchPairDataset(a.data, "test", augment=False)
    if a.limit:
        for d in (tr, va, te):
            d.recs = d.recs[: a.limit]
    va.recs = va.recs[:64]
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)

    G, D = Sketch2PlanG(ngf=a.ngf).to(dev), PatchD().to(dev)
    init_weights(G); init_weights(D)
    print(f"M1 G params {n_params(G):.1f}M, D params {n_params(D):.1f}M", flush=True)
    Gp = nn.DataParallel(G) if torch.cuda.device_count() > 1 else G
    Dp = nn.DataParallel(D) if torch.cuda.device_count() > 1 else D
    oG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.5, 0.999))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    mse = nn.MSELoss()
    total_epochs = a.epochs
    hist, t0 = [], time.time()
    ep = 0
    while ep < total_epochs:
        # linear decay over the second half of training
        f = 1.0 if ep < total_epochs / 2 else max(0.0, 1 - (ep - total_epochs / 2) / (total_epochs / 2 + 1))
        for o in (oG, oD):
            for g in o.param_groups:
                g["lr"] = a.lr * f
        te0 = time.time(); acc = np.zeros(4); n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                fake = Gp(x)
                # --- D step
                pr = Dp(torch.cat([x, y], 1)); pf = Dp(torch.cat([x, fake.detach()], 1))
                lD = 0.5 * (mse(pr.float(), torch.ones_like(pr, dtype=torch.float32)) +
                            mse(pf.float(), torch.zeros_like(pf, dtype=torch.float32)))
            oD.zero_grad(set_to_none=True); scaler.scale(lD).backward(); scaler.step(oD)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                pf = Dp(torch.cat([x, fake], 1))
                lG_gan = mse(pf.float(), torch.ones_like(pf, dtype=torch.float32))
                w = 1 + 4 * (y < 0).float()
                lG_l1 = (w * (fake.float() - y).abs()).mean()
                lG = lG_gan + a.l1 * lG_l1
            oG.zero_grad(set_to_none=True); scaler.scale(lG).backward(); scaler.step(oG)
            scaler.update()
            acc += [lD.item(), lG_gan.item(), lG_l1.item(), 0]; n += 1
        ep_time = time.time() - te0
        if ep == 0:  # fit the schedule into the time budget
            fit = int((a.time_budget_h * 3600 - (time.time() - t0)) / (ep_time * 1.03)) + 1
            total_epochs = max(2, min(a.epochs, fit))
            print(f"epoch time {ep_time:.0f}s -> training for {total_epochs} epochs", flush=True)
        rec = {"epoch": ep, "lr": a.lr * f, "lossD": acc[0] / n, "lossG_gan": acc[1] / n, "lossG_l1": acc[2] / n,
               "epoch_s": ep_time}
        if ep % 3 == 0 or ep == total_epochs - 1:
            p8, y8 = run_generator(G, DataLoader(va, a.bs, num_workers=a.workers), dev)
            rec["val_ssim"] = float(np.mean([ssim(p, y) for p, y in zip(p8, y8)]))
            rec["val_l1"] = float(np.abs(p8.astype(float) - y8).mean() / 255)
            torch.save(G.state_dict(), os.path.join(a.out, "m1_sketch2plan_G.pt"))
        hist.append(rec); print(json.dumps(rec), flush=True)
        json.dump(hist, open(os.path.join(a.out, "m1_history.json"), "w"), indent=1)
        ep += 1
    torch.save(G.state_dict(), os.path.join(a.out, "m1_sketch2plan_G.pt"))
    torch.save(D.state_dict(), os.path.join(a.out, "m1_sketch2plan_D.pt"))

    # ---------------- test evaluation ----------------
    sd = os.path.join(a.out, "m1_test_outputs"); os.makedirs(sd, exist_ok=True)
    p8, y8 = run_generator(G, DataLoader(te, a.bs, num_workers=a.workers), dev, save_dir=sd)
    # sketches themselves (grayscale) as a reference point for the metrics
    sk = np.stack([cv2.imread(os.path.join(a.data, "test", f"{r['i']:04d}_sk0.jpg"), 0) for r in te.recs])
    res = {"n_test": len(p8),
           "ssim_m1": float(np.mean([ssim(p, y) for p, y in zip(p8, y8)])),
           "ssim_raw_sketch": float(np.mean([ssim(p, y) for p, y in zip(sk, y8)])),
           "fid_m1": fid_score(p8, y8, dev),
           "fid_raw_sketch": fid_score(sk, y8, dev)}
    print("TEST", json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(a.out, "m1_test_metrics.json"), "w"), indent=1)
    # sample grid
    rows = []
    for i in range(0, min(len(p8), 24), 3):
        s = cv2.cvtColor(cv2.imread(os.path.join(a.data, "test", f"{te.recs[i]['i']:04d}_sk0.jpg")), cv2.COLOR_BGR2RGB)
        rows.append(np.concatenate([s, cv2.cvtColor(p8[i], cv2.COLOR_GRAY2RGB), cv2.cvtColor(y8[i], cv2.COLOR_GRAY2RGB)], 1))
    if rows:
        cv2.imwrite(os.path.join(a.out, "m1_samples.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
