"""M1 conditional-diffusion variant (comparison with pix2pix, as in the proposal).

Pixel-space DDPM at 256 px: a U-Net (diffusers UNet2DModel) predicts the noise added to the clean plan, conditioned by
channel-concatenating the RGB sketch. EMA weights, DDIM sampling (25 steps).
Evaluation on the 400 fixed test sketches against pix2pix (M1) at the same 256 px resolution:
SSIM, FID, sampling time, and downstream wall IoU after upsampling to 512 and parsing with M2.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import read_jsonl
from .metrics import SegMeter, ssim

R = 256


class PairDS(Dataset):
    def __init__(self, root, split, augment):
        self.root, self.split, self.augment = root, split, augment
        self.recs = read_jsonl(os.path.join(root, f"{split}.jsonl"))

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        rng = np.random.default_rng() if self.augment else np.random.default_rng(i)
        k = int(rng.integers(0, r.get("n_sketch", 1))) if self.augment else 0
        b = os.path.join(self.root, self.split, f"{r['i']:04d}_")
        sk = cv2.resize(cv2.cvtColor(cv2.imread(b + f"sk{k}.jpg"), cv2.COLOR_BGR2RGB), (R, R), interpolation=cv2.INTER_AREA)
        cl = cv2.resize(cv2.imread(b + "clean.png", 0), (R, R), interpolation=cv2.INTER_AREA)
        if self.augment:
            kk = int(rng.integers(0, 4)); sk = np.rot90(sk, kk); cl = np.rot90(cl, kk)
            if rng.random() < 0.5:
                sk = sk[:, ::-1]; cl = cl[:, ::-1]
        sk = torch.from_numpy(np.ascontiguousarray(sk)).permute(2, 0, 1).float() / 127.5 - 1
        cl = torch.from_numpy(np.ascontiguousarray(cl))[None].float() / 127.5 - 1
        return sk, cl


def make_unet():
    from diffusers import UNet2DModel
    return UNet2DModel(sample_size=R, in_channels=4, out_channels=1, layers_per_block=2,
                       block_out_channels=(64, 128, 128, 256, 256, 320),
                       down_block_types=("DownBlock2D",) * 4 + ("AttnDownBlock2D", "DownBlock2D"),
                       up_block_types=("UpBlock2D", "AttnUpBlock2D") + ("UpBlock2D",) * 4)


@torch.no_grad()
def sample(unet, cond, steps=25, seed=0):
    from diffusers import DDIMScheduler
    sch = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=True)
    sch.set_timesteps(steps)
    g = torch.Generator(device=cond.device).manual_seed(seed)
    x = torch.randn((cond.shape[0], 1, R, R), generator=g, device=cond.device)
    for t in sch.timesteps:
        with torch.autocast("cuda", dtype=torch.float16):
            eps = unet(torch.cat([x, cond], 1), t).sample.float()
        x = sch.step(eps, t, x).prev_sample
    return x.clamp(-1, 1)


def main(argv=None):
    from diffusers import DDPMScheduler
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--m1", required=True); ap.add_argument("--m2", required=True)
    ap.add_argument("--time_budget_h", type=float, default=4.5); ap.add_argument("--bs", type=int, default=24)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    unet = make_unet().to(dev)
    unet.enable_gradient_checkpointing()  # fits a T4 (16 GB) at 256 px
    print("diffusion U-Net params %.1fM" % (sum(p.numel() for p in unet.parameters()) / 1e6), flush=True)
    ema = copy.deepcopy(unet).eval().requires_grad_(False)
    net = unet  # single GPU: diffusers models break under nn.DataParallel (dtype lookup on replicas)
    sch = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    opt = torch.optim.AdamW(unet.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    dl = DataLoader(PairDS(a.data, "train", True), a.bs, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    t0, step, hist = time.time(), 0, []
    done = False
    while not done:
        for sk, cl in dl:
            sk, cl = sk.to(dev, non_blocking=True), cl.to(dev, non_blocking=True)
            noise = torch.randn_like(cl)
            t = torch.randint(0, 1000, (cl.shape[0],), device=dev)
            xt = sch.add_noise(cl, noise, t)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(torch.cat([xt, sk], 1), t).sample
            loss = F.mse_loss(pred.float(), noise)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0); scaler.step(opt); scaler.update()
            with torch.no_grad():
                d = min(0.999, (1 + step) / (10 + step))
                for pe, p in zip(ema.parameters(), unet.parameters()):
                    pe.mul_(d).add_(p.detach(), alpha=1 - d)
            step += 1
            if step % 500 == 0:
                rec = {"step": step, "loss": loss.item(), "hours": (time.time() - t0) / 3600}
                hist.append(rec); print(json.dumps(rec), flush=True)
            if (time.time() - t0) / 3600 > a.time_budget_h:
                done = True; break
    torch.save(ema.state_dict(), os.path.join(a.out, "m1_diffusion_ema.pt"))
    json.dump(hist, open(os.path.join(a.out, "m1_diffusion_history.json"), "w"), indent=1)

    # ---------------- evaluation vs pix2pix at 256 px ----------------
    from .models import PlanParser, Sketch2PlanG
    from .train_m1 import fid_score
    G = Sketch2PlanG().to(dev).eval(); G.load_state_dict(torch.load(a.m1, map_location=dev))
    M2 = PlanParser().to(dev).eval(); M2.load_state_dict(torch.load(a.m2, map_location=dev))
    te = PairDS(a.data, "test", False)
    gts, diff, p2p, raw, tdiff, tp2p = [], [], [], [], 0.0, 0.0
    meters = {"diffusion": SegMeter(), "pix2pix_256": SegMeter(), "pix2pix_512": SegMeter()}

    def parse(img512):
        x = torch.from_numpy(img512)[None, None].float().repeat(1, 3, 1, 1).to(dev) / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = M2(x)
        return o["room"].argmax(1)[0].byte().cpu().numpy(), o["icon"].argmax(1)[0].byte().cpu().numpy()

    for i0 in range(0, len(te), 25):
        idx = list(range(i0, min(i0 + 25, len(te))))
        sk = torch.stack([te[i][0] for i in idx]).to(dev)
        torch.cuda.synchronize(); t1 = time.time()
        xd = sample(ema, sk, steps=25, seed=i0)
        torch.cuda.synchronize(); tdiff += time.time() - t1
        sk512 = torch.stack([torch.from_numpy(cv2.cvtColor(cv2.imread(os.path.join(a.data, "test", f"{te.recs[i]['i']:04d}_sk0.jpg")),
                                                            cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 127.5 - 1 for i in idx]).to(dev)
        torch.cuda.synchronize(); t1 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            xp = G(sk512).float()
        torch.cuda.synchronize(); tp2p += time.time() - t1
        for j, i in enumerate(idx):
            r = te.recs[i]; b = os.path.join(a.data, "test", f"{r['i']:04d}_")
            d8 = ((xd[j, 0] + 1) * 127.5).byte().cpu().numpy()
            p512 = ((xp[j, 0].clamp(-1, 1) + 1) * 127.5).byte().cpu().numpy()
            p8 = cv2.resize(p512, (R, R), interpolation=cv2.INTER_AREA)
            gts.append(((te[i][1][0] + 1) * 127.5).byte().numpy()); diff.append(d8); p2p.append(p8)
            raw.append(cv2.resize(cv2.imread(b + "sk0.jpg", 0), (R, R), interpolation=cv2.INTER_AREA))
            gr, gi = cv2.imread(b + "room.png", 0), cv2.imread(b + "icon.png", 0)
            for k, im in (("diffusion", cv2.resize(d8, (512, 512), interpolation=cv2.INTER_CUBIC)),
                          ("pix2pix_256", cv2.resize(p8, (512, 512), interpolation=cv2.INTER_CUBIC)), ("pix2pix_512", p512)):
                rp, ip = parse(im); meters[k].update(rp, gr, ip, gi)
        if i0 == 0:
            grid = np.concatenate([np.concatenate([cv2.cvtColor(raw[k], cv2.COLOR_GRAY2RGB), cv2.cvtColor(p2p[k], cv2.COLOR_GRAY2RGB),
                                                   cv2.cvtColor(diff[k], cv2.COLOR_GRAY2RGB), cv2.cvtColor(gts[k], cv2.COLOR_GRAY2RGB)], 1)
                                   for k in range(8)], 0)
            cv2.imwrite(os.path.join(a.out, "m1_diffusion_samples.jpg"), grid)
    n = len(gts)
    res = {"n": n, "resolution": R, "train_steps": step,
           "ssim": {"raw_sketch": float(np.mean([ssim(x, y) for x, y in zip(raw, gts)])),
                    "pix2pix": float(np.mean([ssim(x, y) for x, y in zip(p2p, gts)])),
                    "diffusion": float(np.mean([ssim(x, y) for x, y in zip(diff, gts)]))},
           "fid": {"raw_sketch": fid_score(np.stack(raw), np.stack(gts), dev), "pix2pix": fid_score(np.stack(p2p), np.stack(gts), dev),
                   "diffusion": fid_score(np.stack(diff), np.stack(gts), dev)},
           "sec_per_image_T4": {"pix2pix_512": tp2p / n, "diffusion_25_steps_256": tdiff / n},
           "downstream_M2": {k: {kk: v for kk, v in m.summary().items() if kk != "class_iou"} for k, m in meters.items()}}
    print("TEST", json.dumps(res, indent=1), flush=True)
    json.dump(res, open(os.path.join(a.out, "m1_diffusion_vs_pix2pix.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
