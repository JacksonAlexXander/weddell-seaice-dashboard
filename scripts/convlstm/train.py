"""Chronological training. Validation is 2021, no post-2021 targets read."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from network import SCALE, IceConvLSTM, frame_features
from prepare import DATES


def sar_to_ease(a):
    # South grid axes at 45 degrees E -> at Greenwich, km per day to cm/s.
    b = a.copy()
    for k in (0, 3):
        b[:, k] = (a[:, k] + a[:, k + 1]) / (np.sqrt(2) * 0.864)
        b[:, k + 1] = (a[:, k + 1] - a[:, k]) / (np.sqrt(2) * 0.864)
    return b


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    dropout = np.random.default_rng(args.seed + 1)
    device = args.device
    config = dict(width=args.width, kernel=args.kernel)
    net = IceConvLSTM(**config).to(device)
    stop = np.searchsorted(DATES, np.datetime64("2022-01-01"))
    val = np.searchsorted(DATES, np.datetime64("2021-01-01"))
    ns = np.load(args.work / "nsidc.npy", mmap_mode="r")[:stop]
    sar = (
        None
        if args.no_sar
        else sar_to_ease(np.load(args.work / "sar_xy.npy", mmap_mode="r")[:stop])
    )
    frames = torch.from_numpy(frame_features(ns, DATES[:stop], sar))
    del sar
    # Omit windows containing a whole missing NSIDC day; keep local gaps as masks.
    coverage = ns[:, 2].sum((1, 2)) > 0
    ids = (
        np.flatnonzero(
            np.convolve(
                coverage.astype(int), np.ones(args.history + 1, dtype=int), "valid"
            )
            == args.history + 1
        )
        + args.history
    )
    tr = ids[ids < val]
    va = ids[ids >= val]
    print(
        "device",
        device,
        "train",
        len(tr),
        "validation",
        len(va),
        "parameters",
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    offsets = np.arange(-args.history, 0)

    def batch(ix, train):
        window = frames[torch.from_numpy(ix[:, None] + offsets)]
        if train and not args.no_sar:
            # Same model with/without SAR. Whole-history sensor dropout.
            window[:, :, 10:] *= torch.from_numpy(
                (dropout.random(len(ix)) >= 0.30).astype("f4")
            )[:, None, None, None, None]
        target = frames[torch.from_numpy(ix), :3]
        return window.to(device), target.to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=0.00018
    )
    best = 1e6
    history = []
    for ep in range(args.epochs):
        start = time.monotonic()
        net.train()
        order = rng.permutation(tr)
        for j in range(0, len(tr), args.batch):
            ix = order[j : j + args.batch]
            xx, yy = batch(ix, True)
            opt.zero_grad(set_to_none=True)
            sq = (net(xx) - yy[:, :2]).square().sum(dim=1)
            mask = yy[:, 2]
            loss = (
                (0.68 * sq + 0.32 * (sq + 0.01).sqrt()) * mask
            ).sum() / mask.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if ep == 0 and j in (0, 20 * args.batch):
                print(
                    "step",
                    j,
                    round(float(loss.detach()), 5),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        sched.step()
        net.eval()
        se = ae = count = 0.0
        with torch.inference_mode():
            for j in range(0, len(va), args.batch):
                xx, yy = batch(va[j : j + args.batch], False)
                sq = (net(xx) - yy[:, :2]).square().sum(dim=1)
                se += float((sq * yy[:, 2]).sum())
                ae += float((sq.sqrt() * yy[:, 2]).sum())
                count += float(yy[:, 2].sum())
        score = {
            "epoch": ep + 1,
            "mae": ae / count * SCALE,
            "rmse": (se / count) ** 0.5 * SCALE,
            "seconds": round(time.monotonic() - start, 2),
        }
        history.append(score)
        print(score, flush=True)
        crit = score["mae"] + score["rmse"]
        if crit < best:
            best = crit
            epoch = ep
            torch.save(
                dict(
                    config=config,
                    history=args.history,
                    weights={k: v.cpu() for k, v in net.state_dict().items()},
                    epoch=ep + 1,
                    seed=args.seed,
                    validation=score,
                    training_end=2020,
                    validation_year=2021,
                ),
                args.work / (args.name + ".pt"),
            )
        (args.work / (args.name + ".json")).write_text(json.dumps(history, indent=2))
        if ep - epoch >= 5:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--name", default="ice")
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--kernel", type=int, default=3)
    p.add_argument("--history", type=int, default=6)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--no-sar", action="store_true")
    train(p.parse_args())
