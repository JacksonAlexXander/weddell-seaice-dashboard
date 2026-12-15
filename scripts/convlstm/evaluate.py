"""Freeze calibration on 2021 and compare identical historical day/cell keys."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from network import SCALE, frame_features, load_net
from prepare import DATES, STEP

from train import sar_to_ease

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_factor_trajectories import pack_trajectories, read_coordinates
from run_factor_backtest import daily_means, measure, write_json

LABELS = {
    "original": "原版 SimVP",
    "convlstm": "ConvLSTM · NSIDC",
    "masked": "双源网络 · 隐去 SAR",
    "fusion": "ConvLSTM · NSIDC + SAR",
    "blend": "SimVP + 双源 ConvLSTM",
}
YEARS = (2022, 2023, 2024, 2025)


def predict(work, names, ns, sar, idx, device):
    result = []
    for name in names:
        model, n = load_net(work / (name + ".pt"), device)
        assert np.all(idx >= n)
        ix = idx[:, None] + np.arange(-n, 0)
        start, end = ix.min(), ix.max() + 1
        assert np.all(ix[:, -1] == idx - 1)
        seq = frame_features(
            ns[start:end], DATES[start:end], None if sar is None else sar[start:end]
        )
        with torch.inference_mode():
            pred = [
                model(torch.from_numpy(seq[ii - start]).to(device)).cpu().numpy()
                for ii in np.array_split(ix, (len(ix) + 39) // 40)
            ]
        result.append(np.concatenate(pred, axis=0) * SCALE)
    return np.mean(result, axis=0)


def network_points(args, ns, sar, ids, r, c):
    dates, rev = np.unique(ids, return_inverse=True)
    assert (r % STEP == 0).all() and (c % STEP == 0).all()
    result = {}
    for key, names, inp in [
        ("convlstm", args.single, None),
        ("masked", args.dual, None),
        ("fusion", args.dual, sar),
    ]:
        p = predict(args.work, names, ns, inp, dates, args.device)
        result[key] = p[rev, :, r // STEP, c // STEP].astype("f8")
        assert result[key].shape == (len(r), 2) and np.isfinite(result[key]).all()
    return result


def validation(args, ns, sar):
    with np.load(args.simvp / "base/2021.npz") as a:
        idx = np.searchsorted(DATES, a["dates"])
        assert np.all(DATES[idx] == a["dates"]) and np.all(
            a["dates"].astype("datetime64[Y]") == np.datetime64("2021")
        )
        ii, r, c = np.broadcast_arrays(
            idx[:, None], a["row"][None, :], a["col"][None, :]
        )
        m = np.logical_and.reduce(
            [ns[ii - k, 2, r // STEP, c // STEP] > 0 for k in (0, 1, 2)]
        )
        ii, r, c = [x[m] for x in (ii, r, c)]
        obs = ns[ii, :2, r // STEP, c // STEP].astype("f8")
        pred = {
            "original": a["original"][m].astype("f8"),
            **network_points(args, ns, sar, ii, r, c),
        }
    # Stable scalar mixture learned without test dates. Same weight for u and v.
    d = pred["fusion"] - pred["original"]
    alpha = float(
        np.clip(np.sum((obs - pred["original"]) * d) / np.sum(d * d), 0.0, 1.0)
    )
    pred["blend"] = pred["original"] + alpha * d
    return dict(
        alpha=alpha,
        year=2021,
        n=len(obs),
        single=args.single,
        dual=args.dual,
        scores={k: measure(v, obs) for k, v in pred.items()},
        checksums={
            k: hashlib.sha256((args.work / (k + ".pt")).read_bytes()).hexdigest()
            for k in args.single + args.dual
        },
    )


def paired_bootstrap(dates, obs, models):
    """Paired 14-calendar-day blocks stratified by year, not individual grid cells."""
    rng = np.random.default_rng(20261215)
    delta = {}
    years = dates.astype("datetime64[Y]")
    for first, last in [
        ("original", "blend"),
        ("masked", "fusion"),
        ("convlstm", "fusion"),
    ]:
        e1 = np.linalg.norm(models[first] - obs, axis=1)
        e2 = np.linalg.norm(models[last] - obs, axis=1)
        totals = 0
        for year in np.unique(years):
            m = years == year
            block = (dates[m] - year.astype("datetime64[D]")).astype(int) // 14
            b = np.stack(
                [
                    np.bincount(block, weights=z[m])
                    for z in [np.ones(len(e1)), e1, e2, e1**2, e2**2]
                ],
                axis=1,
            )
            totals += b[rng.integers(len(b), size=(2000, len(b)))].sum(axis=1)
        n, x, y, s, t = totals.T
        delta[first + "->" + last] = {
            k: np.quantile(v, [0.025, 0.975]).tolist()
            for k, v in [
                ("mae", (y - x) / n),
                ("rmse", np.sqrt(t / n) - np.sqrt(s / n)),
            ]
        }
    return delta


def evaluate(args):
    torch.set_num_threads(3)
    ns = np.load(args.work / "nsidc.npy", mmap_mode="r")
    sar = sar_to_ease(np.load(args.work / "sar_xy.npy", mmap_mode="r"))
    if args.compare_kernels:
        # Use identical architecture choices in both sensor treatments.
        # Compare 3x3, 5x5 and their equal mean ONLY on pre-test validation.
        runs = []
        for single, dual in [
            (["ns"], ["dual"]),
            (["ns5"], ["dual5"]),
            (["ns", "ns5"], ["dual", "dual5"]),
        ]:
            args.single, args.dual = single, dual
            candidate = validation(args, ns, sar)
            value = sum(
                candidate["scores"][k][metric]
                for k in ("fusion", "convlstm")
                for metric in ("mae", "rmse")
            )
            runs.append((value, candidate))
            print("2021", dual, round(value, 6), candidate["scores"], flush=True)
        calibration = min(runs, key=lambda z: z[0])[1]
        args.single, args.dual = calibration["single"], calibration["dual"]
        write_json(args.work / "selection.json", [c for _, c in runs])
    else:
        calibration = validation(args, ns, sar)
    print("calibration", calibration, flush=True)
    if args.validation_only:
        return
    write_json(args.work / "calibration.json", calibration)
    coordinates = read_coordinates(args.grid)
    axes = np.load(args.work / "axes.npz")
    for (r, c), (lat, lon) in coordinates.items():
        np.testing.assert_allclose(
            [lat, lon], [axes["lat"][r, c], axes["lon"][r, c]], rtol=0, atol=0.0001
        )
    years = []
    blocks = []
    alpha = calibration["alpha"]
    matched = []
    for y in YEARS:
        with np.load(args.simvp / "predictions" / f"{y}.npz") as f:
            dates, r, c = [f[k] for k in ("date", "row", "col")]
            ids = np.searchsorted(DATES, dates)
            assert (
                np.array_equal(DATES[ids], dates)
                and (dates.astype("datetime64[Y]") == np.datetime64(str(y))).all()
            )
            truth = f["observed"].astype("f8")
            np.testing.assert_array_equal(ns[ids, :2, r // STEP, c // STEP], truth)
            assert np.all(ns[ids, 2, r // STEP, c // STEP] > 0)
            pred = {
                "original": f["original"].astype("f8"),
                **network_points(args, ns, sar, ids, r, c),
            }
            pred["blend"] = (1 - alpha) * pred["original"] + alpha * pred["fusion"]
        cells = np.column_stack([r, c])
        vec = {"observed": truth, **pred}
        days, inv = np.unique(dates, return_inverse=True)
        tr = pack_trajectories(y, dates, cells, vec, coordinates)
        # Bit 0 = previous day, bit 5 = six days ago. Local availability
        # is distinct from the wider spatial receptive field of the network.
        for cell in tr["cells"]:
            t = np.searchsorted(DATES, np.asarray(cell["dates"], dtype="datetime64[D]"))
            lags = np.arange(1, 7)
            availability = (
                sar[t[:, None] - lags, 5, cell["row"] // STEP, cell["col"] // STEP] > 0
            )
            cell["sar_windows"] = (availability @ (1 << (lags - 1))).tolist()
        write_json(args.out / "convlstm-trajectories" / f"{y}.json", tr)
        has = sar[ids - 1, 5, r // STEP, c // STEP] > 0
        matched.append(has)
        sc = {k: measure(v, truth) for k, v in pred.items()}
        years.append(
            dict(
                year=y,
                n=len(ids),
                cells=len(tr["cells"]),
                scores=sc,
                train_through=2021,
                sar_context_n=int(has.sum()),
                daily=daily_means(days, inv, truth, pred),
            )
        )
        print(y, len(ids), sc, flush=True)
        blocks.append(dict(date=dates, row=r, col=c, **vec))
        np.savez_compressed(args.work / f"predictions-{y}.npz", **blocks[-1])
    data = {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}
    assert len(data["date"]) == 73869
    y = data["observed"]
    metrics = {k: measure(data[k], y) for k in LABELS}
    intervals = paired_bootstrap(data["date"], y, data)
    h = np.concatenate(matched)
    summary = dict(
        version=1,
        lead_days=1,
        first_scored_year=2022,
        last_scored_year=2025,
        samples=len(y),
        labels=LABELS,
        stages=list(LABELS),
        years=years,
        calibration=calibration,
        paired_delta_ci95=intervals,
        sar_context_n=int(h.sum()),
        sar_context_scores={k: measure(data[k][h], y[h]) for k in LABELS},
        pooled_rmse={k: v["rmse"] for k, v in metrics.items()},
        pooled_mae={k: v["mae"] for k, v in metrics.items()},
    )
    write_json(args.out / "convlstm-backtest.json", summary)
    print(metrics, intervals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["work", "simvp", "grid", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--single", nargs="+", default=["ns"])
    p.add_argument("--dual", nargs="+", default=["dual"])
    p.add_argument("--compare-kernels", action="store_true")
    p.add_argument("--validation-only", action="store_true")
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    evaluate(p.parse_args())
