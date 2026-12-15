"""Apply the trained Weddell ConvLSTM to an existing, verified OSI SAF batch.

Only the historical backtest has contemporaneous SAR archives. Keep the SAR
channels at their training-time missingness values for recent forecasts.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter

from .network import SCALE, frame_features, load_net

HERE = Path(__file__).resolve().parent


def contexts(uv):
    valid = np.isfinite(uv).all(axis=1, keepdims=True)
    a = np.concatenate([np.where(valid, uv, 0), valid], axis=1).astype("f4")
    avg = uniform_filter(a, size=(1, 1, 5, 5), mode="constant")
    avg[:, :2] /= np.maximum(avg[:, 2:], 1 / 25)
    return np.concatenate([a, avg], axis=1)


def all_phases(local, dates):
    # Evaluate every native grid point as centre of its own context.
    # Padding creates no observations. Phase (0,0) matches training exactly.
    t = len(dates)
    a = np.pad(local, ((0, 0), (0, 0), (0, 4), (0, 2)))
    phases = (
        a.reshape(t, 6, 24, 5, 32, 5)
        .transpose(3, 5, 0, 1, 2, 4)
        .reshape(25, t, 6, 24, 32)
    )
    feat = frame_features(
        phases.reshape(25 * t, 6, 24, 32), np.tile(dates, 25)
    ).reshape(25, t, 16, 24, 32)
    feat[:, :, 8] += np.repeat(np.arange(5), 5)[:, None, None, None] * (2 / 115)
    feat[:, :, 9] += np.tile(np.arange(5), 5)[:, None, None, None] * (2 / 155)
    return torch.from_numpy(feat)


def merge_phases(array):
    return (
        array.reshape(5, 5, 2, 24, 32)
        .transpose(2, 3, 0, 4, 1)
        .reshape(2, 120, 160)[:, :116, :158]
        .copy()
    )


@torch.inference_mode()
def forecast(batch, folder=HERE / "weights"):
    info = json.loads((folder / "calibration.json").read_text())
    models = []
    for key in info["dual"]:
        p = folder / (key + ".pt")
        if sha256(p.read_bytes()).hexdigest() != info["checksums"][key]:
            raise ValueError("ConvLSTM weight checksum mismatch")
        models.append(load_net(p))
    n = max(h for _, h in models)
    dates = np.asarray(batch["dates"][-n:], dtype="datetime64[D]")
    if len(dates) != n or not np.all(np.diff(dates) == np.timedelta64(1, "D")):
        raise ValueError("Missing dates in recent batch")
    mask = batch["mask"][-n:].astype(bool)
    if mask.shape != (n, 116, 158) or not mask[-1].any():
        raise ValueError("Bad OSI SAF grid")
    uv = np.where(
        mask[:, None], np.stack([batch[k][-n:] for k in ("u", "v")], axis=1), np.nan
    )
    result = []
    for _ in range(3):
        frames = all_phases(contexts(uv), dates)
        raw = (
            np.mean([model(frames[:, -h:]).numpy() for model, h in models], axis=0)
            * SCALE
        )
        day = merge_phases(raw)
        if not np.isfinite(day).all():
            raise ValueError("Non-finite ConvLSTM predictions")
        result.append(day)
        dates = dates + np.timedelta64(1, "D")
        uv = np.concatenate([uv[1:], np.where(mask[-1], day, np.nan)[None]])
    return np.asarray(result)


def add_recent(batch, fields, recent, vector_grid, folder=HERE / "weights"):
    if (
        str(batch["dates"][-1]) != fields["date"]
        or fields["date"] != recent["latest_date"]
    ):
        raise ValueError("Observation and forecast dates differ")
    mask = batch["mask"][-1]
    if vector_grid(batch["u"][-1], batch["v"][-1], mask) != fields["observed"]:
        raise ValueError("Observation snapshot mismatch")
    pred = forecast(batch, folder)
    calibration = json.loads((folder / "calibration.json").read_text())
    weight = float(calibration["alpha"])
    if not 0 <= weight <= 1:
        raise ValueError("Invalid 2021 blend weight")
    combined = []
    # Blend each lead's vectors, not the speed magnitudes or endpoints.
    for sim, day in zip(fields["forecasts"]["simvp"], pred, strict=True):
        base = np.asarray(
            [
                [pair if pair is not None else [np.nan, np.nan] for pair in row]
                for row in sim
            ],
            dtype=float,
        )
        if not np.isfinite(base[mask]).all():
            raise ValueError("Mismatched SimVP support")
        field = base * (1 - weight) + day.transpose(1, 2, 0) * weight
        combined.append(vector_grid(field[:, :, 0], field[:, :, 1], mask))
    fields["forecasts"]["convlstm_blend"] = combined
    fields["forecasts"]["convlstm"] = [
        vector_grid(day[0], day[1], mask) for day in pred
    ]
    recent["convlstm"] = {
        "version": 1,
        "history_days": 6,
        "blend_weight": weight,
        "sar_available": False,
        "recurrent_days": 3,
    }
