"""Verify the website's rounded day vectors against all original held-out keys."""

import argparse
import json
from pathlib import Path

import numpy as np


def verify(out, archive):
    meta = json.loads((out / "convlstm-backtest.json").read_text())
    stages = meta["stages"]
    total = {k: [] for k in stages}
    for year in meta["years"]:
        name = str(year["year"]) + ".json"
        old = json.loads((archive / "simvp-trajectories" / name).read_text())
        data = json.loads((out / "convlstm-trajectories" / name).read_text())
        origin = {(c["row"], c["col"]): c for c in old["cells"]}
        assert len(origin) == len(data["cells"]) == year["cells"]
        yr = {k: [] for k in stages}
        assert (
            sum(window & 1 for c in data["cells"] for window in c["sar_windows"])
            == year["sar_context_n"]
        )
        for cell in data["cells"]:
            assert len(cell["dates"]) == len(cell["sar_windows"])
            assert all(0 <= z <= 63 for z in cell["sar_windows"])
            baseline = origin.pop((cell["row"], cell["col"]))
            assert baseline["dates"] == cell["dates"]
            pred = cell["vectors"]
            for k in ["observed", "original"]:
                assert baseline["vectors"][k] == pred[k]
            for k in stages:
                err = (np.array(pred[k]) - pred["observed"]).reshape(-1, 2)
                e = np.hypot(err[:, 0], err[:, 1])
                check(e, cell["scores"][k])
                yr[k].extend(e)
        assert not origin
        for k, v in yr.items():
            assert len(v) == year["n"]
            check(v, year["scores"][k])
            total[k].extend(v)
        print(year["year"], year["n"], "OK")
    for k, v in total.items():
        assert len(v) == meta["samples"] == 73869
        check(v, {m: meta["pooled_" + m][k] for m in ("mae", "rmse")})
        print(k, round(np.mean(v), 6), round(np.sqrt(np.mean(np.square(v))), 6))
    assert len(meta["years"]) == 4


def check(err, scores):
    assert abs(np.mean(err) - scores["mae"]) < 0.0002
    assert abs(np.sqrt(np.mean(np.square(err))) - scores["rmse"]) < 0.0002


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    verify(args.snapshots, args.original)
