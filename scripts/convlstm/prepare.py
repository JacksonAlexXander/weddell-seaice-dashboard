"""Read the Weddell regional NetCDF archives on their actual dates.

The 25 km EASE grid is the reference. Pool into 5 x 5 local contexts for
the recurrent layers, retaining exact point measurements every 5 cells.
"""

import argparse
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from scipy.ndimage import uniform_filter

SHAPE = (116, 158)
STEP = 5
EPOCH = np.datetime64("1970-01-01")
START = np.datetime64("1993-01-01")
STOP = np.datetime64("2026-01-01")
DATES = np.arange(START, STOP)


def reduce_motion(a):
    """T x 2 x H x W -> exact u,v,valid plus local u,v and coverage."""
    valid = np.isfinite(a).all(axis=1, keepdims=True)
    a = np.concatenate([np.where(valid, a, 0), valid], axis=1).astype("f4")
    mean = uniform_filter(a, size=(1, 1, STEP, STEP), mode="constant")[
        :, :, ::STEP, ::STEP
    ].copy()
    mean[:, :2] /= np.maximum(mean[:, 2:], 1 / 25)
    return np.concatenate([a[:, :, ::STEP, ::STEP], mean], axis=1)


def read_nsidc(base, work):
    a = np.zeros((len(DATES), 6, 24, 32), "f4")
    for y in range(1993, 2026):
        (p,) = base.glob(f"icemotion_daily_sh_25km_weddell_{y}_*.nc")
        with Dataset(p) as d:
            t = d["time"][:].data
            assert d["time"].units.startswith("days since 1970-01-01") and np.all(
                t == t.astype(int)
            )
            idx = (EPOCH + t.astype("timedelta64[D]") - START).astype(int)
            if y == 1993:
                x, yaxis = d["x"][:].data, d["y"][:].data
                lat, lon = d["latitude"][:].data, d["longitude"][:].data
                np.savez(work / "axes.npz", x=x, y=yaxis, lat=lat, lon=lon)
            np.testing.assert_allclose(x, d["x"][:])
            np.testing.assert_allclose(yaxis, d["y"][:])
            for j in range(0, len(idx), 48):
                uv = np.stack(
                    [d[k][j : j + 48].filled(np.nan) for k in ("u", "v")], axis=1
                )
                ids = idx[j : j + 48]
                ok = (ids >= 0) & (ids < len(a))
                a[ids[ok]] = reduce_motion(uv[ok])
        print(y, "NSIDC", np.sum(a[idx[(idx >= 0) & (idx < len(a))], 2]), flush=True)
    np.save(work / "nsidc.npy", a)


def map_cells(d, axes):
    # EPSG:3409, spherical Lambert azimuthal equal area south.
    lat, lon = [np.deg2rad(d[k][:].data.astype(float)) for k in ("lat", "lon")]
    rho = 2 * 6371228 * np.sin((np.pi / 2 + lat) / 2)
    x, y = rho * np.sin(lon), rho * np.cos(lon)
    jj, ii = [
        np.rint((q - u[0]) / (u[1] - u[0])).astype(int)
        for q, u in ((x, axes["x"]), (y, axes["y"]))
    ]
    mask = (
        (d["region_mask"][:].data == 1)
        & (ii >= 0)
        & (ii < 116)
        & (jj >= 0)
        & (jj < 158)
    )
    return mask, ii[mask] * 158 + jj[mask]


def read_sar(base, work):
    axes = np.load(work / "axes.npz")
    a = np.zeros((len(DATES), 6, 24, 32), "f4")
    for p in sorted(base.glob("Weddell_SAR_10km_*.nc")):
        if int(p.stem[-4:]) > 2025:
            continue
        with Dataset(p) as d:
            assert (
                d["Polar_Stereographic_Grid"].straight_vertical_longitude_from_pole
                == 45
            )
            assert d["time"].units.startswith("seconds since 2000-01-01")
            assert all(d[k].units == "km" for k in ("dX_mean", "dY_mean"))
            m, cells = map_cells(d, axes)
            t = d["time"][:].data
            assert np.array_equal(d["time_period_end"][:], t) and np.all(t % 86400 == 0)
            idx = (
                np.datetime64("2000-01-01")
                + (t / 86400).astype("timedelta64[D]")
                - START
            ).astype(int)
            for j in range(0, len(t), 24):
                sl = slice(j, j + 24)
                x, y, n, last = [
                    d[k][sl].filled(np.nan)[:, m]
                    for k in ("dX_mean", "dY_mean", "dXY_count", "time_last")
                ]
                ok = (
                    np.isfinite(x + y)
                    & (n > 0)
                    & (last <= t[sl, None])
                    & (np.abs(x) <= 80)
                    & (np.abs(y) <= 80)
                    & (d["status_flag"][sl].data[:, None] < 2)
                )
                uv = np.full((len(x), 2, *SHAPE), np.nan, "f4")
                for b in range(len(x)):
                    s = ok[b]
                    ids = cells[s]
                    if not ids.size:
                        continue
                    count = np.bincount(ids, minlength=116 * 158)
                    valid = count > 0
                    for k, w in enumerate((x[b, s], y[b, s])):
                        uv[b, k].ravel()[valid] = (
                            np.bincount(ids, weights=w, minlength=count.size)[valid]
                            / count[valid]
                        )
                a[idx[sl]] = reduce_motion(uv)
            print(p.stem, "SAR", a[idx, 2].sum(), flush=True)
    np.save(work / "sar_xy.npy", a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("source", choices=["nsidc", "sar"])
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.source == "nsidc":
        read_nsidc(args.data / "NSIDC0116_Weddell_Sea_Ice_Motion", args.work)
    else:
        read_sar(args.data / "Copernicus_SAR_威德尔海海冰漂移_10km", args.work)
