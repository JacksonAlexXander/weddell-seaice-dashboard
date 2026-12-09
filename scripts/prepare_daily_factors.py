"""Download and align public daily forcing at a reproducible sample of NSIDC cells."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
from urllib.parse import urlencode

import numpy as np
from netCDF4 import Dataset, num2date
from numcodecs import get_codec
from scipy.interpolate import RegularGridInterpolator

GLO_STORE = (
    'https://s3.waw3-1.cloudferro.com/mdl-arco-geo-025/arco/'
    'GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_P1D-m_202311/geoChunked.zarr'
)
WIND_PATH = 'ncep.reanalysis.dailyavgs/surface_gauss/{var}.10m.gauss.{year}.nc'
WIND_FILE = 'https://downloads.psl.noaa.gov/Datasets/'
WIND_SUBSET = 'https://www.psl.noaa.gov/thredds/ncss/grid/Datasets/'



def fetch(url):
    cmd = ['curl', '-fsSL', '--connect-timeout', '15', '--max-time', '45',
           '--retry', '3', '--retry-delay', '1', url]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode:
        raise OSError(f'{url}: {result.stderr.decode().strip()}')
    return result.stdout


def dates_of(time):
    return np.array([str(day)[:10] for day in num2date(
        time[:], time.units, getattr(time, 'calendar', 'standard'))], dtype='datetime64[D]')


def annual_file(root, year):
    return next((root / str(year) / 'yearly').glob('icemotion*.nc'))


def read_motion(root, year, rows, cols):
    with Dataset(annual_file(root, year)) as ds:
        dates = dates_of(ds['time'])
        for name in ('u', 'v'):
            if ds[name].units != 'cm/s':
                raise ValueError(f'Unexpected {name} units in {year}')
        motion = np.stack([ds[name][:, rows, :][:, :, cols]
                           .filled(np.nan) for name in ('u', 'v')], axis=-1)
        mask = ds['valid_mask'][:, rows, :][:, :, cols].filled(0) == 1
        motion[~mask] = np.nan
        return dates, motion


class Glorys:
    def __init__(self, url):
        self.url = url
        self.metadata = json.loads(fetch(url + '/.zmetadata'))['metadata']

    def chunk(self, name, index):
        spec = self.metadata[name + '/.zarray']
        attrs = self.metadata[name + '/.zattrs']
        key = spec.get('dimension_separator', '.').join(map(str, index))
        values = np.frombuffer(get_codec(spec['compressor']).decode(
            fetch(f'{self.url}/{name}/{key}')), spec['dtype']).reshape(spec['chunks'])
        return np.where(values == spec['fill_value'], np.nan,
                        attrs.get('add_offset', 0) + values * attrs.get('scale_factor', 1))

    def axis(self, name):
        dim, = self.metadata[name + '/.zarray']['shape']
        size, = self.metadata[name + '/.zarray']['chunks']
        return np.concatenate([self.chunk(name, (i,))
                               for i in range((dim + size - 1) // size)])[:dim]

    def sample(self, name, target_dates, lat, lon, cache, workers):
        latitude, longitude = self.axis('latitude'), self.axis('longitude')
        indices = [nearest_axis(values, target) for values, target
                   in ((latitude, lat), (longitude, lon))]
        hours = self.axis('time')
        dates = (np.datetime64('1950-01-01T00', 'h') + hours.astype('timedelta64[h]')).astype('datetime64[D]')
        target_idx = np.searchsorted(dates, target_dates)
        if np.any(target_idx >= len(dates)) or not np.array_equal(dates[target_idx], target_dates):
            raise ValueError('Requested GLORYS dates are unavailable')
        shape = self.metadata[name + '/.zarray']['chunks']
        nt, (ny, nx) = shape[0], shape[-2:]
        depth = []
        if len(shape) == 4:
            elevation = self.axis('elevation')
            surface = int(np.argmin(abs(elevation)))
            if abs(elevation[surface]) > 1 or shape[1] != 1:
                raise ValueError('Expected a single GLORYS surface level within 1 m of the surface')
            depth = [surface]
        tasks = {}
        for n, (y, x) in enumerate(zip(*indices)):
            for t in np.unique(target_idx // nt):
                key = (int(t), *depth, int(y // ny), int(x // nx))
                tasks.setdefault(key, []).append((n, int(y % ny), int(x % nx)))

        def extract(task):
            key, points = task
            suffix = '-'.join(map(str, key))
            file = cache / f'{name}-{suffix}.npz'
            point_ids, yy, xx = np.asarray(points).T
            if file.exists():
                with np.load(file, allow_pickle=False) as saved:
                    if np.array_equal(saved['points'], np.asarray(points)):
                        return key[0], point_ids, saved['values']
            chunk = self.chunk(name, key)
            selected = chunk.reshape(nt, ny, nx)[:, yy, xx].astype('float32')
            np.savez_compressed(file, points=np.asarray(points), values=selected)
            return key[0], point_ids, selected

        data = np.full((len(target_dates), len(lat)), np.nan, dtype='float32')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (t, point_ids, values) in enumerate(pool.map(extract, tasks.items()), 1):
                dest = np.flatnonzero(target_idx // nt == t)
                data[np.ix_(dest, point_ids)] = values[target_idx[dest] % nt]
                if i % 60 == 0 or i == len(tasks):
                    print(f'{name}: {i}/{len(tasks)} chunks', flush=True)
        return data


def nearest_axis(axis, values):
    hi = np.searchsorted(axis, values).clip(1, len(axis) - 1)
    return np.where(abs(axis[hi - 1] - values) <= abs(axis[hi] - values), hi - 1, hi)


def download_wind(var, year, cache):
    path = cache / f'{var}-{year}.nc'
    subset = cache / f'{var}-{year}-region.nc'
    if path.is_file():
        return path
    if subset.is_file():
        return subset
    relative = WIND_PATH.format(var=var, year=year)
    query = urlencode({
        'var': var, 'north': -55, 'south': -89, 'west': -67, 'east': 27,
        'time_start': f'{year}-01-01T00:00:00Z',
        'time_end': f'{year}-12-31T00:00:00Z', 'accept': 'netcdf',
    })
    temporary = subset.with_suffix('.tmp')
    try:
        subprocess.run(['curl', '-fsSL', '--connect-timeout', '12', '--max-time', '25',
                        '--output', str(temporary), WIND_SUBSET + relative + '?' + query], check=True)
    except subprocess.CalledProcessError:
        print(f'NOAA subset unavailable for {var} {year}; using the full official file', flush=True)
        subprocess.run(['curl', '-fsSL', '--connect-timeout', '15', '--max-time', '120',
                        '--retry', '3', '--output', str(temporary), WIND_FILE + relative], check=True)
    temporary.replace(subset)
    return subset


def wind_sample(var, path, lat, lon):
    with Dataset(path) as ds:
        v = ds[var]
        if v.units != 'm/s':
            raise ValueError(f'Unexpected {var} units: {v.units}')
        y, x = [np.asarray(ds[name][:], dtype='float64') for name in v.dimensions[-2:]]
        x = (x + 180) % 360 - 180
        yy, xx = np.argsort(y), np.argsort(x)
        field = v[:].filled(np.nan)[:, yy][:, :, xx]
        values = RegularGridInterpolator((y[yy], x[xx]), field.transpose(1, 2, 0),
                                         bounds_error=True)(np.column_stack([lat, lon])).T
        return dates_of(ds[v.dimensions[0]]), values.astype('float32')


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--nsidc-root', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--first-year', type=int, default=1993)
    parser.add_argument('--last-year', type=int, default=2025)
    parser.add_argument('--stride', type=int, default=10)
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--part', choices=('motion', 'wind', 'current', 'ice'), required=True)
    args = parser.parse_args()
    out = args.work_dir
    out.mkdir(parents=True, exist_ok=True)
    grid_file = out / 'grid.npz'
    years = range(args.first_year, args.last_year + 1)
    dates = np.arange(np.datetime64(f'{years.start}-01-01'), np.datetime64(f'{years.stop}-01-01'))
    if args.part == 'motion':
        with Dataset(annual_file(args.nsidc_root, years.start)) as ds:
            rows = np.arange(args.stride // 2, len(ds.dimensions['y']), args.stride)
            cols = np.arange(args.stride // 2, len(ds.dimensions['x']), args.stride)
            lat = ds['latitude'][:].filled(np.nan)[np.ix_(rows, cols)]
            lon = ds['longitude'][:].filled(np.nan)[np.ix_(rows, cols)]
        _, initial = read_motion(args.nsidc_root, years.start, rows, cols)
        valid = ((np.isfinite(initial).all(axis=-1).mean(axis=0) >= 0.05)
                 & (lat >= -80) & (lat <= -60) & (lon >= -60) & (lon <= 20))
        row, col = np.meshgrid(rows, cols, indexing='ij')
        atomic_npz(grid_file, lat=lat[valid], lon=lon[valid], row=row[valid], col=col[valid], dates=dates)
        full = np.full((len(dates), valid.sum(), 2), np.nan, dtype='float32')
        for year in years:
            when, values = read_motion(args.nsidc_root, year, rows, cols)
            dest = np.searchsorted(dates, when)
            if not np.array_equal(dates[dest], when):
                raise ValueError(f'Unexpected dates in NSIDC {year}')
            full[dest] = values[:, valid]
        atomic_npz(out / 'motion.npz', dates=dates, values=full)
        print(f'NSIDC: {len(dates)} calendar days, {valid.sum()} candidate cells', flush=True)
        return

    with np.load(grid_file, allow_pickle=False) as grid:
        lat, lon = grid['lat'], grid['lon']
        if not np.array_equal(grid['dates'], dates):
            raise ValueError('Year range differs from the sampled grid')
    if args.part == 'wind':
        wind = np.full((len(dates), len(lat), 2), np.nan, dtype='float32')
        cache = out / 'noaa'
        cache.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=min(args.workers, 6)) as pool:
            jobs = [(year, name, var, pool.submit(download_wind, var, year, cache))
                    for year in years for name, var in enumerate(('uwnd', 'vwnd'))]
            for year, channel, var, job in jobs:
                when, values = wind_sample(var, job.result(), lat, lon)
                expected = dates[dates.astype('datetime64[Y]') == np.datetime64(str(year), 'Y')]
                if not np.array_equal(when, expected):
                    raise ValueError(f'Unexpected NOAA daily dates for {var} {year}')
                wind[np.searchsorted(dates, when), :, channel] = values
                if channel == 1:
                    print(f'Wind: {year}', flush=True)
        atomic_npz(out / 'wind.npz', dates=dates, values=wind)
    else:
        glorys = Glorys(GLO_STORE)
        cache = out / 'glorys'
        cache.mkdir(exist_ok=True)
        names = ('uo', 'vo') if args.part == 'current' else ('siconc',)
        values = [glorys.sample(name, dates, lat, lon, cache, args.workers) for name in names]
        atomic_npz(out / (args.part + '.npz'), dates=dates, values=np.stack(values, axis=-1))


if __name__ == '__main__':
    main()
