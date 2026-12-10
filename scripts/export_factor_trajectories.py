"""Publish scored 24-hour drift vectors as one lazy-loadable JSON file per year."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from run_factor_backtest import STAGES, measure, write_json


def read_predictions(path, stages):
    with np.load(path, allow_pickle=False) as archive:
        dates = archive['date'].astype('datetime64[D]')
        cells = np.column_stack((archive['row'], archive['col']))
        vectors = {name: archive[name].astype('float64') for name in ('observed', *stages)}
    if (not len(dates) or len(cells) != len(dates) or np.isnat(dates).any()
            or any(data.shape != (len(dates), 2) or not np.isfinite(data).all()
                   for data in vectors.values())):
        raise ValueError(f'{path}: incomplete date, grid point or vector data')
    return dates, cells, vectors


def pack_trajectories(year, dates, cells, vectors, coordinates):
    unique_cells, cell_ids = np.unique(cells, axis=0, return_inverse=True)
    entries = []
    for cell_id, (row, col) in enumerate(unique_cells):
        samples = np.flatnonzero(cell_ids == cell_id)
        samples = samples[np.argsort(dates[samples])]
        cell_dates = dates[samples]
        if len(np.unique(cell_dates)) != len(cell_dates):
            raise ValueError(f'{year}: duplicate date at row {row}, column {col}')
        values = {name: data[samples] for name, data in vectors.items()}
        scores = {}
        for stage, value in values.items():
            if stage == 'observed':
                continue
            score = measure(value, values['observed'])
            scores[stage] = {key: score[key] for key in ('mae', 'rmse')}
        lat, lon = coordinates[(row, col)]
        entries.append({
            'row': int(row), 'col': int(col), 'lat': round(float(lat), 4), 'lon': round(float(lon), 4),
            'dates': cell_dates.astype(str).tolist(), 'scores': scores,
            'vectors': {name: np.round(data, 4).ravel().tolist() for name, data in values.items()},
        })
    return {'version': 1, 'year': year, 'cells': entries}


def export_year(record, predictions, coordinates):
    year = record['year']
    stages = ('persistence', *STAGES)
    dates, cells, vectors = read_predictions(predictions / f'{year}.npz', stages)
    unique_dates, counts = np.unique(dates, return_counts=True)
    data = pack_trajectories(year, dates, cells, vectors, coordinates)
    if (len(dates) != record['n'] or len(data['cells']) != record['cells']
            or unique_dates.astype(str).tolist() != record['daily']['dates']
            or counts.tolist() != record['daily']['n']):
        raise ValueError(f'{year}: trajectory samples do not match the regional backtest')
    for stage in stages:
        score = measure(vectors[stage], vectors['observed'])
        if any(abs(score[key] - record['scores'][stage][key]) > 0.00011 for key in ('mae', 'rmse')):
            raise ValueError(f'{year}: {stage} trajectory errors do not match the regional backtest')
    return data


def read_coordinates(path):
    with np.load(path, allow_pickle=False) as grid:
        return dict(zip(zip(grid['row'], grid['col']), zip(grid['lat'], grid['lon'])))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()

    snapshot = json.loads(args.snapshot.read_text(encoding='utf-8'))
    coordinates = read_coordinates(args.grid)
    for record in snapshot['years']:
        data = export_year(record, args.predictions, coordinates)
        write_json(args.out_dir / f"{record['year']}.json", data)


if __name__ == '__main__':
    main()
