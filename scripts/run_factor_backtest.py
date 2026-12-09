"""Backtest nested Weddell Sea drift models and export a site snapshot and fitted weights."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.factor_model import (FEATURE_NAMES, GROUPS, STAGES, STOPS, TrainingMoments, design_matrix)

PENALTIES = (0.0003, 0.003, 0.03, 0.15)
MODELS = ('persistence', *STAGES, 'rolling')
LABELS = {
    'persistence': '上一日漂移', 'history': '历史漂移基线', 'wind': '+ 风场',
    'current': '+ 表层流', 'ice': '+ 逐日冰况', 'rolling': '按往年误差自动选模',
}


def read_inputs(path):
    with np.load(path / 'grid.npz', allow_pickle=False) as grid:
        fields = {name: grid[name] for name in grid.files}
    days, points = len(fields['dates']), len(fields['lat'])
    for key, channels in (('motion', 2), ('wind', 2), ('current', 2), ('ice', 1)):
        with np.load(path / f'{key}.npz', allow_pickle=False) as item:
            if not np.array_equal(item['dates'], fields['dates']):
                raise ValueError(f'Dates do not match the sampled grid: {key}')
            data = item['values']
            if data.shape != (days, points, channels):
                raise ValueError(f'Unexpected {key} dimensions: {data.shape}')
            fields[key] = data
    ice = fields['ice']
    if np.any(np.isfinite(ice) & ((ice < -1e-4) | (ice > 1.01))):
        raise ValueError('GLORYS ice concentration must be in [0, 1]')
    fields['ice'] = np.clip(ice, 0, 1)
    return fields


def samples_in_year(data, year):
    dates = data['dates']
    t = np.flatnonzero((dates.astype('datetime64[Y]').astype(int) + 1970 == year)
                       & (np.arange(len(dates)) >= 2))
    motion, wind, current, ice = [data[key] for key in ('motion', 'wind', 'current', 'ice')]
    last = motion[t - 1]
    histories = (np.isfinite(last).all(axis=-1) & np.isfinite(motion[t - 2]).all(axis=-1))
    observed = np.isfinite(motion[t]).all(axis=-1)
    complete = (histories & observed & np.isfinite(wind[t - 1]).all(axis=-1)
                & np.isfinite(current[t - 1]).all(axis=-1)
                & np.isfinite(ice[t - 1, :, 0]) & np.isfinite(ice[t - 2, :, 0]))
    day, cell = np.nonzero(complete)
    time = t[day]
    features = design_matrix(dates[time], data['lat'][cell], data['lon'][cell],
                             motion[time - 1, cell], motion[time - 2, cell],
                             wind[time - 1, cell], current[time - 1, cell],
                             ice[time - 1, cell, 0], ice[time - 2, cell, 0])
    return time, cell, features, motion[time, cell], last[day, cell], int((observed & histories).sum())


def measure(predicted, truth):
    errors = np.linalg.norm(predicted - truth, axis=1)
    return {
        'rmse': round(float(np.sqrt(np.mean(errors**2))), 4),
        'mae': round(float(np.mean(errors)), 4),
        'sse': float(np.sum(errors**2, dtype='float64')),
    }


def group_shares(fit, features):
    """Relative RMS of each fitted, centered group on the scored sample."""
    features = (features - fit.mean) / fit.scale
    starts = [0, *STOPS[:-1]]
    sizes = {}
    for group, start, end in zip(GROUPS, starts, STOPS):
        if start >= len(fit.mean):
            break
        partial = features[:, start:end] @ fit.coefficients[start:end]
        sizes[group] = np.sqrt(np.mean(np.sum(partial**2, axis=1)))
    total = sum(sizes.values())
    return {key: round(100 * float(value / total), 2) if total else 0.0
            for key, value in sizes.items()}


def daily_means(dates, idx, observed, predictions):
    days, inverse, counts = np.unique(idx, return_inverse=True, return_counts=True)
    series = {
        key: np.round(np.bincount(inverse, weights=np.linalg.norm(value, axis=1)) / counts, 3).tolist()
        for key, value in {'observed': observed, **predictions}.items()
    }
    return {'dates': [str(dates[i]) for i in days], 'n': counts.tolist(), **series}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def run(inputs, snapshot, local_output, first_evaluation):
    data = read_inputs(inputs)
    date_years = data['dates'].astype('datetime64[Y]').astype(int) + 1970
    first, last = int(date_years[0]), int(date_years[-1])
    if not first + 2 <= first_evaluation <= last:
        raise ValueError('Require at least two initial years and one evaluation year')
    local_output.mkdir(parents=True, exist_ok=True)
    moments = TrainingMoments()
    prior_sse = np.zeros((len(STAGES), len(PENALTIES)))
    records = []
    total = {model: 0.0 for model in MODELS}
    count = 0
    for year in range(first, last + 1):
        idx, cell, features, observed, persistence, eligible = samples_in_year(data, year)
        if len(idx) == 0 or len(idx) / eligible < 0.50:
            raise ValueError(f'{year} has insufficient common forcing coverage ({len(idx)}/{eligible})')
        if year >= first_evaluation - 1:
            # Freeze the annual configuration before referencing this year's labels.
            choice = np.argmin(prior_sse, axis=1) if year >= first_evaluation else np.full(len(STAGES), 2)
            selected = int(np.argmin(prior_sse[np.arange(len(STAGES)), choice]))
            fits = [[moments.fit(stop, penalty) for penalty in PENALTIES] for stop in STOPS]
            candidates = [[fit.predict(features[:, :stop]) for fit in stage]
                          for stop, stage in zip(STOPS, fits)]
            predictions = {name: candidates[i][choice[i]] for i, name in enumerate(STAGES)}
            predictions.update(persistence=persistence, rolling=predictions[STAGES[selected]])
            if year >= first_evaluation:
                scores = {key: measure(value, observed) for key, value in predictions.items()}
                for key, score in scores.items():
                    total[key] += score.pop('sse')
                count += len(idx)
                record = {
                    'year': year, 'train_through': year - 1, 'n': len(idx),
                    'eligible': eligible, 'cells': len(np.unique(cell)), 'scores': scores,
                    'rolling_stage': STAGES[selected],
                    'weights': {name: group_shares(fits[i][choice[i]], features[:, :STOPS[i]])
                                for i, name in enumerate(STAGES)},
                    'penalties': {name: PENALTIES[choice[i]] for i, name in enumerate(STAGES)},
                    'daily': daily_means(data['dates'], idx, observed, predictions),
                }
                records.append(record)
                np.savez_compressed(local_output / f'{year}.npz', date=data['dates'][idx],
                                    row=data['row'][cell], col=data['col'][cell], observed=observed,
                                    **{key: value.astype('float32') for key, value in predictions.items()})
                print(f"{year}: {len(idx):,} samples; vector RMSE " +
                      ', '.join(f"{key}={value['rmse']:.3f}" for key, value in scores.items()), flush=True)
            for i, candidate in enumerate(candidates):
                for j, prediction in enumerate(candidate):
                    prior_sse[i, j] += np.sum((prediction - observed)**2, dtype='float64')
        # This year's errors and observations become available for the following year.
        moments.add(features, observed)

    penalties = np.argmin(prior_sse, axis=1)
    champion = int(np.argmin(prior_sse[np.arange(len(STAGES)), penalties]))
    weights = {
        'version': 1, 'train_from': first, 'train_through': last, 'units': 'cm/s',
        'lead_days': 1, 'vector_basis': 'NSIDC Southern EASE-Grid', 'selected_stage': STAGES[champion],
        'models': {key: {
            'features': FEATURE_NAMES[:STOPS[i]], 'penalty': PENALTIES[penalties[i]],
            **moments.fit(STOPS[i], PENALTIES[penalties[i]]).as_dict(),
        } for i, key in enumerate(STAGES)},
    }
    output = {
        'version': 1, 'first_training_year': first, 'first_scored_year': first_evaluation,
        'last_scored_year': last, 'lead_days': 1, 'samples': count,
        'candidate_cells': len(data['lat']), 'labels': LABELS, 'stages': MODELS,
        'pooled_rmse': {key: round(float(np.sqrt(value / count)), 4) for key, value in total.items()},
        'years': records,
    }
    write_json(snapshot, output)
    write_json(snapshot.with_name('factor-weights.json'), weights)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--local-output', type=Path, required=True)
    parser.add_argument('--first-evaluation', type=int, default=1998)
    args = parser.parse_args()
    run(args.inputs, args.snapshot, args.local_output, args.first_evaluation)


if __name__ == '__main__':
    main()
