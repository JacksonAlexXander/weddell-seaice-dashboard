"""Export the archived Antigravity-reviewed SimVP backtest to the dashboard."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from export_factor_trajectories import pack_trajectories, read_coordinates, read_predictions
from run_factor_backtest import daily_means, measure, write_json


LABELS = {
    'original': '原版 SimVP',
    'calibrated': '仅历史残差校准',
    'wind': '+ 风场',
    'geostrophic': '+ 海表地转流速',
    'ice': '+ 逐日冰况',
}


def export(protocol, predictions, coordinates, output):
    stages = tuple(LABELS)
    years = protocol['score_years']
    if list(stages) != protocol['models'] or not years or sorted(set(years)) != years:
        raise ValueError('Unexpected stage or year in the SimVP audit protocol')

    records = []
    squared_errors = dict.fromkeys(stages, 0.0)
    absolute_errors = dict.fromkeys(stages, 0.0)
    for year in years:
        dates, cells, vectors = read_predictions(predictions / f'{year}.npz', stages)
        if np.any(dates.astype('datetime64[Y]').astype(int) + 1970 != year):
            raise ValueError(f'{year}: predictions include dates outside the scoring year')
        trajectories = pack_trajectories(year, dates, cells, vectors, coordinates)
        days, day_ids = np.unique(dates, return_inverse=True)
        count, cell_count = len(dates), len(trajectories['cells'])
        coverage = protocol['coverage'][str(year)]
        if (count, len(days), cell_count) != tuple(coverage[key] for key in
                ('common_count', 'common_dates', 'common_cells')):
            raise ValueError(f'{year}: common coverage differs from the audit protocol')

        truth = vectors['observed']
        models = {stage: vectors[stage] for stage in stages}
        scores = {stage: measure(value, truth) for stage, value in models.items()}
        for stage, score in scores.items():
            squared_errors[stage] += score.pop('sse')
            absolute_errors[stage] += np.linalg.norm(models[stage] - truth, axis=1).sum()
        records.append({
            'year': year, 'train_through': year - 1, 'n': count, 'cells': cell_count,
            'scores': scores, 'daily': daily_means(days, day_ids, truth, models),
        })
        write_json(output / 'simvp-trajectories' / f'{year}.json', trajectories)

    total = sum(record['n'] for record in records)
    write_json(output / 'simvp-backtest.json', {
        'version': 1, 'lead_days': 1, 'first_scored_year': years[0], 'last_scored_year': years[-1],
        'samples': total, 'labels': LABELS, 'stages': stages, 'years': records,
        'pooled_rmse': {stage: round(float(np.sqrt(squared_errors[stage] / total)), 6) for stage in stages},
        'pooled_mae': {stage: round(float(absolute_errors[stage] / total), 6) for stage in stages},
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    export(protocol, args.predictions, read_coordinates(args.grid), args.out_dir)


if __name__ == '__main__':
    main()
