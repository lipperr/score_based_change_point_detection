"""Evaluate the three frozen selections on one fresh shared test bank."""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import time

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf

from mixture_runner import (ROOT, collect_statistics, plot_changepoint,
                            source_fingerprints, summarize_crossings, write_csv, write_json)


SELECTIONS = [
    ('SET', 'results/mixture_4_4/fs_degree4_seed20261016/validation.json', 2,
     'results/mixture_4_4/fs_degree4_seed20261016/test_candidate_2.json'),
    ('FLH', 'results/mixture_flh_search_3/flh_degree4_seed20261016/validation.json', 3,
     'results/mixture_flh_test_tradeoffs/test_selection_0.json'),
    ('FALCON', 'results/mixture_falcon_windows_0/falcon_degree0_seed20261016/validation.json', 44,
     'results/mixture_falcon_windows_0/falcon_degree0_seed20261016/test_candidate_44.json'),
]


def frozen_selection(name, filename, candidate_id, previous_file):
    path = ROOT / filename
    document = json.loads(path.read_text())
    candidate, = [c for c in document['candidates'] if c['candidate_id'] == candidate_id]
    if candidate.get('status') != 'ok' or candidate.get('threshold') is None:
        raise ValueError(f'{name}: missing successful calibration')
    if not np.isfinite(candidate['threshold']):
        raise ValueError(f'{name}: non-finite threshold')
    current = source_fingerprints(candidate['algorithm'])
    # The runner acquired new grid options since the original SET/FLH runs.
    # All algorithm, basis and generator sources must still match exactly.
    saved = document['source_fingerprints']
    algorithm_saved = {k: v for k, v in saved.items() if k != 'mixture_runner.py'}
    algorithm_current = {k: v for k, v in current.items() if k != 'mixture_runner.py'}
    if algorithm_saved != algorithm_current:
        raise ValueError(f'{name}: algorithm or generator changed since calibration')
    previous = json.loads((ROOT / previous_file).read_text())
    if (previous['candidate']['algorithm'] != candidate['algorithm']
            or previous['candidate']['threshold'] != candidate['threshold']):
        raise ValueError(f'{name}: previous test used a different detector')
    return {'name': name, 'validation_file': filename, 'candidate': candidate,
            'validation_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'data': document['data'], 'saved_source_fingerprints': saved,
            'current_source_fingerprints': current,
            'runner_changed': saved.get('mixture_runner.py') != current.get('mixture_runner.py'),
            'previous_test_file': previous_file, 'previous_summary': previous['summary']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, help='Omit to draw and record a fresh random seed')
    parser.add_argument('--reuse-original-bank', action='store_true',
                        help='Explicitly rerun the previously examined original test bank')
    parser.add_argument('--overwrite', action='store_true',
                        help='Archive existing output contents before replacing them')
    args = parser.parse_args()
    selections = [frozen_selection(*spec) for spec in SELECTIONS]
    if any(s['data'] != selections[0]['data'] for s in selections[1:]):
        raise ValueError('Saved experiments must have identical data configurations')
    original_seed = selections[0]['data']['seed']
    seed = (original_seed if args.reuse_original_bank and args.seed is None else
            secrets.randbits(128) if args.seed is None else args.seed)
    if args.reuse_original_bank and seed != original_seed:
        raise ValueError('--reuse-original-bank requires the original seed')
    if seed < 0 or (seed == original_seed and not args.reuse_original_bank):
        raise ValueError('Use a new nonnegative seed')
    if args.output.exists() and args.overwrite:
        archive = args.output / 'archive' / f'run_{secrets.token_hex(6)}'
        archive.mkdir(parents=True)
        for entry in list(args.output.iterdir()):
            if entry.name != 'archive':
                shutil.move(str(entry), archive / entry.name)
        print(f'Previous output archived in {archive}', flush=True)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    data_config = dict(selections[0]['data'], seed=seed, part='test')
    manifest = {'selection_policy': ('frozen_original_bank_rerun' if args.reuse_original_bank
                                      else 'fixed_before_fresh_bank_evaluation'),
                'previously_examined_test_bank': args.reuse_original_bank,
                'test_data': data_config, 'numpy_version': np.__version__,
                'evaluation_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'thresholds_recalibrated': False, 'selections': selections}
    write_json(args.output / 'manifest.json', manifest)
    # The generator also constructs unused banks; none is used for calibration.
    dataset = instantiate(OmegaConf.create(data_config))
    bank_path = args.output / 'test_bank.npz'
    np.savez_compressed(bank_path, data=dataset.get_data_cp(), cps=dataset.get_cps())
    bank_hash = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    manifest['test_bank_sha256'] = bank_hash
    write_json(args.output / 'manifest.json', manifest)
    print(f'Shared bank saved; seed={seed}; original_bank={args.reuse_original_bank}', flush=True)
    summary_rows, comparison_rows = [], []
    for selection in selections:
        name, candidate = selection['name'], selection['candidate']
        directory = args.output / name.lower()
        directory.mkdir()
        (directory / 'validation_snapshot.json').write_bytes((ROOT / selection['validation_file']).read_bytes())
        print(f'Testing {name}: {candidate["parameters"]}; threshold={candidate["threshold"]}', flush=True)
        started = time.perf_counter()
        statistics = collect_statistics(candidate['algorithm'], dataset.get_data_cp())
        elapsed = time.perf_counter() - started
        summary, runs = summarize_crossings(statistics, candidate['threshold'], dataset.get_cps())
        delays = [r['delay'] for r in runs if r['delay'] is not None]
        details = {'DD_median': float(np.median(delays)) if delays else None,
                   'DD_max': max(delays) if delays else None}
        result = {**selection, 'test_data': data_config, 'test_bank_sha256': bank_hash,
                  'summary': summary, **details, 'test_runs': runs, 'runtime_seconds': elapsed}
        write_json(directory / 'test.json', result)
        write_csv(directory / 'test_runs.csv', runs)
        np.savez_compressed(directory / 'statistics.npz', statistics=np.stack(statistics))
        plot_changepoint(dataset, statistics, candidate['threshold'], directory / 'test.png', name)
        summary_rows.append({'algorithm': name, **summary, **details, 'threshold': candidate['threshold']})
        previous = selection['previous_summary']
        comparison_rows.append({'algorithm': name,
            **{f'old_{k}': previous[k] for k in previous},
            **{f'new_{k}': summary[k] for k in summary},
            **{f'delta_{k}': summary[k] - previous[k] for k in summary
               if summary[k] is not None and previous[k] is not None}})
        write_csv(args.output / 'summary.csv', summary_rows)
        write_csv(args.output / 'comparison.csv', comparison_rows)
        print(f'{name}: {summary}', flush=True)


if __name__ == '__main__':
    main()
