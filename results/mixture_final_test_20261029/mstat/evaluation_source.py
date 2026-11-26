"""Append one frozen detector evaluation to an existing shared test bank."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mixture_compare import load_candidate
from mixture_runner import (collect_statistics, plot_changepoint, summarize_crossings,
                            write_csv, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--candidate-id', type=int, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--allow-ineligible', action='store_true')
    args = parser.parse_args()
    if not args.name.isalnum():
        raise ValueError('Use an alphanumeric algorithm label')
    manifest_path = args.folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    document, candidate = load_candidate(args.validation, args.candidate_id, args.allow_ineligible)
    if dict(document['data'], part='test') != manifest['test_data']:
        raise ValueError('Saved validation data configuration does not match the shared bank')
    bank_path = args.folder / 'test_bank.npz'
    if hashlib.sha256(bank_path.read_bytes()).hexdigest() != manifest['test_bank_sha256']:
        raise ValueError('Shared test bank checksum mismatch')
    with np.load(bank_path) as bank:
        data, cps = bank['data'].copy(), bank['cps'].copy()
    dataset = SimpleNamespace(get_data_cp=lambda: data, get_cps=lambda: cps)
    directory = args.folder / args.name.lower()
    directory.mkdir(exist_ok=False)
    selection = {'name': args.name, 'validation_file': str(args.validation.resolve()),
                 'candidate': candidate, 'source_fingerprints': document['source_fingerprints'],
                 'validation_sha256': hashlib.sha256(args.validation.read_bytes()).hexdigest(),
                 'test_data': manifest['test_data'], 'test_bank_sha256': manifest['test_bank_sha256'],
                 'allow_ineligible': args.allow_ineligible,
                 'evaluation_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(directory / 'selection.json', selection)
    (directory / 'validation_snapshot.json').write_bytes(args.validation.read_bytes())
    print(f'Testing {args.name} on existing bank: {candidate["parameters"]}; '
          f'frozen threshold={candidate["threshold"]}', flush=True)
    statistics = collect_statistics(candidate['algorithm'], data)
    summary, runs = summarize_crossings(statistics, candidate['threshold'], cps)
    delays = [r['delay'] for r in runs if r['delay'] is not None]
    details = {'DD_median': float(np.median(delays)) if delays else None,
               'DD_max': max(delays) if delays else None}
    write_json(directory / 'test.json', {**selection, 'summary': summary, **details, 'test_runs': runs})
    write_csv(directory / 'test_runs.csv', runs)
    np.savez_compressed(directory / 'statistics.npz', statistics=np.stack(statistics))
    plot_changepoint(dataset, statistics, candidate['threshold'], directory / 'test.png', args.name)
    with (args.folder / 'summary.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if any(row['algorithm'] == args.name for row in rows):
        raise ValueError('Algorithm already exists in the summary')
    rows.append({'algorithm': args.name, **summary, **details, 'threshold': candidate['threshold']})
    write_csv(args.folder / 'summary.csv', rows)
    manifest.setdefault('additional_evaluations', {})[args.name] = selection
    write_json(manifest_path, manifest)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
