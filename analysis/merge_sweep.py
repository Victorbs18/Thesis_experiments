"""
Merge a sweep that was run one algorithm per output folder into the single folder the analysis reads.

    python analysis/merge_sweep.py results_acs_onehot results/acsincomeonehot/test_env9/cnn/random_pertrial

<src>/<ALGO>/**/records.json      -> <dst>/records.json   (records of all algorithms concatenated)
<src>/<ALGO>/**/models/*          -> <dst>/models/*       (predictions, probabilities, labels; copied)

Label / metadata files written by several algorithms must be identical, otherwise the script stops.
Nothing in <src> is changed.
"""
import argparse
import filecmp
import glob
import json
import os
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dst')
    args = p.parse_args()

    record_files = sorted(glob.glob(os.path.join(args.src, '*', '**', 'records.json'), recursive=True))
    if not record_files:
        raise SystemExit(f'no records.json under {args.src}')
    if os.path.exists(os.path.join(args.dst, 'records.json')):
        raise SystemExit(f'{args.dst}/records.json already exists: not overwriting')

    models_dst = os.path.join(args.dst, 'models')
    os.makedirs(models_dst, exist_ok=True)
    records, copied, shared = [], 0, 0
    for rf in record_files:
        recs = json.load(open(rf))
        records += recs
        models_src = os.path.join(os.path.dirname(rf), 'models')
        files = sorted(os.listdir(models_src)) if os.path.isdir(models_src) else []
        for name in files:
            s, d = os.path.join(models_src, name), os.path.join(models_dst, name)
            if os.path.exists(d):
                if not filecmp.cmp(s, d, shallow=False):
                    raise SystemExit(f'{name} differs between algorithm folders')
                shared += 1
                continue
            shutil.copy2(s, d)
            copied += 1
        algos = sorted({r['algorithm'] for r in recs})
        print(f'{rf}: {len(recs)} records {algos}, {len(files)} files')

    keys = [(r['algorithm'], r['args']['hparams_seed'], r['args']['trial_seed']) for r in records]
    if len(keys) != len(set(keys)):
        raise SystemExit('duplicate (algorithm, hparams_seed, trial_seed) records')
    json.dump(records, open(os.path.join(args.dst, 'records.json'), 'w'))
    print(f'-> {args.dst}: {len(records)} records, {copied} files copied, {shared} identical shared files skipped')


if __name__ == '__main__':
    main()
