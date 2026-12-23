#!/usr/bin/env python
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift import linear_scorer, store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--head', required=True)
    ap.add_argument('--states', required=True, help='glob of candidate-side state stores')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    head = linear_scorer.load(a.head)
    s = linear_scorer.score(head, a.states)
    s.update({k: float('-inf') for k in store.unrecorded(a.states)})    # no completed step: ranked lowest
    rows = [{'instance_id': k.rpartition('#')[0], 'rollout_idx': int(k.rpartition('#')[2]), 'q_lin': v} for k, v in s.items()]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    print(f'{len(rows)} candidates -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
