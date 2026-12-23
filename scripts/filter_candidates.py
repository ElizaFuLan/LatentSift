#!/usr/bin/env python
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift.distance import group_by_instance
from latentsift.fusion import filter_scores, stage1_keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--distance', required=True)
    ap.add_argument('--linear', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = pd.read_parquet(a.distance)
    l = pd.read_parquet(a.linear)
    df = d.merge(l, on=['instance_id', 'rollout_idx'], how='inner')
    assert len(df) == len(d) == len(l), 'distance and linear scores cover different candidates'
    df['key'] = df.instance_id + '#' + df.rollout_idx.astype(str)
    groups = group_by_instance(df.key)
    s = filter_scores(dict(zip(df.key, df.s_dist)), dict(zip(df.key, df.q_lin)), groups)
    df['filter_score'] = df.key.map(s)
    kept = {k for ks in groups.values() for k in stage1_keep(ks, s)}
    df['retained'] = df.key.isin(kept)
    df.drop(columns='key').to_parquet(a.out, index=False)
    print(f'{len(df)} candidates, {df.instance_id.nunique()} task instances, {int(df.retained.sum())} retained -> {a.out}')


if __name__ == '__main__':
    main()
