#!/usr/bin/env python
"""One row per candidate with everything the hybrid cascade reads: the outcome label, the regression and generated-test
signals (Stages 2-3), the EF verifier score and its tokens (Stages 1 and 4), and the LatentSift filter score."""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift.channels import CHANNELS
from latentsift.distance import group_by_instance, min_rank_fusion
from latentsift.fusion import filter_scores
from latentsift.trajectory import RUN_RE, instance_id_of, rollout_idx_of


def candidates(pattern):
    from r2egym.agenthub.trajectory.trajectory import Trajectory
    rows, seen, dropped = [], set(), 0
    for path in sorted(glob.glob(pattern), key=lambda p: int(RUN_RE.search(os.path.basename(p)).group(1))):
        ridx = rollout_idx_of(path)
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:                              # a torn last line of an interrupted run
                continue
            iid = (r.get('ds') or {}).get('instance_id') or instance_id_of(r.get('docker_image', ''))
            if (iid, ridx) in seen:
                continue
            seen.add((iid, ridx))
            try:
                reg = Trajectory(**r).regression_pass_count
            except Exception:
                dropped += 1
                continue
            tests = r.get('reproduction_test_scores')
            rows.append({'instance_id': iid, 'rollout_idx': ridx, 'resolved': float(r.get('reward') or 0.0) >= .5,
                         'regression_pass_count': int(reg),
                         'reproduction_test_score': float(sum(tests)) if tests else np.nan})
    return pd.DataFrame(rows), dropped


def latentsift_filter(df, distance, linear):
    d = pd.read_parquet(distance)
    d['key'] = d.instance_id + '#' + d.rollout_idx.astype(str)
    lin = pd.read_parquet(linear)
    lin = dict(zip(lin.instance_id + '#' + lin.rollout_idx.astype(str), lin.q_lin))
    keys = (df.instance_id + '#' + df.rollout_idx.astype(str)).tolist()
    per_channel = {c: {k: v for k, v in zip(d.key, d[f'q_{c}']) if pd.notna(v)} for c in CHANNELS}
    groups = group_by_instance(keys)
    s_dist = min_rank_fusion(per_channel, groups)
    s = filter_scores(s_dist, {k: lin.get(k, -np.inf) for k in keys}, groups)
    return [s[k] for k in keys]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', required=True, help='trajectory JSONL files after tts/run_execution_tests.sh')
    ap.add_argument('--ef', required=True, help='parquet written by tts/score_ef_verifier.py')
    ap.add_argument('--distance', required=True, help='parquet written by scripts/score_distance.py')
    ap.add_argument('--linear', required=True, help='parquet written by scripts/score_linear_scorer.py')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    df, dropped = candidates(a.glob)
    df['reproduction_test_score'] = df.reproduction_test_score.fillna(df.reproduction_test_score.min() - 1.0)
    ef = pd.read_parquet(a.ef).drop_duplicates(subset=['instance_id', 'rollout_idx'])
    df = df.merge(ef, on=['instance_id', 'rollout_idx'], how='left')
    n_all = len(df)
    df = df[df.ef_score.notna()].reset_index(drop=True)
    df['filter_score'] = latentsift_filter(df, a.distance, a.linear)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f'{len(df)} candidates, {df.instance_id.nunique()} task instances; left out {n_all - len(df)} without an EF '
          f'score and {dropped} without a regression result -> {a.out}')


if __name__ == '__main__':
    main()
