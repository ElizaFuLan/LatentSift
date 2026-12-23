#!/usr/bin/env python
import argparse
import os
import pickle
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift import store
from latentsift.bank import ExperienceBank
from latentsift.channels import CHANNELS
from latentsift.distance import group_by_instance, min_rank_fusion, step_margins, step_weighted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank_dir', required=True)
    ap.add_argument('--states', required=True, help='glob of candidate-side state stores')
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    pos = ExperienceBank.load(os.path.join(a.bank_dir, 'bank_pos.pt'), a.device)
    neg = ExperienceBank.load(os.path.join(a.bank_dir, 'bank_neg.pt'), a.device)
    margins, q, reward = {ch: {} for ch in CHANNELS}, {ch: {} for ch in CHANNELS}, {}
    for n, (key, rec) in enumerate(store.iter_records(a.states, layers=[a.layer]), 1):
        reward[key] = float(float(rec['reward']) >= .5)
        for ch in CHANNELS:
            x = rec[ch][a.layer]
            if x is not None and x.shape[0] > 0:
                margins[ch][key] = step_margins(pos, neg, ch, x.float())
                q[ch][key] = step_weighted(margins[ch][key])
        if n % 500 == 0:
            print(f'  [{n}]', flush=True)
    for k, r in store.unrecorded(a.states).items():     # no completed step: ranked lowest in every channel
        reward[k] = float(float(r) >= .5)
    s_dist = min_rank_fusion(q, group_by_instance(reward))
    rows = []
    for k in reward:
        iid, _, ridx = k.rpartition('#')
        rows.append({'instance_id': iid, 'rollout_idx': int(ridx), 'reward': reward[k],
                     **{f'q_{ch}': q[ch].get(k) for ch in CHANNELS}, 's_dist': s_dist[k]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_parquet(a.out + '.parquet', index=False)
    pickle.dump(margins, open(a.out + '_margins.pkl', 'wb'))
    print(f'{len(rows)} candidates -> {a.out}.parquet', flush=True)

if __name__ == '__main__':
    main()
