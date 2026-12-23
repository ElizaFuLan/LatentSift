#!/usr/bin/env python
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift import store, trajectory
from latentsift.states import assemble, select_fragments


def load_fragments(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:
        sys.exit(f'cannot read fragment file {path}: {type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fragments', required=True, help='glob of fragment files written by generation/serve_policy.py')
    ap.add_argument('--trajectories', help='glob of trajectory files (R2E-Gym format) that carry the outcome labels')
    ap.add_argument('--labels', help='JSON {key: reward} instead of --trajectories')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--shard_size', type=int, default=20)
    a = ap.parse_args()
    labels = json.load(open(a.labels)) if a.labels else trajectory.read_labels(a.trajectories)
    files = sorted(glob.glob(a.fragments))

    meta = defaultdict(list)
    for fi, f in enumerate(files):
        for j, fr in enumerate(load_fragments(f)):
            meta[fr['key']].append({'turn': fr['turn'], 'time': fr['time'], 'loc': (fi, j)})
    wanted, last_file = {}, {}
    for key, m in meta.items():
        sel = select_fragments(m)
        wanted.update({x['loc']: key for x in sel})
        last_file[key] = max(x['loc'][0] for x in sel)

    w = store.ShardWriter(a.out_dir, a.shard_size)
    pending, n_ok = defaultdict(list), 0
    for fi, f in enumerate(files):
        for j, fr in enumerate(load_fragments(f)):
            if (fi, j) in wanted:
                pending[fr['key']].append(fr)
        for key in [k for k in pending if last_file[k] == fi]:
            frags = pending.pop(key)
            if w.index.get(key, {}).get('shard', -1) >= 0:      # already in the store
                continue
            if key not in labels:
                w.skip(key, 'no_label')
                continue
            rec = assemble(frags, labels[key])
            if rec is None:
                w.skip(key, 'no_complete_step', labels[key])
                continue
            w.add(key, rec)
            n_ok += 1
    for key in labels:
        if key not in w:
            w.skip(key, 'no_fragment', labels[key])
    w.flush()
    print(f'{n_ok} trajectories -> {a.out_dir} ({len(meta)} recorded, {len(labels)} labelled)', flush=True)
    if not any(v.get('shard', -1) >= 0 for v in w.index.values()):
        sys.exit('no trajectory assembled: the fragments carry no labelled trajectory key (see README.md, Candidate generation)')


if __name__ == '__main__':
    main()
