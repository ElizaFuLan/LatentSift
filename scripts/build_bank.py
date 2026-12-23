#!/usr/bin/env python
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift import store
from latentsift.bank import ExperienceBank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', required=True, help='glob of state stores of the training trajectories')
    ap.add_argument('--layer', type=int, required=True, help='last transformer layer of the policy')
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    recs = list(store.iter_records(a.states, layers=[a.layer]))
    if not recs:
        sys.exit(f'no trajectories in {a.states}')
    banks = [(name, ExperienceBank.from_records(recs, a.layer, positive)) for positive, name in ((True, 'pos'), (False, 'neg'))]
    for name, b in banks:
        if not b.vectors:
            sys.exit(f'no {"resolved" if name == "pos" else "unresolved"} trajectory with layer {a.layer} states in '
                     f'{a.states}: bank_{name} would be empty')
    for name, b in banks:
        b.save(os.path.join(a.out_dir, f'bank_{name}.pt'))
        n_traj = len({k for m in b.meta.values() for k, _ in m})
        print(f'bank_{name}: {n_traj} trajectories, ' + ', '.join(f'{c} {v.shape[0]:,} states' for c, v in b.vectors.items()))


if __name__ == '__main__':
    main()
