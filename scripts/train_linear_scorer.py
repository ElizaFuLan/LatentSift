#!/usr/bin/env python
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift import linear_scorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', required=True, help='glob of bank-side state stores')
    ap.add_argument('--out', required=True, help='checkpoint path (best validation loss)')
    ap.add_argument('--lr', type=float, default=3e-6)
    ap.add_argument('--weight_decay', type=float, default=1e-5)
    ap.add_argument('--accum', type=int, default=16, help='trajectories per optimiser step')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--val_frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=None, help='initialisation seed (optional)')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    linear_scorer.train(a.states, a.out, lr=a.lr, weight_decay=a.weight_decay, accum=a.accum, epochs=a.epochs,
                        val_frac=a.val_frac, seed=a.seed, log=lambda s: print(s, flush=True))


if __name__ == '__main__':
    main()
