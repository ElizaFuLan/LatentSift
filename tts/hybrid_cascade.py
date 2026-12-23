#!/usr/bin/env python
import argparse
import json
import os
import time
from math import comb

import numpy as np
import pandas as pd

TESTGEN_COST = 244305.27        # mean tokens per test-generation call
RANDOM_GATE_SEED = 20260918     # random-filter reference; separate from the draw generator
ARMS = ('official', 'filter_score')     # Stage 1: the EF verifier, or the LatentSift filter


def cascade(gate, reg, rep, ef, y, idx):
    s = [(reg[i], rep[i], ef[i], gate[i], i) for i in idx]
    s.sort(reverse=True, key=lambda x: (x[3], x[0], x[1]))                    # Stage 1
    s = s[:max(3, int(len(s) * 0.5))]
    kept_correct = float(any(y[x[4]] for x in s))
    s.sort(reverse=True, key=lambda x: (x[0], x[2], x[1]))                    # Stage 2
    top = s[0][0]
    s = [x for x in s if x[0] == top]
    n2 = len(s)
    s.sort(reverse=True, key=lambda x: (x[1], x[2]))                          # Stage 3
    top = s[0][1]
    s = [x for x in s if x[1] == top]
    survivors = [x[4] for x in s]
    top = max(x[2] for x in s)                                               # Stage 4
    s = [x for x in s if x[2] == top]
    return float(np.mean([y[x[4]] for x in s])), survivors, n2, kept_correct


def one_draw(inst, arm, idx, K):
    gate = inst['ef'] if arm == 'official' else inst['filter']
    best, survivors, n2, kept = cascade(gate, inst['reg'], inst['rep'], inst['ef'], inst['y'], idx)
    if arm == 'official' and K > 3:
        toks = float(sum(inst['tok'][j] for j in idx))
    elif len(survivors) >= 2:
        toks = float(sum(inst['tok'][j] for j in survivors))
    else:
        toks = 0.0
    return best, toks, float(n2 >= 2), kept


def load(table):
    df = pd.read_parquet(table)
    need = ['instance_id', 'rollout_idx', 'resolved', 'regression_pass_count', 'reproduction_test_score',
            'ef_score', 'ef_tokens', 'filter_score']
    miss = [c for c in need if c not in df.columns]
    assert not miss, f'missing columns {miss}'
    assert not df[need].isna().any().any(), 'NaN in the cascade table (fill reproduction scores first)'
    insts = []
    for _, g in df.groupby('instance_id', sort=True):
        g = g.sort_values('rollout_idx')
        insts.append({'y': (g.resolved.to_numpy() >= .5).astype(float), 'ef': g.ef_score.to_numpy(float),
                      'reg': g.regression_pass_count.to_numpy(float), 'rep': g.reproduction_test_score.to_numpy(float),
                      'tok': g.ef_tokens.to_numpy(float), 'filter': g.filter_score.to_numpy(float)})
    assert insts, f'no candidates in {table}'
    return insts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--k_max', type=int, default=16)
    ap.add_argument('--trials', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--testgen_cost', type=float, default=TESTGEN_COST)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    insts = load(a.table)
    Ks = list(range(1, min(a.k_max, max(len(i['y']) for i in insts)) + 1))
    acc = {x: {K: [] for K in Ks} for x in ARMS}
    ret = {x: {K: [] for K in Ks} for x in ARMS + ('random',)}
    rand_sel = {K: [] for K in Ks}
    rand_gate = np.random.RandomState(RANDOM_GATE_SEED)
    t0 = time.time()

    def run(inst, K, draw):
        tot = {x: np.zeros(3) for x in ARMS}
        kept = {x: 0.0 for x in ARMS + ('random',)}
        n_solv, sel = 0, 0.0
        y = inst['y']
        for _ in range(a.trials):
            idx = draw(len(y), K)
            sel += float(np.mean(y[idx]))
            c = int(y[idx].sum())
            rnd = rand_gate.random_sample(len(y))
            for x in ARMS:                                  # every arm sees the same draw
                b, tok, tg, k = one_draw(inst, x, idx, K)
                tot[x] += (b, tok, tg)
                kept[x] += k if c else 0.0
            if c:
                n_solv += 1
                cut = sorted(idx, reverse=True, key=lambda i: (rnd[i], inst['reg'][i], inst['rep'][i]))
                kept['random'] += float(any(y[i] for i in cut[:max(3, int(K * 0.5))]))
        for x in ARMS:
            acc[x][K].append(tot[x] / a.trials)
        rand_sel[K].append(sel / a.trials)
        if n_solv:
            for x in kept:
                ret[x][K].append(kept[x] / n_solv)

    np.random.seed(a.seed)                              # draws: task instances outer, K inner
    draw = lambda M, K: np.random.choice(M, size=K, replace=False).tolist()
    for n, inst in enumerate(insts, 1):
        for K in range(1, min(a.k_max, len(inst['y'])) + 1):
            run(inst, K, draw)
        if n % 100 == 0:
            print(f'  [{n}/{len(insts)}] ({time.time() - t0:.0f}s)', flush=True)

    oracle = {K: float(np.mean([1 - comb(len(i['y']) - int(i['y'].sum()), K) / comb(len(i['y']), K)
                                for i in insts if len(i['y']) >= K])) for K in Ks}
    res = {'K': Ks, 'trials': a.trials, 'seed': a.seed, 'testgen_cost': a.testgen_cost,
           'oracle_pass_at_k': [oracle[K] for K in Ks], 'random_selection': [float(np.mean(rand_sel[K])) for K in Ks],
           'oracle_retention_random_filter': [float(np.mean(ret['random'][K])) for K in Ks], 'arms': {}}
    for x in ARMS:
        m = np.array([np.mean(acc[x][K], axis=0) for K in Ks])
        res['arms'][x] = {'best_at_k': m[:, 0].tolist(), 'ef_tokens': m[:, 1].tolist(), 'need_testgen': m[:, 2].tolist(),
                          'total_tokens': (m[:, 1] + m[:, 2] * a.testgen_cost).tolist(),
                          'oracle_retention': [float(np.mean(ret[x][K])) for K in Ks]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    K = Ks[-1]
    for x in ARMS:
        r = res['arms'][x]
        print(f'  {x:16s} Best@{K} {100 * r["best_at_k"][-1]:.2f}%   EF {r["ef_tokens"][-1] / 1e3:.1f}K   '
              f'total {r["total_tokens"][-1] / 1e3:.1f}K tokens / task instance')
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
