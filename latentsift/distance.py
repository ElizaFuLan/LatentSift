import numpy as np

from .channels import CHANNELS


def step_margins(bank_pos, bank_neg, channel, z):
    v = bank_neg.nearest_distance(channel, z) - bank_pos.nearest_distance(channel, z)
    return v.cpu().numpy().astype('float32')


def step_weighted(v):
    v = np.asarray(v, dtype='float64')
    t = np.arange(len(v))
    return float((v * t).sum() / max(t.sum(), 1))


def within_instance_rank(vals):
    v = np.asarray(vals, dtype='float64')
    n = len(v)
    order = np.argsort(np.argsort(v, kind='stable'), kind='stable').astype('float64')
    for u in np.unique(v):
        m = v == u
        if m.sum() > 1:
            order[m] = order[m].mean()
    return order / max(n - 1, 1)


def min_rank_fusion(per_channel, groups):
    out = {}
    for _, ks in groups.items():
        r = np.vstack([within_instance_rank([per_channel[c].get(k, -np.inf) for k in ks]) for c in CHANNELS])
        out.update(zip(ks, r.min(0).astype(float)))
    return out


def group_by_instance(keys):
    g = {}
    for k in sorted(keys, key=lambda s: (s.rpartition('#')[0], int(s.rpartition('#')[2]))):
        g.setdefault(k.rpartition('#')[0], []).append(k)
    return g
