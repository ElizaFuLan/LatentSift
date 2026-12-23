from .distance import within_instance_rank


def filter_scores(s_dist, s_lin, groups):
    out = {}
    for _, ks in groups.items():
        ks = [k for k in ks if k in s_dist and k in s_lin]
        if not ks:
            continue
        r = 0.5 * within_instance_rank([s_dist[k] for k in ks]) + 0.5 * within_instance_rank([s_lin[k] for k in ks])
        out.update(zip(ks, r.astype(float)))
    return out


def n_keep(k):
    return max(3, int(k * 0.5))


def stage1_keep(keys, scores, tiebreak=None):
    order = sorted(keys, reverse=True, key=lambda k: (scores[k],) + (tiebreak[k] if tiebreak else ()))
    return order[:n_keep(len(keys))]
