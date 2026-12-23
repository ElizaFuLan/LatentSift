import glob
import json
import os

import torch


class ShardWriter:
    def __init__(self, out_dir, shard_size=20):
        os.makedirs(out_dir, exist_ok=True)
        self.dir, self.size = out_dir, shard_size
        self.idx_path = os.path.join(out_dir, 'index.json')
        self.index = json.load(open(self.idx_path)) if os.path.exists(self.idx_path) else {}
        self.shard = {}
        self.shard_id = len({v['shard'] for v in self.index.values() if v.get('shard', -1) >= 0})

    def __contains__(self, key):
        return key in self.index

    def add(self, key, record):
        self.shard[key] = record
        self.index[key] = {'shard': self.shard_id, 'T': int(record['cot'].shape[1])}
        if len(self.shard) >= self.size:
            self.flush()

    def skip(self, key, reason, reward=None):
        self.index[key] = {'shard': -1, 'error': reason, 'reward': reward}

    def flush(self):
        if self.shard:
            torch.save(self.shard, os.path.join(self.dir, f'shard_{self.shard_id:04d}.pt'))
            self.shard, self.shard_id = {}, self.shard_id + 1
        tmp = self.idx_path + '.tmp'
        json.dump(self.index, open(tmp, 'w'))
        os.replace(tmp, self.idx_path)


def keys(pattern):
    out = []
    for d in sorted(glob.glob(pattern)):
        p = os.path.join(d, 'index.json')
        if os.path.exists(p):
            out += [k for k, v in json.load(open(p)).items() if v.get('shard', -1) >= 0]
    return out


def unrecorded(pattern):
    out = {}
    for d in sorted(glob.glob(pattern)):
        p = os.path.join(d, 'index.json')
        if os.path.exists(p):
            out.update({k: v['reward'] for k, v in json.load(open(p)).items()
                        if v.get('shard', -1) < 0 and v.get('reward') is not None})
    return out


def iter_records(pattern, layers=None, channels=('obs', 'cot', 'fn')):
    for d in sorted(glob.glob(pattern)):
        p = os.path.join(d, 'index.json')
        if not os.path.exists(p):
            continue
        index = json.load(open(p))
        for sid in sorted({v['shard'] for v in index.values() if v.get('shard', -1) >= 0}):
            f = os.path.join(d, f'shard_{sid:04d}.pt')
            if not os.path.exists(f):
                continue
            raw = torch.load(f, map_location='cpu', weights_only=False)
            for k, v in raw.items():
                rec = {'reward': v['reward'], 'repeat': v.get('repeat'), 'n_steps': v.get('n_steps')}
                stored = [int(x) for x in v['layers'].tolist()]
                obs_stored = [int(x) for x in v['obs_layers'].tolist()] if v.get('obs_layers') is not None else stored
                want = stored if layers is None else layers
                for ch in channels:
                    pos = obs_stored if ch == 'obs' else stored
                    rec[ch] = {l: (v[ch][pos.index(l)].clone() if l in pos else None) for l in want}
                yield k, rec
            del raw
