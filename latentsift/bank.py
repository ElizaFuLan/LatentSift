import torch

from .channels import CHANNELS

KNN_CHUNK = 2048


def standardize(z):
    z = z.float()
    return (z - z.mean(dim=-1, keepdim=True)) / (z.std(dim=-1, keepdim=True) + 1e-6)


def tail_trim(n_steps, repeat):
    """Leading steps to keep: through the last step that does not repeat a recent action."""
    last = -1
    for t in range(n_steps):
        if not repeat[t]:
            last = t
    return last + 1


class ExperienceBank:
    def __init__(self, vectors, meta):
        """vectors: {channel: (N_c, D) standardised}; meta: {channel: [(trajectory_key, step), ...]}."""
        self.vectors, self.meta = vectors, meta

    @classmethod
    def from_records(cls, records, layer, positive, channels=CHANNELS, device='cpu'):
        """records: (key, record) pairs from store.iter_records; keeps the trajectories of one outcome."""
        vecs = {c: [] for c in channels}
        meta = {c: [] for c in channels}
        for key, rec in records:
            if (float(rec['reward']) >= .5) != positive:
                continue
            for c in channels:
                x = rec[c].get(layer)
                if x is None or x.shape[0] == 0:
                    continue
                n = tail_trim(x.shape[0], rec['repeat']) if rec.get('repeat') is not None else x.shape[0]
                n = max(1, min(n, x.shape[0]))
                vecs[c].append(x[:n].float())
                meta[c] += [(key, t) for t in range(n)]
        return cls({c: standardize(torch.cat(v, 0)).to(device) for c, v in vecs.items() if v},
                   {c: m for c, m in meta.items() if m})

    @torch.no_grad()
    def nearest_distance(self, channel, z):
        """z: (B, D) raw states of one channel -> (B,) distance to the nearest bank state of that channel."""
        bank = self.vectors[channel]
        q = standardize(z.to(bank.device))
        best = None
        for s in range(0, bank.shape[0], KNN_CHUNK):
            d = torch.cdist(q, bank[s:s + KNN_CHUNK], p=2).min(dim=-1).values
            best = d if best is None else torch.minimum(best, d)
        return best

    def save(self, path):
        torch.save({'vectors': {c: v.cpu() for c, v in self.vectors.items()}, 'meta': self.meta}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        d = torch.load(path, map_location='cpu', weights_only=False)
        return cls({c: v.to(device) for c, v in d['vectors'].items()}, d['meta'])
