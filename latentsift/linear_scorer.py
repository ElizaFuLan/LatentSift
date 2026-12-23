import time

import numpy as np
import torch

from . import store

ASSISTANT = ('cot', 'fn')


class LinearScorer(torch.nn.Module):
    def __init__(self, n_layers, d):
        super().__init__()
        self.per_layer = torch.nn.ModuleList([torch.nn.Linear(d, 2, bias=False) for _ in range(n_layers)])
        self.bias = torch.nn.Parameter(torch.zeros(2))
        for m in self.per_layer:
            torch.nn.init.normal_(m.weight, std=1.0 / (n_layers * d) ** .5)

    def forward(self, x):
        out = self.bias.unsqueeze(0)
        for i, m in enumerate(self.per_layer):
            out = out + m(x[i])
        gate = torch.sigmoid(out[:, 0])
        return (gate * out[:, 1]).sum() / gate.sum().clamp_min(1e-8)


def sequences(pattern):
    for key, rec in store.iter_records(pattern, channels=ASSISTANT):
        layers = sorted(rec['cot'])
        parts = [torch.stack([rec[c][l] for l in layers]) for c in ASSISTANT
                 if all(rec[c][l] is not None for l in layers) and rec[c][layers[0]].shape[0] > 0]
        if not parts:
            continue
        x = torch.stack(parts, dim=2)
        yield key, x.reshape(x.shape[0], -1, x.shape[-1]), float(rec['reward'])


def train(bank_pattern, out_path, lr=3e-6, weight_decay=1e-5, accum=16, epochs=40, val_frac=0.2,
          seed=None, device=None, log=print):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    keys = store.keys(bank_pattern)
    if not keys:
        raise SystemExit(f'no trajectories in {bank_pattern}')
    perm = np.random.RandomState(0).permutation(len(keys))
    n_va = int(len(keys) * val_frac)
    va, tr = {keys[i] for i in perm[:n_va]}, {keys[i] for i in perm[n_va:]}
    log(f'bank {len(keys)} trajectories -> train {len(tr)} / val {len(va)}')
    head = opt = None
    bce = torch.nn.BCEWithLogitsLoss()
    best = (float('inf'), None, -1)
    for ep in range(epochs):
        t0, tl, n, vs, vy = time.time(), 0.0, 0, [], []
        for key, x, rw in sequences(bank_pattern):
            z = x.to(device, torch.float32)
            if head is None:
                if seed is not None:
                    torch.manual_seed(seed)
                head = LinearScorer(z.shape[0], z.shape[2]).to(device)
                opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
                log(f'  L={z.shape[0]} d={z.shape[2]} params={sum(p.numel() for p in head.parameters()):,}')
            y = torch.tensor([1.0 if rw >= .5 else 0.0], device=device)
            if key in va:
                with torch.no_grad():
                    vs.append(float(head(z)))
                vy.append(float(y))
                continue
            if key not in tr:
                continue
            loss = bce(head(z).reshape(1), y)
            loss.backward()
            tl += float(loss.detach())
            n += 1
            if n % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        s_, y_ = np.array(vs), np.array(vy)
        vl = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(s_), torch.tensor(y_)))
        pos, neg = s_[y_ > 0], s_[y_ <= 0]
        auc = float((pos[:, None] > neg[None, :]).mean()) if len(pos) and len(neg) else .5
        log(f'  epoch {ep}: train {tl / max(n, 1):.4f}  val {vl:.4f}  val AUC {auc:.4f}  ({time.time() - t0:.0f}s)')
        if vl < best[0] or not va:          # without validation trajectories, the last epoch is kept
            best = (vl, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep)
            torch.save({'state': best[1], 'epoch': ep, 'val_loss': vl, 'lr': lr,
                        'n_layers': len(head.per_layer), 'd': head.per_layer[0].in_features}, out_path)
    log(f'best epoch {best[2]}, val loss {best[0]:.4f} -> {out_path}')
    return out_path


def load(path, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    head = LinearScorer(ck['n_layers'], ck['d'])
    head.load_state_dict(ck['state'])
    return head.to(device).eval()


@torch.no_grad()
def score(head, pattern, device=None):
    device = device or next(head.parameters()).device
    return {key: float(head(x.to(device, torch.float32))) for key, x, _ in sequences(pattern)}
