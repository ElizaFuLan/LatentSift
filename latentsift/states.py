import torch

from .channels import action_spans, token_channels
from .trajectory import repeat_flags


def load_policy(model_path, max_len, devices=None):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    devices = list(devices) if devices is not None else ([0] if torch.cuda.is_available() else [])
    if devices:
        # Some GPU/cuDNN combinations have no SDPA plan at 64K+ sequence length; fall back to flash/mem-efficient.
        torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(model_path)
    cfg = AutoConfig.from_pretrained(model_path)
    cfg.max_position_embeddings = max(max_len, getattr(cfg, 'max_position_embeddings', max_len))
    if len(devices) > 1:
        device_map = 'auto'
        max_memory = {d: torch.cuda.get_device_properties(d).total_memory for d in devices}
    else:
        device_map, max_memory = ({'': devices[0]} if devices else None), None
    model = AutoModelForCausalLM.from_pretrained(model_path, config=cfg, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                 device_map=device_map, max_memory=max_memory).eval()
    return tok, model


def parse_layers(spec, n_layers):
    if spec in (None, '', 'all'):
        return list(range(1, n_layers + 1))
    if spec == 'last':
        return [n_layers]
    out = set()
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b, *rest = part.split('-')
            out.update(range(int(a), int(b) + 1, int(rest[0]) if rest else 1))
        elif part:
            out.add(int(part))
    bad = sorted(l for l in out if not 1 <= l <= n_layers)
    if bad:
        raise ValueError(f'layers {bad} outside 1..{n_layers}')
    return sorted(out)


def token_char_spans(tok, ids, skip_special_tokens=True):
    spans, prev = [], 0
    for k in range(len(ids)):
        cur = len(tok.decode(ids[:k + 1], skip_special_tokens=skip_special_tokens))
        spans.append((min(prev, cur), cur))
        prev = cur
    return spans


class IncrementalSpans:
    def __init__(self, tok, skip_special_tokens=True):
        self.tok, self.skip = tok, skip_special_tokens
        self.ids, self.prefix, self.read, self.length, self.spans, self.pending = [], 0, 0, 0, [], []

    def add(self, token_id):
        self.ids.append(token_id)
        prev = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=self.skip)
        full = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=self.skip)
        if self.tok.decode([token_id], skip_special_tokens=self.skip):     # skipped special tokens add no text
            self.pending.append(len(self.spans))
        self.spans.append((self.length, self.length))
        if len(full) > len(prev) and not full.endswith('\ufffd'):
            new = full[len(prev):]
            for k in self.pending:
                self.spans[k] = (self.length, self.length + len(new))
            self.pending, self.length = [], self.length + len(new)
            self.prefix, self.read = self.read, len(self.ids)
            return new
        return ''


class TurnRecorder:
    def __init__(self, layers, obs_layers, obs_positions):
        self.layers, self.obs_layers = list(layers), list(obs_layers)
        self.obs_pos = sorted(obs_positions)
        self.obs_sum, self.n_obs = None, 0
        # per piece (tokens of one line between '<'/'>' boundaries, so of one channel): [first, end, state sum, closed]
        self.pieces, self.n_gen = [], 0

    @torch.no_grad()
    def on_prefill(self, hidden_states, start):
        n = hidden_states[0].shape[1]
        rel = [p - start for p in self.obs_pos if start <= p < start + n]
        if not rel:
            return
        part = torch.stack([hidden_states[l][0, rel].float().sum(0).cpu() for l in self.obs_layers])
        self.obs_sum = part if self.obs_sum is None else self.obs_sum + part
        self.n_obs += len(rel)

    @torch.no_grad()
    def on_decode(self, hidden_states, token_text, row=0):
        dev = hidden_states[self.layers[0]].device
        self.add_generated(torch.stack([hidden_states[l][row, -1].to(dev) for l in self.layers]).cpu(), token_text)

    def add_generated(self, state, token_text):
        boundary = not token_text.strip() or any(c in token_text for c in '\n<>')
        k, self.n_gen = self.n_gen, self.n_gen + 1
        if boundary or not self.pieces or self.pieces[-1][3]:
            self.pieces.append([k, k + 1, state.float(), boundary])
        else:
            piece = self.pieces[-1]
            piece[1] = k + 1
            piece[2] += state.float()

    def fragment(self, key, turn, text, token_spans, arrived):
        chan = token_channels(token_spans[:self.n_gen], action_spans(text))
        sums, counts = {}, {}
        for a, b, total, _ in self.pieces:
            c = max(set(chan[a:b]), key=chan[a:b].count)
            if c is not None:
                sums[c] = total if c not in sums else sums[c] + total
                counts[c] = counts.get(c, 0) + (b - a)
        pooled = {ch: ((sums[ch] / counts[ch]).half() if ch in sums else None) for ch in ('cot', 'fn')}
        obs = (self.obs_sum / self.n_obs).half() if self.n_obs else None
        return {'key': key, 'turn': int(turn), 'time': arrived, 'action': text,
                'layers': self.layers, 'obs_layers': self.obs_layers, 'obs': obs, **pooled}


def select_fragments(frags):
    # 'time' is when the request for the turn reached the server: a rollout that was run again starts over at
    # turn 0, and a turn that was requested again replaces the earlier request
    t0 = max((f['time'] for f in frags if f['turn'] == 0), default=float('-inf'))
    by_turn = {}
    for f in sorted(frags, key=lambda f: f['time']):
        if f['time'] >= t0:
            by_turn[f['turn']] = f
    return [by_turn[t] for t in sorted(by_turn)]


def assemble(frags, reward):
    frags = select_fragments(frags)
    turns = {f['turn']: f for f in frags}
    n_steps = max(turns) + 1
    kept = [t for t in range(n_steps) if t in turns and t + 1 in turns
            and turns[t]['cot'] is not None and turns[t + 1]['obs'] is not None]
    if not kept:
        return None
    f0 = turns[kept[0]]
    zero = torch.zeros_like(f0['cot'])
    return {'cot': torch.stack([turns[t]['cot'] for t in kept], 1),
            'fn': torch.stack([turns[t]['fn'] if turns[t]['fn'] is not None else zero for t in kept], 1),
            'obs': torch.stack([turns[t + 1]['obs'] for t in kept], 1),
            'layers': torch.tensor(f0['layers'], dtype=torch.int16),
            'obs_layers': torch.tensor(f0['obs_layers'], dtype=torch.int16),
            'step_idx': torch.tensor(kept, dtype=torch.int16),
            'has_fn': torch.tensor([turns[t]['fn'] is not None for t in kept], dtype=torch.uint8),
            'repeat': repeat_flags([turns[t]['action'] if t in turns else '' for t in range(n_steps)]),
            'n_steps': n_steps, 'reward': float(reward)}
