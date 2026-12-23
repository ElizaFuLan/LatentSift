import re

from .trajectory import CALL_SPAN_RE

MIN_SEG_CHARS = 25      # a shorter reasoning line is merged into the previous one
DEGEN_WINDOW = 8        # consecutive lines examined by the repetition check
DEGEN_SEEN = 6          # this many already-seen (normalised) lines in a row = degenerate decoding
_NORM_RE = re.compile(r'[^a-z]')
CHANNELS = ('obs', 'cot', 'fn')


def reasoning_spans(text, offset=0):
    segs, pos = [], 0
    for ln in text.split('\n'):
        start, pos = pos, pos + len(ln) + 1
        st = ln.strip()
        if not st:
            continue
        a = offset + start + len(ln) - len(ln.lstrip())
        if segs and len(segs[-1][0]) < MIN_SEG_CHARS:
            segs[-1][0] += ' ' + st
            segs[-1][1].append((a, a + len(st)))
        else:
            segs.append([st, [(a, a + len(st))]])
    keys = [_NORM_RE.sub('', s.lower())[:60] for s, _ in segs]
    seen, run, cut, degen = set(), 0, len(segs), False
    for i, k in enumerate(keys):
        if k and k in seen:
            run += 1
            if run >= DEGEN_SEEN:
                cut, degen = max(i - DEGEN_WINDOW + 1, 1), True
                break
        else:
            run = 0
            seen.add(k)
    return [sp for _, spans in segs[:cut] for sp in spans], degen


def action_spans(text):
    out, pos = {'cot': [], 'fn': []}, 0
    for m in CALL_SPAN_RE.finditer(text):
        out['cot'] += reasoning_spans(text[pos:m.start()], pos)[0]
        out['fn'].append((m.start(), m.end()))
        pos = m.end()
    out['cot'] += reasoning_spans(text[pos:], pos)[0]
    return out


def token_channels(token_spans, spans):
    out = []
    for a, b in token_spans:
        best, best_n = None, 0
        for ch, ss in spans.items():
            n = sum(max(0, min(b, e) - max(a, s)) for s, e in ss)
            if n > best_n:
                best, best_n = ch, n
        out.append(best)
    return out


def positions_in(token_spans, char_spans):
    return [i for i, (a, b) in enumerate(token_spans) if any(a < e and b > s for s, e in char_spans)]
