import glob
import json
import os
import re

CALL_SPAN_RE = re.compile(r'<function=.*?</function>', re.S)      # a function call of the R2E-Gym scaffold
IID_RE = re.compile(r'sweb\.eval\.x86_64\.(.+)$')
RUN_RE = re.compile(r'_run(\d+)_')
TAIL_REPEAT_WINDOW = 5


def instance_id_of(docker_image):
    m = IID_RE.search(docker_image or '')
    return m.group(1) if m else (docker_image or '')


def rollout_idx_of(name):
    m = RUN_RE.search(os.path.basename(name))
    return int(m.group(1)) - 1 if m else 0


def read_labels(pattern):
    out = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:                              # a torn last line of an interrupted run
                continue
            iid = (r.get('ds') or {}).get('instance_id') or instance_id_of(r.get('docker_image', ''))
            out.setdefault(f'{iid}#{rollout_idx_of(path)}', float(r.get('reward') or 0.0))   # a resumed run appends; keep the first record
    return out


def repeat_flags(actions, window=TAIL_REPEAT_WINDOW):
    norm = [' '.join((CALL_SPAN_RE.search(a).group(0) if CALL_SPAN_RE.search(a) else a).split())[:2000] for a in actions]
    return [t > 0 and norm[t] in norm[max(0, t - window):t] for t in range(len(norm))]
