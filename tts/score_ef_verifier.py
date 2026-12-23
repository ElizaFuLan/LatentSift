#!/usr/bin/env python
"""Execution-free (EF) verifier scores for the candidates. Each trajectory is rendered with R2E-Gym's verifier format;
the verifier, served with vLLM, reads the system and user messages (the user text middle-truncated to fit its context)
and P(YES) is read where it writes its <judgement>. ef_tokens counts the input and output tokens of the call."""
import argparse
import contextlib
import glob
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift.trajectory import instance_id_of, rollout_idx_of

os.environ.setdefault('OPENAI_API_KEY', 'dummy')
TRUNC_MARK = '\n\n... [trajectory truncated to fit context] ...\n\n'
NO_CONDENSING = 1 << 30
CHUNK = 200


def verifier_input_builder():
    """R2E-Gym's traj2verifier_data, with its tokenizer loaded once instead of on every call."""
    import logging
    import r2egym.agenthub.verifiers.prepare_ef_verifier_input as P
    from transformers import AutoTokenizer
    cache = {}

    class Cached:
        @staticmethod
        def from_pretrained(name, *args, **kwargs):
            if name not in cache:
                cache[name] = AutoTokenizer.from_pretrained(name, *args, **kwargs)
            return cache[name]

    P.AutoTokenizer = Cached
    logging.getLogger(P.__name__).setLevel(logging.ERROR)
    return P.traj2verifier_data


def render(r, traj2verifier_data):
    with contextlib.redirect_stderr(io.StringIO()):
        msgs, ok = traj2verifier_data(r, max_tokens=NO_CONDENSING)
    return msgs if ok else None


def truncate(tok, text, budget):
    ids = tok(text, add_special_tokens=False)['input_ids']
    if len(ids) <= budget:
        return text
    keep = budget - len(tok(TRUNC_MARK, add_special_tokens=False)['input_ids'])
    head = keep // 2
    return tok.decode(ids[:head]) + TRUNC_MARK + tok.decode(ids[-(keep - head):])


class Endpoint:
    """Counts the candidates in a row whose every call failed; past `limit` the verifier counts as down."""
    def __init__(self, limit):
        self.limit, self.n, self.lock, self.down = limit, 0, threading.Lock(), threading.Event()

    def answered(self):
        with self.lock:
            self.n = 0

    def failed(self):
        with self.lock:
            self.n += 1
            if self.n >= self.limit:
                self.down.set()


def yes_prob(messages, model, api_base, target_token, endpoint, retries=5):
    import litellm
    for attempt in range(retries):
        if endpoint.down.is_set():
            break
        try:
            r = litellm.completion(model=model, messages=messages, n=1, timeout=300, max_retries=0, temperature=0,
                                   api_key=os.environ['OPENAI_API_KEY'], api_base=api_base, logprobs=True, top_logprobs=20)
            content = r.choices[0].logprobs.content
            pos = target_token
            if not (pos < len(content) and content[pos].token.strip() in ('YES', 'NO')):
                pos = next((i for i, c in enumerate(content) if c.token.strip() in ('YES', 'NO')), None)
                if pos is None:
                    endpoint.answered()
                    return None, None
            lg = {lp.token: lp.logprob for lp in content[pos].top_logprobs}
            p_y, p_n = lg.get('YES', -10000), lg.get('NO', -10000)
            endpoint.answered()
            return (float(np.exp(p_y) / (np.exp(p_y) + np.exp(p_n))),
                    int(r.usage.prompt_tokens) + int(r.usage.completion_tokens))
        except Exception as e:
            rejected = isinstance(e, litellm.BadRequestError)      # the verifier answered and refused this request
            if rejected or attempt == retries - 1:
                print(f'    failed: {type(e).__name__}: {str(e)[:160]}', flush=True)
                if rejected:
                    endpoint.answered()
                else:
                    endpoint.failed()
                break
            time.sleep(2 ** attempt)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', required=True, help='trajectory JSONL files (R2E-Gym format)')
    ap.add_argument('--model', required=True, help="litellm model name of the served verifier, e.g. 'openai/verifier'")
    ap.add_argument('--tokenizer', required=True, help="the verifier's tokenizer (local path or hub name)")
    ap.add_argument('--api_base', default='http://localhost:8000/v1')
    ap.add_argument('--max_model_len', type=int, default=81920, help='the context the verifier is served with')
    ap.add_argument('--reserve', type=int, default=2048, help='tokens kept free for the chat template and the judgement')
    ap.add_argument('--target_token', type=int, default=4, help='position of YES / NO in <judgement>YES</judgement>')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True, help='output parquet')
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    prev = pd.read_parquet(out) if os.path.exists(out) else None
    results = prev[prev.ef_score.notna()].to_dict('records') if prev is not None else []
    done = {(r['instance_id'], int(r['rollout_idx'])) for r in results}
    todo, seen = [], set(done)
    for path in sorted(glob.glob(a.glob)):
        ridx = rollout_idx_of(path)
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:                              # a torn last line of an interrupted run
                continue
            k = ((r.get('ds') or {}).get('instance_id') or instance_id_of(r.get('docker_image', '')), ridx)
            if k in seen:
                continue
            seen.add(k)
            todo.append((k, r))
    print(f'{len(todo)} candidates to score ({len(done)} already scored)', flush=True)
    build = verifier_input_builder()
    endpoint = Endpoint(a.workers)

    def one(item):
        (iid, ridx), msgs = item
        p = n = None
        if msgs is not None:
            payload = [{'role': 'system', 'content': msgs[0]['content']},
                       {'role': 'user', 'content': truncate(tok, msgs[1]['content'], a.max_model_len - a.reserve)}]
            p, n = yes_prob(payload, a.model, a.api_base, a.target_token, endpoint)
        return {'instance_id': iid, 'rollout_idx': ridx, 'ef_score': p, 'ef_tokens': n}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for start in range(0, len(todo), CHUNK):              # render a chunk, then score it in parallel
            chunk = [(k, render(r, build)) for k, r in todo[start:start + CHUNK]]
            for f in as_completed([ex.submit(one, item) for item in chunk]):
                results.append(f.result())
            pd.DataFrame(results).to_parquet(out + '.tmp', index=False)
            os.replace(out + '.tmp', out)
            print(f'  [{min(start + CHUNK, len(todo))}/{len(todo)}]', flush=True)
            if endpoint.down.is_set():
                sys.exit(f'stopped: the EF verifier at {a.api_base} is not answering (scores so far -> {out}; '
                         f'a rerun scores the rest)')
    df = pd.DataFrame(results, columns=['instance_id', 'rollout_idx', 'ef_score', 'ef_tokens'])
    df.to_parquet(out, index=False)
    print(f'{int(df.ef_score.notna().sum())}/{len(df)} candidates scored -> {out}', flush=True)


if __name__ == '__main__':
    main()
