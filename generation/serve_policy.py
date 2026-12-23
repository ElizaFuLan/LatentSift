import argparse
import collections
import json
import os
import select
import signal
import socket
import sys
import threading
import time
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from latentsift.channels import positions_in
from latentsift.states import IncrementalSpans, TurnRecorder, load_policy, parse_layers, token_char_spans

PREFILL_CHUNK = 2048


class FragmentWriter:
    def __init__(self, out_dir, flush_every):
        os.makedirs(out_dir, exist_ok=True)
        self.dir, self.every, self.buf, self.n = out_dir, flush_every, [], 0
        self.tag = f'{socket.gethostname()}_{os.getpid()}'
        self.lock = threading.Lock()
        self.exit_status = 0                          # what the server exits with when it stops

    def add(self, frag):
        with self.lock:
            self.buf.append(frag)
            if len(self.buf) >= self.every:
                self._flush()

    def flush(self):
        with self.lock:
            self._flush()

    def _flush(self):
        if self.buf:
            path = os.path.join(self.dir, f'frag_{self.tag}_{self.n:05d}.pt')
            torch.save(self.buf, path + '.tmp')
            os.replace(path + '.tmp', path)
            self.buf, self.n = [], self.n + 1


def sample(logits, p, gen):
    if p['temperature'] <= 0:
        return int(logits.argmax())
    logits = logits.float() / p['temperature']
    if p['top_k'] and p['top_k'] > 0:
        kth = torch.topk(logits, min(int(p['top_k']), logits.shape[-1])).values[-1]
        logits = logits.masked_fill(logits < kth, float('-inf'))
    if p['top_p'] < 1.0:
        srt, idx = torch.sort(logits, descending=True)
        probs = srt.softmax(-1)
        srt = srt.masked_fill(probs.cumsum(-1) - probs > p['top_p'], float('-inf'))
        logits = torch.full_like(logits, float('-inf')).scatter(0, idx, srt)
    return int(torch.multinomial(logits.softmax(-1), 1, generator=gen))


def common_prefix(a, b):
    n = min(len(a), len(b))
    diff = np.nonzero(np.asarray(a[:n]) != np.asarray(b[:n]))[0]
    return int(diff[0]) if len(diff) else n


def left_pad(x, m):
    return x if m == 0 else torch.cat([x.new_zeros(x.shape[0], x.shape[1], m, x.shape[3]), x], 2)


def client_gone(conn):
    try:
        return bool(select.select([conn], [], [], 0)[0]) and not conn.recv(1, socket.MSG_PEEK)
    except OSError:
        return True


class Seq:
    def __init__(self, ids, obs_positions, params, key, turn):
        self.ids, self.obs, self.params, self.key, self.turn = ids, sorted(obs_positions), params, key, turn
        self.gen, self.n_fed, self.pos, self.pad, self.n_done = [], 0, 0, 0, 0
        self.cache = self.rec = self.spans = self.rng = self.finish = self.text = self.error = None
        self.last_text = ''
        self.arrived, self.abandoned = time.time(), False
        self.event = threading.Event()


class Replica:
    def __init__(self, a, devices, writer):
        self.tok, self.model = load_policy(a.model, a.max_model_len, devices)
        self.dev = self.model.get_input_embeddings().weight.device
        cfg = self.model.config
        n_layers = cfg.num_hidden_layers
        self.layers = parse_layers(a.layers, n_layers)
        self.obs_layers = parse_layers(a.obs_layers, n_layers)
        gc = self.model.generation_config
        eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
        self.eos = {i for i in eos + [self.tok.eos_token_id] if i is not None}
        self.defaults = {'temperature': gc.temperature if gc.temperature is not None else 1.0,
                         'top_p': gc.top_p if gc.top_p is not None else 1.0,
                         'top_k': gc.top_k if gc.top_k is not None else 0}
        self.max_len, self.max_batch, self.writer = a.max_model_len, a.max_batch, writer
        head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        kv_bytes = 2 * n_layers * cfg.num_key_value_heads * head_dim * 2
        free = sum(torch.cuda.mem_get_info(d)[0] for d in devices) if devices else 0
        self.budget = int(a.kv_cache_fraction * free / kv_bytes) if devices else 1 << 40
        self.use_prefix = not a.no_prefix_cache
        self.tok_lock = threading.Lock()
        self.queue, self.cv = collections.deque(), threading.Condition()
        self.batch, self.bcache, self.prefilling = [], None, None
        self.prefix = collections.OrderedDict()       # key -> (token ids, [(k, v) per layer]), least recently used first
        self.n_generated = 0
        threading.Thread(target=self.loop, daemon=True).start()

    def chat_prompt(self, messages):
        text_of = lambda m: m['content'] if isinstance(m.get('content'), str) else \
            ''.join(p.get('text', '') for p in (m.get('content') or []))
        msgs = [{'role': m['role'], 'content': text_of(m)} for m in messages]
        with self.tok_lock:
            rendered = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        last_asst = max((i for i, m in enumerate(msgs) if m['role'] == 'assistant'), default=None)
        obs_chars, end = [], len(rendered)
        if last_asst is not None:
            for m in reversed(msgs[last_asst + 1:]):                  # the reply: every message after the last call
                body = m['content'].strip()
                i = rendered.rfind(body, 0, end) if body else -1
                if i >= 0:
                    obs_chars.append((i, i + len(body)))
                    end = i
        return enc['input_ids'], positions_in(enc['offset_mapping'], obs_chars), \
            sum(m['role'] == 'assistant' for m in msgs)

    def encode(self, text):
        with self.tok_lock:
            return self.tok(text, add_special_tokens=False)['input_ids']

    def submit(self, seq):
        with self.cv:
            self.queue.append(seq)
            self.cv.notify()

    def load(self):
        return len(self.queue) + len(self.batch) + (self.prefilling is not None)

    def batch_len(self):
        return self.bcache.get_seq_length() if self.bcache is not None else 0

    def prefix_tokens(self):
        return sum(len(ids) for ids, _ in self.prefix.values())

    def used(self):
        return len(self.batch) * self.batch_len() + self.prefix_tokens()

    def make_room(self, n, keep=None):
        fits = lambda: (len(self.batch) + 1) * max(self.batch_len(), n) + n + self.prefix_tokens() <= self.budget
        for k in list(self.prefix):
            if fits():
                break
            if k != keep:
                del self.prefix[k]
        return fits()

    def loop(self):
        while True:
            with self.cv:
                while self.queue and self.queue[0].abandoned:
                    self.queue.popleft()
                while not (self.queue or self.batch or self.prefilling is not None):
                    self.cv.wait()
                head = self.queue[0] if self.queue and self.prefilling is None else None
            try:
                with torch.no_grad():
                    if head is not None and len(self.batch) < self.max_batch and \
                            (self.make_room(len(head.ids), head.key) or not self.batch):
                        with self.cv:
                            self.queue.popleft()
                        self.prefilling = head
                        self.start_prefill(head)
                    if self.prefilling is not None:
                        self.prefill_chunk(self.prefilling)
                    if self.batch:
                        self.decode_step()
            except Exception as e:
                self.fail_all(e)

    def start_prefill(self, s):
        p = s.params
        s.skip = p.get('skip_special_tokens', True)
        s.max_new = min(int(p.get('max_tokens') or self.max_len), self.max_len - len(s.ids))
        s.stop_ids = self.eos | set(p.get('stop_token_ids') or [])
        s.stops = [x for x in ([p['stop']] if isinstance(p.get('stop'), str) else (p.get('stop') or [])) if x]
        if s.key:
            s.rec = TurnRecorder(self.layers, self.obs_layers, s.obs)
            s.spans = IncrementalSpans(self.tok, s.skip)
        entry = self.prefix.pop(s.key, None) if s.key else None
        reuse = 0
        if entry is not None:                          # the new turn extends the cached one; its reply must be recomputed
            reuse = min([common_prefix(entry[0], s.ids), len(s.ids) - 1] + s.obs[:1])
        s.cache = DynamicCache(ddp_cache_data=[(k[..., :reuse, :], v[..., :reuse, :]) for k, v in entry[1]]) \
            if reuse > 0 else DynamicCache()           # full-length layers for every model, so caches can be batched
        s.n_done = reuse

    def prefill_chunk(self, s):
        if s.abandoned:
            s.cache, self.prefilling = None, None
            return
        e = min(s.n_done + PREFILL_CHUNK, len(s.ids))
        out = self.model(input_ids=torch.tensor([s.ids[s.n_done:e]], device=self.dev), past_key_values=s.cache,
                         use_cache=True, output_hidden_states=s.rec is not None, logits_to_keep=1)
        if s.rec is not None:
            s.rec.on_prefill(out.hidden_states, s.n_done)
        s.n_done = e
        if e < len(s.ids):
            return
        s.pos = len(s.ids)
        if s.params.get('seed') is not None:
            s.rng = torch.Generator(device=out.logits.device).manual_seed(int(s.params['seed']))
        if s.max_new <= 0:
            s.finish = 'length'
        else:
            self.sample_next(s, out.logits[0, -1])
        if s.finish:
            self.finish(s, [(l.keys, l.values) for l in s.cache.layers])
        else:
            self.join(s)
        self.prefilling = None

    def sample_next(self, s, logits):
        t = sample(logits, s.params, s.rng)
        s.gen.append(t)
        self.n_generated += 1
        if s.spans is not None:
            s.last_text = s.spans.add(t)
        if t in s.stop_ids:
            s.finish = 'stop'
        elif s.stops and any(x in self.tok.decode(s.gen[-64:], skip_special_tokens=True) for x in s.stops):
            s.finish = 'stop'
        elif len(s.gen) >= s.max_new:
            s.finish = 'length'

    def join(self, s):
        new = [(l.keys, l.values) for l in s.cache.layers]
        n = new[0][0].shape[-2]
        if self.bcache is None:
            self.bcache, s.pad = s.cache, 0
        else:
            L = self.batch_len()
            if n > L:
                for l in self.bcache.layers:
                    l.keys, l.values = left_pad(l.keys, n - L), left_pad(l.values, n - L)
                for t in self.batch:
                    t.pad += n - L
                L = n
            for l, (k, v) in zip(self.bcache.layers, new):
                l.keys = torch.cat([l.keys, left_pad(k, L - n)], 0)
                l.values = torch.cat([l.values, left_pad(v, L - n)], 0)
            s.pad = L - n
        s.cache = None
        self.batch.append(s)

    def decode_step(self):
        B, L = len(self.batch), self.batch_len()
        mask = torch.ones(B, L + 1, dtype=torch.long, device=self.dev)
        for i, s in enumerate(self.batch):
            if s.pad:
                mask[i, :s.pad] = 0
        record = any(s.rec is not None for s in self.batch)
        out = self.model(input_ids=torch.tensor([[s.gen[-1]] for s in self.batch], device=self.dev), attention_mask=mask,
                         position_ids=torch.tensor([[s.pos] for s in self.batch], device=self.dev),
                         past_key_values=self.bcache, use_cache=True, output_hidden_states=record, logits_to_keep=1)
        if record:
            hs = out.hidden_states
            dev = hs[self.layers[0]].device
            states = torch.stack([hs[l][:, -1].to(dev) for l in self.layers], 1).cpu()
        for i, s in enumerate(self.batch):
            s.pos, s.n_fed = s.pos + 1, s.n_fed + 1
            if s.rec is not None:
                s.rec.add_generated(states[i], s.last_text)
            self.sample_next(s, out.logits[i, -1])
        done = [i for i, s in enumerate(self.batch) if s.finish or s.abandoned]
        if done:
            self.retire(done)
        while self.prefix and self.used() > self.budget:
            self.prefix.popitem(last=False)

    def retire(self, done):
        for i in done:
            s = self.batch[i]
            self.finish(s, [(l.keys[i:i + 1, :, s.pad:, :], l.values[i:i + 1, :, s.pad:, :]) for l in self.bcache.layers])
        keep = [i for i in range(len(self.batch)) if i not in set(done)]
        self.batch = [self.batch[i] for i in keep]
        if not self.batch:
            self.bcache = None
            return
        m = min(s.pad for s in self.batch)
        for l in self.bcache.layers:
            l.keys, l.values = l.keys[keep, :, m:, :], l.values[keep, :, m:, :]
        for s in self.batch:
            s.pad -= m

    def finish(self, s, kv):
        if s.abandoned:                                # no one waits for the reply: it is neither recorded nor cached
            s.cache = None
            return
        full = self.tok.decode(s.gen, skip_special_tokens=s.skip)
        text = full
        for x in s.stops:
            if x in text:
                text = text[:text.index(x)]
        s.text = text
        if s.rec is not None:
            spans = s.spans.spans if s.spans.length == len(full) else token_char_spans(self.tok, s.gen, s.skip)
            spans = [(min(a, len(text)), min(b, len(text))) for a, b in spans]
            self.writer.add(s.rec.fragment(s.key, s.turn, text, spans, s.arrived))
        if self.use_prefix and s.key:
            n = len(s.ids) + s.n_fed
            self.prefix[s.key] = (s.ids + s.gen[:s.n_fed], [(k[..., :n, :].clone(), v[..., :n, :].clone()) for k, v in kv])
            while len(self.prefix) > 1 and self.used() > self.budget:
                self.prefix.popitem(last=False)
        s.cache = None
        s.event.set()

    def fail_all(self, e):
        victims = self.batch + ([self.prefilling] if self.prefilling is not None else [])
        self.batch, self.bcache, self.prefilling = [], None, None
        self.prefix.clear()
        for s in victims:
            s.error, s.cache = f'{type(e).__name__}: {e}', None
            s.event.set()
        try:
            torch.cuda.empty_cache()
        except Exception as fatal:                      # the device cannot be used any more
            print(f'stopping the server: {type(fatal).__name__}: {fatal}', flush=True)
            self.writer.exit_status = 1
            os.kill(os.getpid(), signal.SIGTERM)


def make_handler(replicas, served_name, token):
    unkeyed = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip('/') == '/health':
                return self._send(200, {'status': 'ok', 'token': token})
            if self.path.rstrip('/') == '/v1/models':
                return self._send(200, {'object': 'list', 'data': [{'id': served_name, 'object': 'model'}]})
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            path = self.path.rstrip('/')
            if path != '/v1/chat/completions':
                return self._send(404, {'error': 'not found'})
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            key = req.get('user') or None
            if key is None and not unkeyed.is_set():
                unkeyed.set()
                print('a request without a trajectory key ("user" field): its states are not recorded', flush=True)
            # one trajectory stays on one replica, so its KV can be reused across turns
            rep = replicas[zlib.crc32(key.encode()) % len(replicas)] if key else min(replicas, key=lambda r: r.load())
            try:
                ids, obs_pos, turn = rep.chat_prompt(req['messages'])
            except Exception as e:
                return self._send(400, {'error': {'message': f'{type(e).__name__}: {e}', 'type': 'BadRequestError'}})
            if not ids or len(ids) >= rep.max_len:
                return self._send(400, {'error': {'message': f'prompt of {len(ids)} tokens does not fit the context',
                                                  'type': 'BadRequestError'}})
            params = {**rep.defaults, **{k: v for k, v in req.items() if v is not None}}
            s = Seq(ids, obs_pos, params, key, turn)
            rep.submit(s)
            while not s.event.wait(5):
                if client_gone(self.connection):        # the client stopped waiting (e.g. its timeout): stop generating
                    s.abandoned, self.close_connection = True, True
                    return
            if s.error:
                return self._send(500, {'error': {'message': s.error, 'type': 'InternalServerError'}})
            usage = {'prompt_tokens': len(ids), 'completion_tokens': len(s.gen), 'total_tokens': len(ids) + len(s.gen)}
            base = {'id': f'cmpl-{uuid.uuid4().hex}', 'created': int(time.time()), 'model': req.get('model', served_name),
                    'usage': usage}
            self._send(200, {**base, 'object': 'chat.completion', 'choices': [
                {'index': 0, 'message': {'role': 'assistant', 'content': s.text}, 'finish_reason': s.finish}]})
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--served_model_name', default='agent')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--health_token', default='', help='returned by GET /health, so that a launcher can tell its own server')
    ap.add_argument('--max_model_len', type=int, required=True)
    ap.add_argument('--layers', default='all', help="layers kept for reasoning / function ('all' for the linear scorer)")
    ap.add_argument('--obs_layers', default='last', help="layers kept for the observation ('last' for the distance branch)")
    ap.add_argument('--fragments_dir', required=True)
    ap.add_argument('--flush_every', type=int, default=32)
    ap.add_argument('--gpus_per_replica', type=int, default=1)
    ap.add_argument('--max_batch', type=int, default=32, help='sequences decoded together per replica')
    ap.add_argument('--kv_cache_fraction', type=float, default=0.8,
                    help='share of the GPU memory left after loading the model that the KV caches may use')
    ap.add_argument('--no_prefix_cache', action='store_true', help="do not reuse a trajectory's KV across its turns")
    a = ap.parse_args()

    writer = FragmentWriter(a.fragments_dir, a.flush_every)
    n_gpu = torch.cuda.device_count()
    groups = [list(range(i, i + a.gpus_per_replica)) for i in range(0, n_gpu - a.gpus_per_replica + 1, a.gpus_per_replica)]
    replicas = [Replica(a, g, writer) for g in groups] or [Replica(a, None, writer)]

    def stop(*_):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):    # signals that follow must not interrupt the last write
            signal.signal(sig, signal.SIG_IGN)
        writer.flush()
        os._exit(writer.exit_status)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:      # stays ignored under nohup
        signal.signal(signal.SIGHUP, stop)

    def report():
        last, t0 = 0, time.time()
        while True:
            time.sleep(60)
            n = sum(r.n_generated for r in replicas)
            print(f'[{time.strftime("%H:%M:%S")}] {(n - last) / (time.time() - t0):.0f} tokens/s; ' + '  '.join(
                f'replica {i}: batch {len(r.batch)} queue {len(r.queue)} cached {len(r.prefix)}'
                for i, r in enumerate(replicas)), flush=True)
            last, t0 = n, time.time()
    threading.Thread(target=report, daemon=True).start()
    server = ThreadingHTTPServer(('0.0.0.0', a.port), make_handler(replicas, a.served_model_name, a.health_token))
    print(f'serving {a.model} on :{a.port} with {len(replicas)} replica(s), KV budget '
          f'{min(r.budget for r in replicas):,} tokens each; fragments -> {a.fragments_dir}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
