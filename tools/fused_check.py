"""Fused q8 decode on real weights: the 81k session, kv_fused_decode off vs on, one setting per process.

usage: PYTHONPATH=.:../lagunaLab python3 -m tools.fused_check --config moestream.toml --fused false|true
           [--ctx 81000] [--tokens 128] [--out results/fused_check.json]

Loads the engine from the config as the server would (memory_gb, kv_bits 8, kv_sessions), with
kv_fused_decode from --fused; prefills the first --ctx tokens of lagunaLab's longest captured
session (django__django-11039, chat template, thinking on) in 2048-token steps; decodes --tokens
greedily. Appends a row (decode tok/s, prefill tok/s, MLX peak, tokens) to --out; once both rows are
there, prints whether the tokens are identical and the speedup.
"""
import argparse
import dataclasses
import json
from pathlib import Path

import mlx.core as mx

from tools.decode_prof import decode, prefill

GB = 1e9
SESSION = "../lagunaLab/traces/django__django-11039.jsonl"


def run(model, ids, tokens):
    mx.reset_peak_memory()
    cache, t, pf = prefill(model, ids)
    row = decode(model, cache, t, tokens, model.args.layer_types, instrument=False)
    return {**row, "prefill_tok_s": pf, "ctx": len(ids), "peak_gb": mx.get_peak_memory() / GB}


def compare(rows):
    by = {r["fused"]: r for r in rows}
    if set(by) != {False, True}:
        return None
    off, on = by[False], by[True]
    return {"same_tokens": off["tokens"] == on["tokens"], "speedup": on["tok_s"] / off["tok_s"],
            "peak_delta_gb": on["peak_gb"] - off["peak_gb"]}


def main():
    from replay.session import load_session, tokenize

    from moestream.config import EngineConfig
    from moestream.load import load
    from tools.serve import cap_buffer_pool

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fused", choices=("false", "true"), required=True)
    p.add_argument("--ctx", type=int, default=81000)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--out", default="results/fused_check.json")
    a = p.parse_args()
    cfg = dataclasses.replace(EngineConfig.read(a.config), kv_bits=8, kv_fused_decode=a.fused == "true")
    cap_buffer_pool(cfg.mlx_cache_gb)
    model, tok = load(cfg)
    ids = tokenize(tok, *load_session(SESSION))[0][: a.ctx].tolist()
    row = {"fused": cfg.kv_fused_decode, "memory_gb": cfg.memory_gb, **run(model, ids, a.tokens)}
    out = Path(a.out)
    rows = [r for r in (json.loads(out.read_text()) if out.exists() else []) if r["fused"] != row["fused"]] + [row]
    out.write_text(json.dumps(rows, indent=1))
    print(json.dumps({k: v for k, v in row.items() if k != "tokens"}), flush=True)
    c = compare(rows)
    if c:
        print("compare:", json.dumps(c), flush=True)


if __name__ == "__main__":
    main()
