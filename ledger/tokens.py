"""LLM tokens spent on the GIFT-Eval and fev-bench work: every model call in
the Claude Code transcripts of this project (main session and subagents)
after the ledger's start, each message counted once (a transcript repeats a
message's usage on every content block).

With the API price of every token class (Claude Opus 5.5, the official
table https://platform.claude.com/docs/en/about-claude/pricing, read
2026-12-04: standard speed, global routing, the 1M context at standard
rates) in USD and in EUR at the ECB reference rate.

Usage: tokens.py [--since 2026-12-02T19:58:40Z] [--json] [--usd-per-eur 1.0827]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

START = "2026-12-02T19:58:40Z"  # the request "run credentia on GIFT-Eval and fev"
PROJECT = os.path.expanduser("~/.claude/projects/-home-simonm-projects-datascience-fets-benchmark")
FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
# USD per million tokens, Claude Opus 5.5 (thinking tokens are billed as output tokens)
PRICE = {"input_tokens": 4.00, "cache_write_5m": 5.00, "cache_write_1h": 8.00, "cache_read_input_tokens": 0.20,
         "output_tokens": 20.00}
USD_PER_EUR = 1.0827  # ECB euro reference rate, 2026-12-03 (data-api.ecb.europa.eu, EXR D.USD.EUR.SP00.A)


def count(since: str) -> dict:
    seen, tot, models = set(), defaultdict(int), defaultdict(int)
    calls = 0
    files = glob.glob(f"{PROJECT}/*.jsonl") + glob.glob(f"{PROJECT}/*/subagents/*.jsonl")
    for f in files:
        for line in open(f):
            if '"usage"' not in line:
                continue
            d = json.loads(line)
            m = d.get("message") or {}
            u, mid = m.get("usage"), m.get("id")
            if not u or not mid or mid in seen or d.get("timestamp", "") < since:
                continue
            seen.add(mid)
            calls += 1
            models[m.get("model", "?")] += 1
            for k in FIELDS:
                tot[k] += u.get(k) or 0
            tot["thinking_tokens"] += (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
            cc = u.get("cache_creation") or {}
            tot["cache_write_5m"] += cc.get("ephemeral_5m_input_tokens") or 0
            tot["cache_write_1h"] += cc.get("ephemeral_1h_input_tokens") or 0
    tot["calls"] = calls
    tot["total_input_incl_cache"] = sum(tot[k] for k in FIELDS[:3])
    # cache writes without the 5m / 1h split are priced as 1h writes (the dearer)
    tot["cache_write_1h"] += tot["cache_creation_input_tokens"] - tot["cache_write_5m"] - tot["cache_write_1h"]
    cost = {k: tot[k] * PRICE[k] / 1e6 for k in PRICE}
    return {"since": since, "models": dict(models), **tot, "cost_usd": {k: round(v, 2) for k, v in cost.items()},
            "total_usd": round(sum(cost.values()), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=START)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--usd-per-eur", type=float, default=USD_PER_EUR)
    a = ap.parse_args()
    r = count(a.since)
    r["total_eur"] = round(r["total_usd"] / a.usd_per_eur, 2)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for k, v in r.items():
            print(f"{k:28s} {v:,}" if isinstance(v, (int, float)) else f"{k:28s} {v}")
