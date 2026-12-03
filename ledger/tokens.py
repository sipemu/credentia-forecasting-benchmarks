"""LLM tokens spent on the GIFT-Eval and fev-bench work: every model call in
the Claude Code transcripts of this project (main session and subagents)
after the ledger's start, each message counted once (a transcript repeats a
message's usage on every content block).

Usage: tokens.py [--since 2026-12-02T19:58:40Z] [--json]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

START = "2026-12-02T19:58:40Z"  # the request "run credentia on GIFT-Eval and fev"
PROJECT = os.path.expanduser("~/.claude/projects/-home-simonm-projects-datascience-fets-benchmark")
FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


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
    tot["calls"] = calls
    tot["total_input_incl_cache"] = sum(tot[k] for k in FIELDS[:3])
    return {"since": since, "models": dict(models), **tot}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=START)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = count(a.since)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for k, v in r.items():
            print(f"{k:28s} {v:,}" if isinstance(v, int) else f"{k:28s} {v}")
