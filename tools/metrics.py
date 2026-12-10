#!/usr/bin/env python3
"""KAG quality metrics over time, from data/kag_metrics.jsonl.
Usage:  labai-metrics             week by week
        labai-metrics --last 15   latest answers, one per line"""
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

F = Path.home() / "labai" / "data" / "kag_metrics.jsonl"
rows = [json.loads(x) for x in F.read_text(encoding="utf-8").splitlines() if x.strip()] if F.exists() else []
if not rows:
    sys.exit("No metrics yet - they appear after the first /kag answer after installation.")

if "--last" in sys.argv:
    i = sys.argv.index("--last")
    n = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 and sys.argv[i + 1].isdigit() else 15
    print(f"{'when':16} {'ents':>6} {'pass.':>6} {'graph':>8} {'⚠/sent':>7} {'time':>5}  question")
    for r in rows[-n:]:
        if r.get("failed"):
            print(f"{r['ts']:16} {'FAILED: ' + r['failed']:>35}  {r['q'][:45]}")
            continue
        print(f"{r['ts']:16} {r['entities']:>6} {r['passages']:>6} {r['graph_linked']:>4}/{r['papers']:<3} "
              f"{r['flag_verifier'] + r['flag_gene']:>3}/{r['cited_checked']:<3} {r['seconds']:>4}s  {r['q'][:45]}")
    sys.exit()

weeks = defaultdict(list)
for r in rows:
    y, w, _ = date.fromisoformat(r["ts"][:10]).isocalendar()
    weeks[f"{y}-W{w:02d}"].append(r)
print(f"{'week':9} {'asked':>6} {'failed':>9} {'graph ents':>12} {'graph papers':>14} {'sents w/ ⚠':>11} {'avg time':>9}")
for k in sorted(weeks):
    rs = weeks[k]
    good = [r for r in rs if not r.get("failed")]
    if not good:
        print(f"{k:9} {len(rs):>6} {len(rs):>9}")
        continue
    ent = max(r["entities"] for r in good)
    gl = sum(r["graph_linked"] for r in good) / max(1, sum(r["papers"] for r in good))
    fl = sum(r["flag_verifier"] + r["flag_gene"] for r in good) / max(1, sum(r["cited_checked"] for r in good))
    t = sum(r["seconds"] for r in good) / len(good)
    print(f"{k:9} {len(rs):>6} {len(rs) - len(good):>9} {ent:>12} {gl:>14.0%} {fl:>11.0%} {t:>8.0f}s")
print("\ngraph papers - share of papers in the answer context that back graph facts (higher = better)")
print("sents w/ ⚠   - share of cited sentences that failed the check (lower = better grounded)")
print("With few questions per week the percentages jump a lot; a trend shows from about 10 questions a week.")
