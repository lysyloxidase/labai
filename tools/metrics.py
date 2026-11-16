#!/usr/bin/env python3
"""Pomiary jakosci KAG w czasie, z data/kag_metrics.jsonl.
Uzycie:  labai-metrics             tydzien po tygodniu
         labai-metrics --last 15   ostatnie odpowiedzi, jedna pod druga"""
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

F = Path.home() / "labai" / "data" / "kag_metrics.jsonl"
rows = [json.loads(x) for x in F.read_text(encoding="utf-8").splitlines() if x.strip()] if F.exists() else []
if not rows:
    sys.exit("Brak pomiarów - pojawią się po pierwszej odpowiedzi /kag po instalacji.")

if "--last" in sys.argv:
    i = sys.argv.index("--last")
    n = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 and sys.argv[i + 1].isdigit() else 15
    print(f"{'kiedy':16} {'encje':>6} {'fragm.':>6} {'z grafu':>8} {'⚠/zdań':>7} {'czas':>5}  pytanie")
    for r in rows[-n:]:
        if r.get("failed"):
            print(f"{r['ts']:16} {'NIEUDANA: ' + r['failed']:>35}  {r['q'][:45]}")
            continue
        print(f"{r['ts']:16} {r['entities']:>6} {r['passages']:>6} {r['graph_linked']:>4}/{r['papers']:<3} "
              f"{r['flag_verifier'] + r['flag_gene']:>3}/{r['cited_checked']:<3} {r['seconds']:>4}s  {r['q'][:45]}")
    sys.exit()

weeks = defaultdict(list)
for r in rows:
    y, w, _ = date.fromisoformat(r["ts"][:10]).isocalendar()
    weeks[f"{y}-W{w:02d}"].append(r)
print(f"{'tydzień':9} {'pytań':>6} {'nieudane':>9} {'encje grafu':>12} {'prace z grafu':>14} {'zdania z ⚠':>11} {'śr. czas':>9}")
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
print("\nprace z grafu - jaka część prac w kontekście odpowiedzi stoi za faktami grafu (więcej = lepiej)")
print("zdania z ⚠   - jaka część zdań z cytatami nie przeszła kontroli (mniej = lepiej ugruntowane)")
print("Przy kilku pytaniach w tygodniu procenty mocno skaczą; trend widać od ok. 10 pytań tygodniowo.")
