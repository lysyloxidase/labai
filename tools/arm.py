import os
import random
import re
from pathlib import Path

import graph
import kag

before = set(kag.load_graph(max_age=0)["sign"])
R = Path.home() / "labai" / "data" / "research"
KEY = re.compile(r"senescen|SASP|chemoresist|radioresist", re.I)
src = []
for md in sorted(R.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True):
    lines = md.read_text(encoding="utf-8", errors="replace").splitlines()
    title = lines[0].lstrip("# ").strip() if lines else md.stem
    if KEY.search(title):
        url = next((l.strip() for l in lines[:4] if l.startswith("http")), "")
        src.append((md, {"title": title, "authors": lines[1].strip() if len(lines) > 1 else "",
                         "kind": "publication", "url": url}))
arm = (os.environ.get("LABAI_GRAPH_MODEL", "qwen35-rag (9B)")
       + (" + thinking" if os.environ.get("LABAI_GRAPH_THINK") == "1" else ""))
print(f"=== arm: {arm} ===", flush=True)
nrel, fails = [0], [0]


def log(m):
    print(m, flush=True)
    mm = re.search(r"(?:relacji|relations): (\d+)", m)  # pl-ok: graph.build log, old and new wording
    if mm:
        nrel[0] += int(mm.group(1))
    if "failed" in m:
        fails[0] += 1
        if fails[0] >= 5:
            raise SystemExit("5 failed papers - stopping this arm")


graph.build(src, log, limit=30)
g = kag.load_graph(max_age=0)
N, S, E = g["nodes"], g["sign"], g["edges"]
new = sorted(set(S) - before)
print(f"\nrelations in batch: {nrel[0]}; new signed: {len(new)} "
      f"({100 * len(new) // max(1, nrel[0])}%); failed papers: {fails[0]}\n")
for i, (u, v) in enumerate(random.sample(new, min(15, len(new))), 1):
    print(f"{i:2d}. {N[u]['name']}  {'→' if S[(u, v)] > 0 else '⊣'}  {N[v]['name']}"
          f"      [{E[u][v]}]")
