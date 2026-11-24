"""Przelacznik research/KAG: temat juz badany (podobny i swiezy raport) -> odpowiedz z biblioteki (KAG);
nowy albo przestarzaly -> research. Prog i wiek: zmienne LABAI_ROUTE_SIM (0.81) i LABAI_ROUTE_MAX_DAYS (180).
Prog skalibrowany 2026-11-16 na 5 tematach: pokryte >= 0.84, nowe <= 0.78."""
import json
import math
import os
import re
import time
from datetime import date
from pathlib import Path

EM = "qwen3-embedding:0.6b"
REPORTS = Path.home() / "labai" / "vault" / "research"
LOG = Path.home() / "labai" / "data" / "route_log.jsonl"
_CACHE = {}


def report_topics(folder=None):
    out = []
    for f in sorted((folder or REPORTS).glob("*.md")):
        head = f.read_text(encoding="utf-8", errors="replace")[:800]
        m = re.search(r'^topic:\s*"?(.*?)"?\s*$', head, re.M)
        out.append((f.name[:10], m.group(1) if m else f.stem[13:].replace("_", " "), f.name))
    return out


def _ollama_embed(texts):
    import ollama
    import kag
    cl = ollama.Client(host=kag.OLLAMA, timeout=60)
    try:
        return cl.embed(model=EM, input=texts)["embeddings"]
    except Exception:
        return [cl.embeddings(model=EM, prompt=x)["embedding"] for x in texts]


def _cos(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def decide(topic, embed=None, folder=None, today=None, log=True):
    embed = embed or _ollama_embed
    thr = float(os.environ.get("LABAI_ROUTE_SIM", "0.81"))
    maxd = int(os.environ.get("LABAI_ROUTE_MAX_DAYS", "180"))
    reps = report_topics(folder)
    if not reps:
        res = {"route": "research", "reason": "Biblioteka nie ma jeszcze raportów - robię research.", "sim": 0.0}
    else:
        need = [t for _, t, _ in reps if t not in _CACHE]
        if need:
            for t, e in zip(need, embed(need)):
                _CACHE[t] = e
        te = embed([topic])[0]
        sim, d, t, name = max(((_cos(te, _CACHE[t]), d, t, n) for d, t, n in reps), key=lambda x: x[0])
        try:
            age = ((today or date.today()) - date.fromisoformat(d)).days
        except ValueError:
            age = None
        if sim >= thr and (age is None or age <= maxd):
            res = {"route": "kag", "report": name,
                   "reason": f"Ten temat był już badany: raport z {d} „{t[:80]}” (podobieństwo {sim:.2f}). "
                             f"Odpowiadam z biblioteki (KAG). Nowy research mimo to: /research! {topic}"}
        elif sim >= thr:
            res = {"route": "research",
                   "reason": f"Podobny raport z {d} ma {age} dni - robię nowy research, żeby objąć nowszą literaturę."}
        else:
            res = {"route": "research",
                   "reason": f"Nowy temat (najbliższy raport: {sim:.2f} „{t[:60]}”) - robię research."}
        res.update(sim=round(sim, 3), match=t, age_days=age)
    if log:
        try:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M"), "topic": topic[:200],
                                    **{k: res.get(k) for k in ("route", "sim", "match", "age_days")}},
                                   ensure_ascii=False) + "\n")
        except Exception:
            pass
    return res
