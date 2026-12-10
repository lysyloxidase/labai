"""Research/KAG switch: topic already researched (similar and recent report) -> answer from the library (KAG);
new or outdated -> research. Threshold and age: env vars LABAI_ROUTE_SIM (0.81) and LABAI_ROUTE_MAX_DAYS (180).
Threshold calibrated 2026-11-16 on 5 topics: covered >= 0.84, new <= 0.78."""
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
        res = {"route": "research", "reason": "The library has no reports yet - running research.", "sim": 0.0}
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
                   "reason": f"This topic was already researched: report from {d} \"{t[:80]}\" (similarity {sim:.2f}). "
                             f"Answering from the library (KAG). To run new research anyway: /research! {topic}"}
        elif sim >= thr:
            res = {"route": "research",
                   "reason": f"A similar report from {d} is {age} days old - running new research to cover newer literature."}
        else:
            res = {"route": "research",
                   "reason": f"New topic (closest report: {sim:.2f} \"{t[:60]}\") - running research."}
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
