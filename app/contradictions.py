"""Detecting contradictions between sources.

Pairs of findings with high semantic similarity but opposite direction of effect.
Code finds the candidates and the model only confirms them - so it does not hallucinate disputes.
"""
import json
import re

import numpy as np
import ollama

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
EMBED = "qwen3-embedding:0.6b"
SIM_MIN = 0.62          # similar enough to be about the same thing
SIM_MAX = 0.93          # but not identical (that would be a repetition)

POLARITY = [
    (r"\b(increase[sd]?|elevat\w+|upregulat\w+|enhanc\w+|promot\w+|induc\w+|higher|greater|"
     r"accumulat\w+|activat\w+|improv\w+|restor\w+|rescu\w+|protect\w+|prevent\w+)\b",
     r"\b(decrease[sd]?|reduc\w+|downregulat\w+|suppress\w+|inhibit\w+|impair\w+|lower|"
     r"attenuat\w+|deplet\w+|abolish\w+|block\w+|worsen\w+|exacerbat\w+|aggravat\w+)\b"),
]
NEG = re.compile(r"\b(no|not|without|failed to|did not|unchanged|unaffected|null)\b", re.I)


def _facts(items, min_rel=4, min_len=60):
    out = []
    for i, (d, ex, rel) in enumerate(items, 1):
        if rel < min_rel:
            continue
        for line in re.split(r"\n+", ex or ""):
            line = line.strip(" -•\t")
            if len(line) >= min_len:
                out.append({"n": i, "txt": line, "year": d.get("year", ""),
                            "title": (d.get("title") or "")[:80]})
    return out


def _polarity(text):
    """+1 for an upward direction, -1 for a downward one, 0 when unclear."""
    t = text.lower()
    score = 0
    for up, down in POLARITY:
        u, dn = len(re.findall(up, t)), len(re.findall(down, t))
        score += (1 if u > dn else -1 if dn > u else 0)
    if NEG.search(t):
        score = -score
    return score


def _embed(texts, log):
    c = ollama.Client(host=OLLAMA)
    vecs = []
    for i in range(0, len(texts), 16):
        try:
            r = c.embed(model=EMBED, input=[x[:480] for x in texts[i:i + 16]])
            vecs.extend(r["embeddings"])
        except Exception as e:
            log(f"  (contradiction scan aborted: {type(e).__name__})")
            return None
    X = np.array(vecs, dtype="float32")
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _confirm(topic, a, b, log):
    """The model confirms whether the pair is a real contradiction. Returns a description or None."""
    prompt = (
        f"Research topic: {topic}\n\n"
        "Two findings from different papers are below. Decide whether they point in OPPOSITE "
        "directions about the same molecule, pathway or process — one reports an increase, "
        "protection or activation where the other reports the reverse.\n"
        "Answer 'yes' even when the studies differ in cell type, tissue, model or dose: such "
        "context-dependent opposites are exactly what a reader needs to know. Use the 'context' "
        "field to name the difference.\n"
        "Answer 'no' only when the two findings concern genuinely different molecules or "
        "processes, or when they actually agree.\n"
        "Be generous: if a reader comparing these two sentences would notice tension "
        "between them, answer 'yes'.\n"
        'Reply with JSON only: {"contradiction": "yes or no", "summary": "one sentence in English '
        'naming what the two sources disagree about", "context": "one sentence on what could '
        'explain the difference, or empty"}\n\n'
        f"FINDING A [{a['n']}] ({a['year']}): {a['txt'][:450]}\n\n"
        f"FINDING B [{b['n']}] ({b['year']}): {b['txt'][:450]}")
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            format="json", options={"temperature": 0.0, "num_predict": 300})
        d = json.loads(r.message.content)
    except Exception:
        return None
    if not str(d.get("contradiction", "")).lower().startswith("y"):
        return None
    return {"a": a["n"], "b": b["n"],
            "summary": str(d.get("summary", ""))[:300],
            "context": str(d.get("context", ""))[:300]}


LAST_PAIRS = []          # pairs from the last scan, with titles and DOIs (read by research.py)


def _ident(items, n):
    """Title and identifier of paper number n (_facts numbering: from 1)."""
    try:
        d = items[n - 1][0]
    except Exception:
        return {"n": n, "title": "", "url": ""}
    return {"n": n, "title": (d.get("title") or "")[:200],
            "url": d.get("url") or (f"https://doi.org/{d['doi']}" if d.get("doi") else ""),
            "year": str(d.get("year", ""))}


def find(topic, items, log=print, max_pairs=40, max_out=10):
    """Returns markdown with a contradictions section, or an empty string.
    Pairs with titles and DOIs stay in LAST_PAIRS - research.py saves them for KAG."""
    global LAST_PAIRS
    LAST_PAIRS = []
    facts = _facts(items)
    if len(facts) < 25:
        return ""
    pol = [_polarity(f["txt"]) for f in facts]
    idx = [i for i, p in enumerate(pol) if p != 0]
    if len(idx) < 10:
        return ""
    log(f"Contradiction scan: {len(idx)} directional findings…")

    X = _embed([facts[i]["txt"] for i in idx], log)
    if X is None:
        return ""
    sim = X @ X.T
    cands = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if pol[idx[a]] == pol[idx[b]]:
                continue
            if facts[idx[a]]["n"] == facts[idx[b]]["n"]:
                continue                      # same paper
            s = float(sim[a, b])
            if SIM_MIN <= s <= SIM_MAX:
                cands.append((s, idx[a], idx[b]))
    cands.sort(reverse=True)
    log(f"  {len(cands)} candidate pairs, checking the top {min(max_pairs, len(cands))}")

    out, seen = [], set()
    for s, a, b in cands[:max_pairs]:
        key = tuple(sorted((facts[a]["n"], facts[b]["n"])))
        if key in seen:
            continue
        c = _confirm(topic, facts[a], facts[b], log)
        if c:
            seen.add(key)
            out.append(c)
            log(f"  ✗ [{c['a']}] vs [{c['b']}]: {c['summary'][:70]}")
        if len(out) >= max_out:
            break
    if not out:
        log("  no confirmed contradictions")
        return ""
    md = ["\n## Conflicting findings\n",
          "_Pairs of findings pointing in opposite directions, confirmed source by source._\n"]
    for c in out:
        md.append(f"- **[{c['a']}] vs [{c['b']}]** — {c['summary']}"
                  + (f" _Possible explanation: {c['context']}_" if c["context"] else ""))
    LAST_PAIRS = [{"topic": topic, "summary": c.get("summary", ""), "context": c.get("context", ""),
                   "a": _ident(items, c["a"]), "b": _ident(items, c["b"])} for c in out]
    log(f"Confirmed contradictions: {len(out)}")
    return "\n".join(md)
