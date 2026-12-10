"""Triangulation: how many independent sources support each claim in the report.

Does not rely on model reasoning - compares sentence embeddings with the findings of all
sources and counts in how many papers a similar finding appears.
"""
import re

import numpy as np
import ollama

OLLAMA = "http://localhost:11434"
EMBED = "qwen3-embedding:0.6b"
CITE = re.compile(r"\[(\d+)\]")
THRESHOLD = 0.78     # similarity threshold treated as "the same finding"
CHUNK_LEN = 480      # length of the findings fragment used for comparison


def _embed(texts, log=print, batch=16):
    """Normalised vectors; returns None on error."""
    c = ollama.Client(host=OLLAMA)
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t[:CHUNK_LEN] for t in texts[i:i + batch]]
        try:
            r = c.embed(model=EMBED, input=chunk)
            out.extend(r["embeddings"])
        except Exception as e:
            log(f"  (triangulation aborted: {type(e).__name__})")
            return None
    X = np.array(out, dtype="float32")
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _facts(items):
    """Findings split into single points, each with its source number."""
    facts, owner = [], []
    for i, (d, ex, _) in enumerate(items, 1):
        for line in re.split(r"\n+|(?<=[.;])\s{2,}", ex or ""):
            line = line.strip(" -•\t")
            if len(line) >= 60:
                facts.append(line)
                owner.append(i)
    return facts, owner


def _sentences(body):
    out = []
    for part in body.split("\n"):
        s = part.strip()
        if not s or s.startswith("#"):
            continue
        for sent in re.split(r"(?<=\]\.)\s+", s):
            if len(sent.strip()) > 50 and CITE.search(sent):
                out.append(sent.strip())
    return out


def annotate(body, items, log=print, min_multi=5):
    """Appends a support marker to each sentence. Returns (text, stats)."""
    facts, owner = _facts(items)
    sents = _sentences(body)
    if len(facts) < 20 or not sents or len(items) < 100:
        return body, {}
    log(f"Triangulation: {len(sents)} claims against {len(facts)} findings from {len(items)} sources…")

    E_f = _embed(facts, log)
    if E_f is None:
        return body, {}
    E_s = _embed(sents, log)
    if E_s is None:
        return body, {}

    sim = E_s @ E_f.T
    out, stats = body, {"many": 0, "several": 0, "single": 0}
    for k, sent in enumerate(sents):
        cited = {int(x) for x in CITE.findall(sent)}
        hits = {owner[j] for j in np.where(sim[k] >= THRESHOLD)[0]}
        others = hits - cited                      # sources other than the cited ones
        n = len(others) + len(cited)
        if len(others) >= min_multi:
            tag, key = f" ⟨{n} sources⟩", "many"
        elif len(others) >= 1:
            tag, key = f" ⟨{n} sources⟩", "several"
        else:
            tag, key = " ⟨single source⟩", "single"
        stats[key] += 1
        out = out.replace(sent, sent.rstrip() + tag, 1)

    log(f"  broadly confirmed: {stats['many']}, partial: {stats['several']}, "
        f"single: {stats['single']}")
    return out, stats