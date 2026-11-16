"""Triangulation: ile niezaleznych zrodel popiera kazde twierdzenie w raporcie.

Nie korzysta of rozumowania modelu - porownuje embeddingi zdan of ustaleniami wszystkich
zrodel i liczy, w ilu pracach pojawia sie zblizone ustalenie.
"""
import re

import numpy as np
import ollama

OLLAMA = "http://localhost:11434"
EMBED = "qwen3-embedding:0.6b"
CITE = re.compile(r"\[(\d+)\]")
PROG = 0.78          # prog podobienstwa uznawany za "to samo ustalenie"
BLOK = 480           # dlugosc fragmentu ustalen branego do porownania


def _embed(texts, log=print, batch=16):
    """Wektory znormalizowane; przy bledzie zwraca None."""
    c = ollama.Client(host=OLLAMA)
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t[:BLOK] for t in texts[i:i + batch]]
        try:
            r = c.embed(model=EMBED, input=chunk)
            out.extend(r["embeddings"])
        except Exception as e:
            log(f"  (triangulation aborted: {type(e).__name__})")
            return None
    X = np.array(out, dtype="float32")
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _facts(items):
    """Ustalenia rozbite na single punkty, of numerem zrodla."""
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
        for zd in re.split(r"(?<=\]\.)\s+", s):
            if len(zd.strip()) > 50 and CITE.search(zd):
                out.append(zd.strip())
    return out


def annotate(body, items, log=print, min_multi=5):
    """Dopisuje do zdan znacznik poparcia. Zwraca (tekst, statystyki)."""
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
    out, stats = body, {"wiele": 0, "kilka": 0, "single": 0}
    for k, zd in enumerate(sents):
        cited = {int(x) for x in CITE.findall(zd)}
        hits = {owner[j] for j in np.where(sim[k] >= PROG)[0]}
        others = hits - cited                      # zrodla inne niz cytowane
        n = len(others) + len(cited)
        if len(others) >= min_multi:
            tag, key = f" ⟨{n} sources⟩", "wiele"
        elif len(others) >= 1:
            tag, key = f" ⟨{n} sources⟩", "kilka"
        else:
            tag, key = " ⟨single source⟩", "single"
        stats[key] += 1
        out = out.replace(zd, zd.rstrip() + tag, 1)

    log(f"  broadly confirmed: {stats['wiele']}, partial: {stats['kilka']}, "
        f"single: {stats['single']}")
    return out, stats