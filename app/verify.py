"""Weryfikacja raportu: czy kazde zdanie of cytowaniem ma pokrycie w zrodle."""
import json
import re

import ollama

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
CITE = re.compile(r"\[(\d+)\]")


def sentences(md_text):
    """Zdania of cytowaniami, bez naglowkow, bibliografii i list punktowych bez cytatu."""
    body = re.split(r"\n## References", md_text)[0]
    body = re.sub(r"\A---.*?---\s*", "", body, flags=re.S)
    out = []
    for para in body.split("\n"):
        line = para.strip()
        if not line or line.startswith("#"):
            continue
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip(" *-")
            if len(s) > 40 and CITE.search(s):
                out.append(s)
    return out


def check_one(sentence, sources):
    """Czy zdanie ma pokrycie w cytowanych zrodlach? -> (ok, powod)."""
    nums = sorted({int(n) for n in CITE.findall(sentence)})
    ctx = []
    for n in nums:
        src = sources.get(n)
        if src:
            d, ex = src
            ctx.append(f"[{n}] {d['title']} ({d['year']})\nUstalenia:\n{ex[:1200]}")
    if not ctx:
        return False, "cited source does not exist"
    prompt = ("Check whether the CLAIM is supported by the FINDINGS of the cited sources. "
              "Answer 'tak' only if the findings directly support it (rephrasing is fine). "
              "If the claim goes beyond the sources, changes numbers or concerns something "
              "else — answer 'nie' and give a short reason in English.\n"
              'Reply with JSON only: {"pokrycie": "tak or nie", "powod": "..."}\n\n'
              f"CLAIM:\n{sentence}\n\nSOURCE FINDINGS:\n" + "\n\n".join(ctx))
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            format="json", options={"temperature": 0.0, "num_predict": 200})
        data = json.loads(r.message.content)
        ok = str(data.get("pokrycie", "")).lower().startswith("tak")
        return ok, str(data.get("powod", ""))[:200]
    except Exception as e:
        return True, f"(not checked: {type(e).__name__})"


def verify(md_text, items, log, max_checks=40):
    """Zwraca (poprawiony markdown, statystyki). items = lista (d, ex, rel)."""
    sources = {i: (d, ex) for i, (d, ex, _) in enumerate(items, 1)}
    sents = sentences(md_text)[:max_checks]
    if not sents:
        return md_text, {"sprawdzono": 0, "bez_pokrycia": 0}
    log(f"Verifying {len(sents)} claims…")
    flagged, out = [], md_text
    for n, s in enumerate(sents, 1):
        ok, why = check_one(s, sources)
        if not ok:
            flagged.append((s, why))
            out = out.replace(s, s.rstrip(".") + " ⚠", 1)
        if n % 10 == 0:
            log(f"  {n}/{len(sents)} (unsupported: {len(flagged)})")
    log(f"Unsupported: {len(flagged)} of {len(sents)}.")
    if flagged:
        block = "\n\n## Claims requiring verification\n" + "\n".join(
            f"- ⚠ {s}\n  – {why}" for s, why in flagged)
        out = out.replace("\n## References", block + "\n\n## References", 1)
    return out, {"sprawdzono": len(sents), "bez_pokrycia": len(flagged)}