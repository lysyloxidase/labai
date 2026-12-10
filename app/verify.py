"""Report verification: is every cited sentence supported by its source."""
import json
import re

import ollama

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
CITE = re.compile(r"\[(\d+)\]")


def sentences(md_text):
    """Sentences with citations; skips headings, the bibliography and bullet points without a citation."""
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


WORD = re.compile(r"[a-z0-9][a-z0-9\-]{2,}")
STOP = set("the and for with that this from were was are has have not its their into than "
           "which also these those between after before during both".split())


def excerpts(text, claim, n=3, size=500):
    """The n windows of the original text that share most content words with the claim."""
    if not text:
        return ""
    want = set(WORD.findall(claim.lower())) - STOP
    if not want:
        return ""
    step = size // 2
    scored = []
    for i in range(0, max(1, len(text) - step), step):
        w = text[i:i + size]
        scored.append((len(want & set(WORD.findall(w.lower()))), i, w))
    best = sorted(scored, key=lambda x: (-x[0], x[1]))[:n]
    best = [b for b in best if b[0] > 0]
    return "\n…\n".join(" ".join(w.split()) for _, _, w in sorted(best, key=lambda x: x[1]))


def check_one(sentence, sources):
    """Is the sentence supported by the cited sources? -> (ok, reason); ok=None = not checked
    (model error or unreadable answer) - such a sentence does NOT count as confirmed."""
    nums = sorted({int(n) for n in CITE.findall(sentence)})
    ctx = []
    for n in nums:
        src = sources.get(n)
        if src:
            d, ex = src
            orig = excerpts(d.get("_text") or d.get("abstract", ""), sentence)
            ctx.append(f"[{n}] {d['title']} ({d['year']})\n"
                       + (f"ORIGINAL TEXT (excerpts):\n{orig}\n" if orig else "")
                       + f"Summary (written by a model, NOT evidence on its own):\n{ex[:800]}")
    if not ctx:
        return False, "cited source does not exist"
    prompt = ("Check whether the CLAIM is supported by the cited sources. The ORIGINAL TEXT "
              "excerpts are the evidence; the summary only helps you find your way. Answer 'yes' "
              "only if the original text directly supports the claim (rephrasing is fine); if a "
              "source has no original text, judge by its summary. "
              "If the claim goes beyond the sources, changes numbers or concerns something "
              "else — answer 'no' and give a short reason in English.\n"
              'Reply with JSON only: {"supported": "yes or no", "reason": "..."}\n\n'
              f"CLAIM:\n{sentence}\n\nSOURCES:\n" + "\n\n".join(ctx))
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            format="json", options={"temperature": 0.0, "num_predict": 200})
        data = json.loads(r.message.content)
        # pl-ok: keys "pokrycie"/"powod" from the old Polish prompt are still accepted
        verdict = str(data.get("supported", data.get("pokrycie", ""))).lower().strip()  # pl-ok: legacy key
    except Exception as e:
        return None, f"not checked: {type(e).__name__}"
    why = str(data.get("reason", data.get("powod", "")))[:200]  # pl-ok: legacy key
    if verdict.startswith(("tak", "yes", "true")):  # pl-ok: model may still answer in Polish
        return True, why
    if verdict.startswith(("nie", "no", "częściow", "czesciow", "partial", "brak", "false",  # pl-ok: Polish verdicts
                           "unsupported", "insufficient", "contradict")):
        return False, why or verdict[:40]
    return None, f"not checked: unreadable verdict {verdict[:20]!r}"


def verify(md_text, items, log, max_checks=40):
    """Returns (annotated markdown, stats). items = list of (d, ex, rel)."""
    sources = {i: (d, ex) for i, (d, ex, _) in enumerate(items, 1)}
    every = sentences(md_text)
    sents, skipped = every[:max_checks], every[max_checks:]
    if not every:
        return md_text, {"checked": 0, "unsupported": 0, "unverified": 0}
    log(f"Verifying {len(sents)} claims…" + (f" ({len(skipped)} over the limit stay unverified)"
                                             if skipped else ""))
    flagged, unchecked, out = [], [], md_text
    for n, s in enumerate(sents, 1):
        ok, why = check_one(s, sources)
        if ok is False:
            flagged.append((s, why))
            out = out.replace(s, s.rstrip(".") + " ⚠", 1)
        elif ok is None:
            unchecked.append((s, why))
            out = out.replace(s, s.rstrip(".") + " (unverified)", 1)
        if n % 10 == 0:
            log(f"  {n}/{len(sents)} (unsupported: {len(flagged)}, unverified: {len(unchecked)})")
    for s in skipped:
        out = out.replace(s, s.rstrip(".") + " (unverified)", 1)
    log(f"Unsupported: {len(flagged)} of {len(sents)}; unverified: {len(unchecked) + len(skipped)}.")
    block = ""
    if flagged:
        block += "\n\n## Claims requiring verification\n" + "\n".join(
            f"- ⚠ {s}\n  – {why}" for s, why in flagged)
    if unchecked or skipped:
        block += ("\n\n## Claims NOT verified\n(unverified) = these sentences have not been checked "
                  "against their sources.\n" + "\n".join(f"- {s}\n  – {why}" for s, why in unchecked)
                  + (f"\n- {len(skipped)} further cited sentence(s) over the limit of {max_checks} checks."
                     if skipped else ""))
    if block:
        # at verification time the report has no bibliography yet (save_report appends it)
        out = (out.replace("\n## References", block + "\n\n## References", 1)
               if "\n## References" in out else out.rstrip() + block + "\n")
    return out, {"checked": len(sents) - len(unchecked),
                 "unsupported": len(flagged), "unverified": len(unchecked) + len(skipped)}