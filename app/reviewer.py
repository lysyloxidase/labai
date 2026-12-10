"""Scientific reviewer: rates a draft report and points out gaps (pattern: Virtual Biotech, Stanford)."""
import json
import re

import ollama

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
CITE = re.compile(r"\[(\d+)\]")
# answer key -> key used by the old Polish prompt (still accepted from the model)
LEGACY_KEYS = {"answers": "odpowiedz", "evidence": "dowody", "completeness": "kompletnosc",  # pl-ok: legacy keys
               "errors": "bledy", "gaps": "braki", "queries": "zapytania"}  # pl-ok: legacy keys


def _ask(prompt, num_predict=900):
    r = ollama.Client(host=OLLAMA).chat(
        model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
        format="json", options={"temperature": 0.1, "num_predict": num_predict})
    return json.loads(r.message.content)


def _pick(d, key, default=None):
    """Value under the English key, falling back to the legacy Polish key."""
    return d[key] if key in d else d.get(LEGACY_KEYS[key], default)


def review(topic, draft, items, log):
    """Rates the draft: 3 criteria rated 1-5 + gaps + follow-up search queries."""
    cited = {int(x) for x in CITE.findall(draft)}
    rows = []
    for i, (d, ex, _) in enumerate(items, 1):
        if cited and i not in cited:
            continue
        head = f"[{i}] {d['title'][:110]} ({d['year']})"
        facts = " ".join((ex or "").split())[:260]
        rows.append(head + (f"\n    Findings: {facts}" if facts else ""))
    titles = "\n".join(rows)
    prompt = (
        f"You are a scientific reviewer. Research topic: {topic}\n\n"
        "Rate the draft report on three criteria (1-5):\n"
        "- answers: does the draft address the research topic,\n"
        "- evidence: are the claims supported by the cited sources (check that the "
        "source number matches its content — compare each claim against the Findings listed "
        "for that source, not just its title; flag reversed mechanisms, changed numbers and "
        "claims the source does not actually make),\n"
        "- completeness: are important aspects of the topic missing.\n\n"
        "Also list concrete errors: reversed mechanisms (an inhibitor called an activator), "
        "claims attributed to the wrong source, repetitions, conclusions without basis. "
        "Write all text in English.\n"
        'Reply with JSON only: {"answers": 1-5, "evidence": 1-5, "completeness": 1-5, '
        '"errors": ["..."], "gaps": ["..."], "queries": ["English search query", "..."]}\n'
        "At most 4 items in 'errors', each up to 150 characters; at most 4 in 'queries' "
        "(English, only if completeness < 4).\n\n"
        f"SOURCES WITH THEIR FINDINGS (numbers 1-{len(items)}):\n{titles[:30000]}\n\nDRAFT:\n{draft[:14000]}")
    d = None
    for attempt, npred in enumerate((1200, 600), 1):
        try:
            d = _ask(prompt, npred)
            break
        except Exception as e:
            if attempt == 2:
                log(f"  (review failed: {e!r})")
                return None
            log(f"  (review — retrying shorter: {type(e).__name__})")
    out = {
        "answers": int(_pick(d, "answers", 5) or 5),
        "evidence": int(_pick(d, "evidence", 5) or 5),
        "completeness": int(_pick(d, "completeness", 5) or 5),
        "errors": [str(x)[:300] for x in (_pick(d, "errors") or [])][:6],
        "gaps": [str(x)[:300] for x in (_pick(d, "gaps") or [])][:6],
        "queries": [str(x)[:120] for x in (_pick(d, "queries") or [])][:4],
    }
    log(f"Review: answers {out['answers']}/5, evidence {out['evidence']}/5, "
        f"completeness {out['completeness']}/5; errors: {len(out['errors'])}")
    for b in out["errors"]:
        log(f"  ✗ {b[:110]}")
    return out


def needs_fix(rev):
    """Correct only when faithfulness to the sources is weak.

    With evidence >= 4, removing sentences leaves holes in the sections
    in which a second review finds new problems.
    """
    return bool(rev) and rev.get("evidence", 5) < 4


def fix_section(topic, section, notes_list, items, idxs, log, n):
    """Rewrites one section according to the reviewer's notes."""
    refs = "\n\n".join(
        f"[{i + 1}] {items[i][0]['title']} ({items[i][0]['year']})\nFindings:\n{items[i][1][:700]}"
        for i in sorted(idxs, key=lambda i: items[i][2], reverse=True)[:14])
    notes = "\n".join(f"- {b}" for b in notes_list)
    allowed = sorted(i + 1 for i in idxs)
    prompt = (
        f"Research topic: {topic}\n\nA reviewer raised these points about this report section:\n{notes}\n\n"
        "Rewrite the section, removing the flagged errors. RULES: keep the '## ' heading from the first "
        "line; every sentence must follow directly from the findings of the cited source; check that the "
        "source number matches its content; remove repetitions; do not add new conclusions. "
        "If a point concerns something that is not in the sources — simply delete that sentence. "
        f"You may cite ONLY these numbers: {allowed}. Delete sentences with any other numbers.\n\n"
        f"SOURCES:\n{refs}\n\nPASSAGE TO REVISE:\n{section}")
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            options={"temperature": 0.2, "num_predict": 1400})
        out = (r.message.content or "").strip()
        log(f"  revised section {n}")
        return out if len(out) > 120 else section
    except Exception as e:
        log(f"  (section not revised {n}: {e!r})")
        return section