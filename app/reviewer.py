"""Recenzent naukowy: ocenia szkic raportu i wskazuje braki (wzor: Virtual Biotech, Stanford)."""
import json
import re

import ollama

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
CITE = re.compile(r"\[(\d+)\]")


def _ask(prompt, num_predict=900):
    r = ollama.Client(host=OLLAMA).chat(
        model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
        format="json", options={"temperature": 0.1, "num_predict": num_predict})
    return json.loads(r.message.content)


def review(topic, draft, items, log):
    """Ocena szkicu: 3 kryteria 1-5 + braki + zapytania dogrywkowe."""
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
        "- odpowiedz: czy szkic odpowiada na temat researchu,\n"
        "- dowody (evidence): are the claims supported by the cited sources (check that the "
        "source number matches its content — compare each claim against the Findings listed "
        "for that source, not just its title; flag reversed mechanisms, changed numbers and "
        "claims the source does not actually make),\n"
        "- kompletnosc (completeness): are important aspects of the topic missing.\n\n"
        "Also list concrete errors: reversed mechanisms (an inhibitor called an activator), "
        "claims attributed to the wrong source, repetitions, conclusions without basis. "
        "Write all text in English.\n"
        'Reply with JSON only: {"odpowiedz": 1-5, "dowody": 1-5, "kompletnosc": 1-5, '
        '"bledy": ["..."], "braki": ["..."], "zapytania": ["English search query", "..."]}\n'
        "At most 4 items in 'bledy', each up to 150 characters; at most 4 in 'zapytania' "
        "(English, only if kompletnosc < 4).\n\n"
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
        "odpowiedz": int(d.get("odpowiedz", 5) or 5),
        "dowody": int(d.get("dowody", 5) or 5),
        "kompletnosc": int(d.get("kompletnosc", 5) or 5),
        "bledy": [str(x)[:300] for x in (d.get("bledy") or [])][:6],
        "braki": [str(x)[:300] for x in (d.get("braki") or [])][:6],
        "zapytania": [str(x)[:120] for x in (d.get("zapytania") or [])][:4],
    }
    log(f"Review: answers {out['odpowiedz']}/5, evidence {out['dowody']}/5, "
        f"completeness {out['kompletnosc']}/5; errors: {len(out['bledy'])}")
    for b in out["bledy"]:
        log(f"  ✗ {b[:110]}")
    return out


def needs_fix(rev):
    """Korygujemy tylko, gdy wiernosc zrodlom jest slaba.

    Przy dowodach >= 4 usuwanie zdan zostawia w sekcjach luki,
    w ktorych druga recenzja znajduje nowe problemy.
    """
    return bool(rev) and rev.get("dowody", 5) < 4


def fix_section(topic, section, uwagi_list, items, idxs, log, n):
    """Przepisuje jedna sekcje of uwagami recenzenta."""
    refs = "\n\n".join(
        f"[{i + 1}] {items[i][0]['title']} ({items[i][0]['year']})\nUstalenia:\n{items[i][1][:700]}"
        for i in sorted(idxs, key=lambda i: items[i][2], reverse=True)[:14])
    uwagi = "\n".join(f"- {b}" for b in uwagi_list)
    allowed = sorted(i + 1 for i in idxs)
    prompt = (
        f"Research topic: {topic}\n\nA reviewer raised these points about this report section:\n{uwagi}\n\n"
        "Rewrite the section, removing the flagged errors. ZASADY: zachowaj nagłówek '## ' of pierwszej "
        "linii; każde zdanie musi wynikać wprost of findings cytowanego źródła; sprawdź, czy numer "
        "źródła pasuje do jego treści; usuń powtórzenia; nie dopisuj nowych wniosków. "
        "Jeśli uwaga dotyczy czegoś, czego w źródłach nie ma — po prostu usuń to zdanie. "
        f"WOLNO ci cytować wyłącznie numery: {allowed}. Zdania of innymi numerami usuń.\n\n"
        f"ŹRÓDŁA:\n{refs}\n\nFRAGMENT DO POPRAWY:\n{section}")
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