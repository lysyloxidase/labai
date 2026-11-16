"""Graf wiedzy: encje i relacje z dokumentow -> notatki z wikilinkami w skarbcu Obsidiana."""
import json
import os
import re
from datetime import date
from pathlib import Path

import ollama

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
VAULT = Path.home() / "labai" / "vault"
NOTES = VAULT / "graf"
SRC_NOTES = VAULT / "zrodla"
STATE = VAULT / "graf" / ".przetworzone.json"
TYPES = ["protein/gene", "chemical compound", "process/mechanism",
         "disease/condition", "method/technique", "concept",
         "organism/tissue"]


def safe(name):
    return re.sub(r"[\\/:*?\"<>|\[\]#^]", "-", name).strip()[:80]


def _state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(st):
    NOTES.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def extract(text, title):
    prompt = (
        "From the scientific text below, list the key entities and the relations between them.\n"
        f"Entity types: {', '.join(TYPES)}.\n"
        "Rules: 5-12 entities; short singular names in English, using the standard symbol for proteins, "
        "genes and compounds (GPX4, TP53, cisplatin); relations only between the listed entities; "
        "invent nothing.\n"
        "Each relation is [A, phrase, B, effect]:\n"
        "- phrase: a precise verb or 2-4 word phrase from the text ('deubiquitinates', "
        "'represses transcription of', 'confers resistance to');\n"
        "- effect: \"+\" if A increases the amount, activity or occurrence of B; \"-\" if A decreases "
        "it (inhibits, suppresses, degrades, protects against, confers resistance to, treats); "
        "\"0\" if the relation has no direction (binds, is a type of, correlates with, is a biomarker of).\n"
        "Prefer directional relations; use 'regulates' or 'associated with' only when the text gives "
        "no direction. If an entity belongs to a class that is also listed (olaparib and PARP "
        "inhibitor), add [member, \"is a type of\", class, \"0\"].\n"
        'Reply with JSON only: {"entities": [{"name": "...", "type": "...", "opis": "one sentence"}], '
        '"relations": [["A", "phrase", "B", "+"]]}\n\n'
        f"TITLE: {title}\n\nTEXT:\n{text[:18000]}")
    gm = os.environ.get("LABAI_GRAPH_MODEL", MODEL)       # osobny model tylko do ekstrakcji
    think = os.environ.get("LABAI_GRAPH_THINK") == "1"    # tryb rozumowania
    opts = {"temperature": 0.1, "num_predict": 4000 if think else 1400}
    if gm != MODEL:
        opts["num_ctx"] = 8192           # inny model: jawny kontekst, domyslny bywa za krotki
    r = ollama.Client(host=OLLAMA, timeout=420 if think else 180).chat(
        model=gm, messages=[{"role": "user", "content": prompt}], think=think,
        format="json", options=opts)
    data = json.loads(r.message.content)
    ents, rels = [], []
    for e in data.get("entities") or []:
        if isinstance(e, dict) and str(e.get("name", "")).strip():
            ents.append({"name": str(e["name"]).strip()[:80],
                         "type": str(e.get("type", "concept")).strip()[:40],
                         "opis": str(e.get("opis", "")).strip()[:300]})
    names = {e["name"].lower() for e in ents}
    for r3 in data.get("relations") or []:
        if isinstance(r3, list) and len(r3) in (3, 4) and all(isinstance(x, str) for x in r3):
            a, rel, b = (x.strip()[:80] for x in r3[:3])
            eff = r3[3].strip().lower() if len(r3) == 4 else ""
            s = (1 if eff.startswith(("+", "pos", "incr", "up"))
                 else -1 if eff.startswith(("-", "−", "neg", "decr", "down")) else None)
            try:                         # te same reguly korekty co w KAG ("treats" zawsze -)
                from kag import fix_sign
                s = fix_sign(rel, s)
            except Exception:
                pass
            if s:
                rel += " (+)" if s > 0 else " (−)"   # znak efektu w notatce, czytany przez KAG
            if a.lower() in names and b.lower() in names and a.lower() != b.lower():
                rels.append([a, rel, b])
    return ents, rels

def upsert_entity(ent, source_note, relations):
    """Notatka encji: typ, opis, relacje (bez duplikatow), liczba zrodel."""
    NOTES.mkdir(parents=True, exist_ok=True)
    path = NOTES / f"{safe(ent['name'])}.md"
    if not path.exists():
        path.write_text(
            f"---\ntags: [graph]\ntype: \"{ent['type']}\"\nsources: 0\ncreated: {date.today()}\n---\n"
            f"# {ent['name']}\n\n*{ent['type']}* — {ent['opis']}\n\n## Links\n\n## Sources\n",
            encoding="utf-8")
    txt = path.read_text(encoding="utf-8")
    existing = set(txt.splitlines())
    new_links = []
    for a, rel, b in relations:
        if a == ent["name"]:
            line = f"- {rel} → [[{safe(b)}|{b}]]"
        else:
            line = f"- [[{safe(a)}|{a}]] → {rel}"
        if line not in existing and line not in new_links:
            new_links.append(line)
    if new_links:
        txt = txt.replace("## Links\n", "## Links\n" + "\n".join(new_links) + "\n", 1)
    src = f"- [[{source_note}]]"
    if src not in existing:
        txt = txt.replace("## Sources\n", f"## Sources\n{src}\n", 1)
        n = len(re.findall(r"^- \[\[", txt[txt.index("## Sources"):], re.M))
        txt = re.sub(r"^sources: \d+$", f"sources: {n}", txt, count=1, flags=re.M)
    path.write_text(txt, encoding="utf-8")


def write_source_note(title, meta, ents, rels):
    """Notatka dokumentu: metadane + lista encji jako wikilinki."""
    SRC_NOTES.mkdir(parents=True, exist_ok=True)
    note = safe(title)
    path = SRC_NOTES / f"{note}.md"
    head = (f"---\ntags: [zrodlo]\nrodzaj: \"{meta.get('kind', '')}\"\nrok: \"{meta.get('year', '')}\"\n"
            f"url: \"{meta.get('url', '')}\"\n---\n# {title}\n\n")
    body = f"{meta.get('authors', '')}\n\n" if meta.get("authors") else ""
    body += "## Encje\n" + "".join(f"- [[{safe(e['name'])}|{e['name']}]] ({e['type']})\n" for e in ents)
    if rels:
        body += "\n## Relacje\n" + "".join(
            f"- [[{safe(a)}|{a}]] — {rel} → [[{safe(b)}|{b}]]\n" for a, rel, b in rels)
    if meta.get("url"):
        body += f"\n{meta['url']}\n"
    path.write_text(head + body, encoding="utf-8")
    return note


def process_file(md_path, meta, log):
    st = _state()
    key = str(md_path)
    if st.get(key):
        return 0
    text = md_path.read_text(encoding="utf-8")
    title = meta.get("title") or md_path.stem
    log(f"Analysing: {title[:70]}…")
    try:
        ents, rels = extract(text, title)
    except Exception as e:
        log(f"  (failed: {e})")
        return 0
    if not ents:
        log("  (brak encji)")
        st[key] = True
        _save_state(st)
        return 0
    note = write_source_note(title, meta, ents, rels)
    for e in ents:
        upsert_entity(e, note, [r for r in rels if e["name"] in (r[0], r[2])])
    log(f"  encji: {len(ents)}, relacji: {len(rels)}")
    st[key] = True
    _save_state(st)
    return len(ents)


def build(sources, log, limit=None):
    """sources: lista (Path, meta). Przetwarza tylko nowe pliki."""
    total, n = 0, 0
    for md_path, meta in sources:
        if limit and n >= limit:
            break
        added = process_file(md_path, meta, log)
        if added:
            n += 1
            total += added
    log(f"Done. New documents: {n}, entities: {total}. Notes in vault/graf and vault/zrodla.")
    return {"documents": n, "entities": total}


def entity_names():
    return sorted(p.stem for p in NOTES.glob("*.md"))


def find_entities(question, limit=6):
    """Encje wspomniane w pytaniu (dopasowanie po nazwie, bez ogonkow i wielkosci liter)."""
    import unicodedata

    def key(s):
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()

    qk = key(question)

    def stem(s):
        return " ".join(w[:-2] if len(w) > 6 else w[:-1] if len(w) > 4 else w for w in s.split())

    qs = stem(qk)
    qwords = set(qk.split()) | set(qs.split())

    def matches(n):
        k = key(n)
        if k in qk:                       # pelna nazwa wystepuje w pytaniu
            return True
        ws = k.split()
        if len(ws) > 1:                   # wielowyrazowe: dopasowanie po rdzeniach
            return stem(k) in qs
        return len(k) > 4 and stem(k) in qwords   # jednowyrazowe: rdzen = cale slowo

    hits = [n for n in entity_names() if len(n) > 2 and matches(n)]
    hits.sort(key=len, reverse=True)
    out = []
    for h in hits:
        if not any(key(h) in key(o) for o in out):
            out.append(h)
    return out[:limit]


def neighbours(name, depth=1):
    """Encje polaczone of dana notatka (wikilinki w sekcji Powiazania)."""
    seen, frontier = {name}, [name]
    for _ in range(depth):
        nxt = []
        for cur in frontier:
            p = NOTES / f"{safe(cur)}.md"
            if not p.exists():
                continue
            block = re.search(r"## Links\n(.*?)(?=\n## |\Z)", p.read_text(encoding="utf-8"), re.S)
            for m in re.finditer(r"\[\[([^\]|]+)", block.group(1) if block else ""):
                n = m.group(1).strip()
                if n not in seen:
                    seen.add(n)
                    nxt.append(n)
        frontier = nxt
    return seen - {name}


def note_text(name, max_chars=1200):
    p = NOTES / f"{safe(name)}.md"
    if not p.exists():
        return ""
    return re.sub(r"\A---.*?---\s*", "", p.read_text(encoding="utf-8"), flags=re.S)[:max_chars]


def context_for(question, depth=1):
    """Kontekst z grafu do pytania: notatki trafionych encji + ich sasiedzi."""
    ents = find_entities(question)
    if not ents:
        return "", []
    parts, linked = [], set()
    for e in ents:
        parts.append(f"### {e}\n{note_text(e)}")
        linked |= neighbours(e, depth)
    for n in sorted(linked - set(ents))[:12]:
        t = note_text(n, 400)
        if t:
            parts.append(f"### {n} (related)\n{t}")
    return "\n\n".join(parts)[:9000], ents