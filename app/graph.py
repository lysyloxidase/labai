"""Knowledge graph: entities and relations from documents -> notes with wikilinks in the Obsidian vault."""
import json
import os
import re
import unicodedata
from datetime import date
from pathlib import Path

import ollama

import atomic

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
VAULT = Path.home() / "labai" / "vault"
NOTES = VAULT / "graf"  # pl-ok: existing vault folder name (entity notes)
SRC_NOTES = VAULT / "zrodla"  # pl-ok: existing vault folder name (source notes)
STATE = VAULT / "graf" / ".przetworzone.json"  # pl-ok: existing state file (processed documents)
TYPES = ["protein/gene", "chemical compound", "process/mechanism",
         "disease/condition", "method/technique", "concept",
         "organism/tissue"]


def safe(name):
    return re.sub(r"[\\/:*?\"<>|\[\]#^]", "-", name).strip()[:80]


def _state():
    st = atomic.read_json(STATE, {})
    return st if isinstance(st, dict) else {}


def _save_state(st):
    NOTES.mkdir(parents=True, exist_ok=True)
    atomic.write_json(STATE, st, indent=1)


def extract(text, title):
    prompt = (
        "From the scientific text below, list the key entities and the relations between them.\n"
        f"Entity types: {', '.join(TYPES)}.\n"
        "Rules: 5-12 entities; short singular names in English, using the standard symbol for proteins, "
        "genes and compounds (GPX4, TP53, cisplatin); relations only between the listed entities; "
        "invent nothing.\n"
        "Each relation is [A, phrase, B, effect, quote, context]:\n"
        "- phrase: a precise verb or 2-4 word phrase from the text ('deubiquitinates', "
        "'represses transcription of', 'confers resistance to');\n"
        "- effect: \"+\" if A increases the amount, activity or occurrence of B; \"-\" if A decreases "
        "it (inhibits, suppresses, degrades, protects against, confers resistance to, treats); "
        "\"0\" if the relation has no direction (binds, is a type of, correlates with, is a biomarker of).\n"
        "- quote: the sentence from the TEXT that states the relation, copied word for word "
        "(at most 300 characters); a relation you cannot quote must not be listed;\n"
        "- context: {\"species\": \"\", \"tissue\": \"cell type, tissue or organ\", \"model\": \"in vitro, "
        "in vivo, human or in silico\", \"dose\": \"\", \"time\": \"\"} - only what the text states, "
        "empty strings otherwise.\n"
        "Prefer directional relations; use 'regulates' or 'associated with' only when the text gives "
        "no direction. If an entity belongs to a class that is also listed (olaparib and PARP "
        "inhibitor), add [member, \"is a type of\", class, \"0\"].\n"
        'Reply with JSON only: {"entities": [{"name": "...", "type": "...", "description": "one sentence"}], '
        '"relations": [["A", "phrase", "B", "+", "quote", {"species": "", "tissue": "", "model": "", '
        '"dose": "", "time": ""}]]}\n\n'
        f"TITLE: {title}\n\nTEXT:\n{text[:18000]}")
    gm = os.environ.get("LABAI_GRAPH_MODEL", MODEL)       # separate model for extraction only
    think = os.environ.get("LABAI_GRAPH_THINK") == "1"    # reasoning (thinking) mode
    opts = {"temperature": 0.1, "num_predict": 4000 if think else 2400}   # quotes need room
    if gm != MODEL:
        opts["num_ctx"] = 8192           # other model: explicit context, its default is often too short
    r = ollama.Client(host=OLLAMA, timeout=420 if think else 180).chat(
        model=gm, messages=[{"role": "user", "content": prompt}], think=think,
        format="json", options=opts)
    data = json.loads(r.message.content)
    ents, rels = [], []
    for e in data.get("entities") or []:
        if isinstance(e, dict) and str(e.get("name", "")).strip():
            ents.append({"name": str(e["name"]).strip()[:80],
                         "type": str(e.get("type", "concept")).strip()[:40],
                         "description": str(e.get("description") or e.get("opis")  # pl-ok: older prompt key
                                            or "").strip()[:300]})
    names = {e["name"].lower() for e in ents}
    flat = _norm(text[:18000])
    ev, dropped = {}, 0
    for r3 in data.get("relations") or []:
        if not isinstance(r3, list) or len(r3) < 3:
            continue
        quote = r3[4].strip() if len(r3) > 4 and isinstance(r3[4], str) else ""
        ctx = r3[5] if len(r3) > 5 and isinstance(r3[5], dict) else {}
        r3 = r3[:4]
        if len(r3) in (3, 4) and all(isinstance(x, str) for x in r3):
            a, rel, b = (x.strip()[:80] for x in r3[:3])
            eff = r3[3].strip().lower() if len(r3) == 4 else ""
            s = (1 if eff.startswith(("+", "pos", "incr", "up"))
                 else -1 if eff.startswith(("-", "−", "neg", "decr", "down")) else None)
            try:                         # same correction rules as in KAG ("treats" is always -)
                from kag import fix_sign
                s = fix_sign(rel, s)
            except Exception:
                pass
            if s:
                rel += " (+)" if s > 0 else " (−)"   # effect sign in the note, read by KAG
            if a.lower() in names and b.lower() in names and a.lower() != b.lower():
                rels.append([a, rel, b])
                # evidence counts only if the quote really is in the paper (no paraphrase, no invention)
                ok = len(_norm(quote)) >= 20 and _norm(quote) in flat
                dropped += bool(quote) and not ok
                ev[(a, rel, b)] = {
                    "quote": " ".join(quote.split())[:300] if ok else "",
                    "context": {k: " ".join(str(v).split())[:60] for k, v in ctx.items()
                                if k in CONTEXT_KEYS and str(v).strip()}}
    if dropped:
        print(f"  ({dropped} quote(s) not found verbatim in the text - relation kept without evidence)")
    return ents, rels, ev


CONTEXT_KEYS = ("species", "tissue", "model", "dose", "time")


def _norm(t):
    """Case, whitespace, hyphen/dash and quote variants do not make a quote non-verbatim."""
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"[\u2010-\u2015\u2212-]", "-", t)
    t = re.sub(r"[\u2018\u2019\u201c\u201d\"']", "", t)
    return " ".join(re.sub(r"-\s+", "-", t).split())

def upsert_entity(ent, source_note, relations):
    """Entity note: type, description, relations (no duplicates), number of sources."""
    NOTES.mkdir(parents=True, exist_ok=True)
    path = NOTES / f"{safe(ent['name'])}.md"
    if not path.exists():
        path.write_text(
            f"---\ntags: [graph]\ntype: \"{ent['type']}\"\nsources: 0\ncreated: {date.today()}\n---\n"
            f"# {ent['name']}\n\n*{ent['type']}* — {ent['description']}\n\n## Links\n\n## Sources\n",
            encoding="utf-8")
    txt = path.read_text(encoding="utf-8")
    existing = set(txt.splitlines())
    new_links = []
    for a, rel, b in (r[:3] for r in relations):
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


def _evidence(e):
    """Indented lines under a relation in the source note: the verbatim quote and the context."""
    if not e:
        return ""
    out = f"  > \"{e['quote']}\"\n" if e.get("quote") else "  > (no verbatim evidence)\n"
    if e.get("context"):
        out += "  context: " + "; ".join(f"{k}: {v}" for k, v in e["context"].items()) + "\n"
    return out


def write_source_note(title, meta, ents, rels, ev=None):
    """Document note: metadata + list of entities as wikilinks."""
    SRC_NOTES.mkdir(parents=True, exist_ok=True)
    note = safe(title)
    path = SRC_NOTES / f"{note}.md"
    # frontmatter: only `url` is parsed back (kag.load_graph); notes written by older versions
    # use tags [zrodlo] and keys rodzaj/rok, which nothing in the code reads  # pl-ok: legacy format
    head = (f"---\ntags: [source]\nkind: \"{meta.get('kind', '')}\"\nyear: \"{meta.get('year', '')}\"\n"
            f"url: \"{meta.get('url', '')}\"\n---\n# {title}\n\n")
    body = f"{meta.get('authors', '')}\n\n" if meta.get("authors") else ""
    body += "## Entities\n" + "".join(f"- [[{safe(e['name'])}|{e['name']}]] ({e['type']})\n" for e in ents)
    if rels:
        body += "\n## Relations\n" + "".join(
            f"- [[{safe(a)}|{a}]] — {rel} → [[{safe(b)}|{b}]]\n" + _evidence((ev or {}).get((a, rel, b)))
            for a, rel, b in rels)
    if meta.get("url"):
        body += f"\n{meta['url']}\n"
    path.write_text(head + body, encoding="utf-8")
    return note


def process_file(md_path, meta, log):
    st = _state()
    key = str(md_path)
    if st.get(key):
        return 0
    title = meta.get("title") or md_path.stem
    if meta.get("kind") == "report" or re.match(r"(?i)(?:RAPORT|REPORT)\b", title):  # pl-ok
        log(f"Skipped (AI report, not evidence): {title[:70]}")
        return 0
    text = md_path.read_text(encoding="utf-8")
    log(f"Analysing: {title[:70]}…")
    try:
        ents, rels, ev = extract(text, title)
    except Exception as e:
        log(f"  (failed: {e})")
        return 0
    if not ents:
        log("  (no entities)")
        st[key] = True
        _save_state(st)
        return 0
    note = write_source_note(title, meta, ents, rels, ev)
    for e in ents:
        upsert_entity(e, note, [r for r in rels if e["name"] in (r[0], r[2])])
    log(f"  entities: {len(ents)}, relations: {len(rels)}")
    st[key] = True
    _save_state(st)
    return len(ents)


def build(sources, log, limit=None):
    """sources: list of (Path, meta). Processes only new files."""
    total, n = 0, 0
    for md_path, meta in sources:
        if limit and n >= limit:
            break
        added = process_file(md_path, meta, log)
        if added:
            n += 1
            total += added
    log(f"Done. New documents: {n}, entities: {total}. Notes in vault/graf and vault/zrodla.")  # pl-ok: vault folder names
    return {"documents": n, "entities": total}


def entity_names():
    return sorted(p.stem for p in NOTES.glob("*.md"))


def find_entities(question, limit=6):
    """Entities mentioned in the question (matched by name, ignoring diacritics and case)."""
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
        if k in qk:                       # the full name occurs in the question
            return True
        ws = k.split()
        if len(ws) > 1:                   # multi-word: match by stems
            return stem(k) in qs
        return len(k) > 4 and stem(k) in qwords   # single word: stem = whole word

    hits = [n for n in entity_names() if len(n) > 2 and matches(n)]
    hits.sort(key=len, reverse=True)
    out = []
    for h in hits:
        if not any(key(h) in key(o) for o in out):
            out.append(h)
    return out[:limit]


def neighbours(name, depth=1):
    """Entities linked from the given note (wikilinks in its Links section)."""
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
    """Graph context for a question: notes of the matched entities + their neighbours."""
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