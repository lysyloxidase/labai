"""Propozycje artykulow przegladowych z biblioteki LabAI.

Wybor tematow jest obliczalny, model tylko formuluje teze:
  1. spor nierozstrzygniety  - powtarzajace sie pary sprzecznych ustalen (z raportow),
  2. pomost miedzy obszarami - encje laczace dwie spolecznosci grafu,
  3. masa materialu          - ile prac biblioteka ma na ten temat,
  4. nasycenie               - ile przegladow z ostatnich lat juz istnieje (Europe PMC, PubMed).
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

VAULT = Path.home() / "labai" / "vault"
REPORTS, COMM = VAULT / "research", VAULT / "graf" / "_communities.json"
OUT = Path.home() / "labai" / "data" / "review_ideas.jsonl"
STOP = {"the", "two", "sources", "findings", "disagree", "whether", "while", "other", "one", "study",
        "studies", "reports", "suggests", "effect", "effects", "role", "and", "or", "in", "of", "on",
        "promotes", "suppresses", "enhances", "inhibits", "acts", "versus", "vs", "both", "than",
        "this", "that", "its", "their", "with", "for", "from", "are", "is", "as", "to", "by", "a", "an",
        "can", "may", "not", "it", "be", "which", "how", "cells", "cell", "specific", "same", "different"}


def _key_terms(text, n=6):
    """Rzeczowniki tresciowe: symbole genow i dluzsze slowa, bez slownictwa 'sporu'."""
    toks = re.findall(r"[A-Za-z][A-Za-z0-9/-]{2,}", text)
    out = []
    for t in toks:
        if re.fullmatch(r"[A-Z][A-Z0-9/-]{1,9}", t):      # SASP, GPX4, CDK4/6
            out.append(t)
        elif t.lower() not in STOP and len(t) > 4:
            out.append(t.lower())
    return [w for w, _ in Counter(out).most_common(n)]


def disputes(min_pairs=1):
    """Spory z raportow, zgrupowane po wspolnych terminach kluczowych."""
    pairs = []
    for f in sorted(REPORTS.glob("*.md")):
        t = f.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'^topic:\s*"?(.*?)"?\s*$', t[:600], re.M)
        topic = m.group(1) if m else f.stem
        for line in re.findall(r"^- \*\*\[\d+\] vs \[\d+\]\*\* — (.+)$", t, re.M):
            s = line.split(" _Possible")[0].strip()
            pairs.append({"topic": topic, "summary": s, "terms": _key_terms(s)})
    groups = {}
    for p in pairs:
        anchor = next((w for w in p["terms"] if re.fullmatch(r"[A-Z][A-Z0-9/-]{1,9}", w)), None) \
            or (p["terms"][0] if p["terms"] else "")
        if anchor:
            groups.setdefault(anchor, []).append(p)
    out = [{"anchor": k, "n_pairs": len(v), "summaries": [x["summary"] for x in v][:4],
            "topics": sorted({x["topic"] for x in v}),
            "terms": [w for w, _ in Counter(sum((x["terms"] for x in v), [])).most_common(8)]}
           for k, v in groups.items() if len(v) >= min_pairs]
    return sorted(out, key=lambda x: -x["n_pairs"])


def bridges(g, limit=8, min_docs=3, max_degree=80):
    """Encje laczace dwie spolecznosci grafu - haczyki na przeglad przekrojowy."""
    try:
        comms = json.loads(COMM.read_text(encoding="utf-8"))
    except Exception:
        return []
    member = {}
    for c in comms:
        for name in c.get("entities", []) or c.get("members", []):
            member.setdefault(name.lower(), c.get("name", str(c.get("id", ""))))
    N, E = g["nodes"], g["edges"]
    out = []
    for nid, node in N.items():
        if len(node.get("docs", [])) < min_docs:
            continue
        side = {member.get(N[v]["name"].lower()) for v in E.get(nid, {}) if N[v]["name"].lower() in member}
        side.discard(None)
        if len(side) >= 2:
            out.append({"entity": node["name"], "docs": len(node["docs"]),
                        "communities": sorted(side)[:3], "degree": len(E.get(nid, {}))})
    out.sort(key=lambda x: (-len(x["communities"]), -x["docs"]))
    return [o for o in out if o["degree"] <= max_degree][:limit]   # huby laczą wszystko: bez wartosci


def saturation(query, search_fns, years=3):
    """Ile przegladow z ostatnich lat juz istnieje na ten temat."""
    hits, seen = [], set()
    for fn in search_fns:
        try:
            for d in fn(f"{query} review") or []:
                ti = (d.get("title") or "").strip()
                yr = str(d.get("year", ""))
                if not ti or ti.lower() in seen:
                    continue
                seen.add(ti.lower())
                if re.search(r"\b(review|overview|perspectives?|advances in|state of the art)\b", ti, re.I) \
                        and (not yr.isdigit() or int(yr) >= time.localtime().tm_year - years):
                    hits.append({"title": ti[:160], "year": yr, "url": d.get("url", "")})
        except Exception:
            continue
    return hits


PROMPT = """You propose a review article a researcher could actually write, based on their own library.

EVIDENCE (from their library — do not invent anything beyond it):
{evidence}

Existing reviews found on this topic (last 3 years):
{saturation}

Write JSON only:
{{"title": "working title, concrete, max 18 words",
 "thesis": "ONE sentence stating what the review ARGUES - a position that could be wrong, not 'an overview of X'",
 "why_now": "one sentence: what unresolved disagreement or new connection makes this timely",
 "sections": ["4-6 section headings"],
 "gap": "one sentence: what the existing reviews above do NOT do, or empty if they already cover this"}}"""


def _llm_json(prompt, llm, log=print):
    """Zwraca dict albo None - i MOWI dlaczego (pusta odpowiedz, zly JSON, blad modelu)."""
    try:
        raw = llm(prompt)
    except Exception as e:
        log(f"    model: {type(e).__name__}: {str(e)[:120]}")
        return None
    if not (raw or "").strip():
        log("    model: pusta odpowiedz (za maly budzet tokenow albo tryb myslenia)")
        return None
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)          # JSON bywa owiniety tekstem/<think>
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        log(f"    model: odpowiedz nie jest JSON-em: {raw[:120]!r}")
        return None


def _dedup(papers):
    """Jedna praca = jeden wpis; Qdrant zwraca po kilka fragmentow tego samego dokumentu."""
    out, seen = [], set()
    for p in papers:
        k = re.sub(r"[^a-z0-9]", "", (p.get("title") or "").lower())[:70]
        if k and k not in seen:
            seen.add(k)
            out.append(p)
    return out


def _match_topic(topic, words):
    """Ile slow tematu pokrywa sie z terminami sporu/pomostu."""
    tw = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", topic or "")}
    return len(tw & {str(w).lower() for w in words})


def propose(disp, bridge, papers, sat, llm, topic=None):
    """Jedna propozycja: sygnaly obliczalne -> model formuluje teze."""
    ev = []
    if topic:
        ev.append(f"TOPIC THE RESEARCHER ASKED ABOUT: {topic}")
    if disp:
        ev.append(f"UNRESOLVED DISAGREEMENT ({disp['n_pairs']} independent contradictory pairs found "
                  f"across reports on: {', '.join(disp['topics'][:3])}):")
        ev += [f"  - {s}" for s in disp["summaries"]]
    if bridge:
        ev.append(f"BRIDGE: '{bridge['entity']}' appears in {bridge['docs']} papers and links these "
                  f"separate areas of the library: {', '.join(bridge['communities'])}")
    papers = _dedup(papers)
    if papers:
        ev.append("KEY PAPERS IN THE LIBRARY:")
        ev += [f"  - {p['title'][:110]} ({p.get('year', '')})" for p in papers[:8]]
    satx = "\n".join(f"  - {h['title']} ({h['year']})" for h in sat) or "  (none found)"
    d = _llm_json(PROMPT.format(evidence="\n".join(ev), saturation=satx), llm)
    if not d or not d.get("thesis"):
        return None
    return {"ts": time.strftime("%Y-%m-%d"), "title": str(d.get("title", ""))[:200],
            "thesis": str(d["thesis"])[:400], "why_now": str(d.get("why_now", ""))[:300],
            "sections": [str(s)[:120] for s in (d.get("sections") or [])][:6],
            "gap": str(d.get("gap", ""))[:300],
            "signals": {"dispute": disp["anchor"] if disp else None,
                        "n_pairs": disp["n_pairs"] if disp else 0,
                        "bridge": bridge["entity"] if bridge else None,
                        "library_papers": len(papers), "existing_reviews": len(sat)},
            "papers": [{"title": p["title"][:160], "url": p.get("url", "")} for p in papers[:8]],
            "existing_reviews": sat[:5]}


def save(ideas):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as f:
        for i in ideas:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")


def render(i, n=None):
    s, out = i["signals"], []
    out.append(f"{'' if n is None else str(n) + '. '}{i['title']}")
    out.append(f"   TEZA:      {i['thesis']}")
    out.append(f"   DLACZEGO:  {i['why_now']}")
    if i.get("gap"):
        out.append(f"   LUKA:      {i['gap']}")
    out.append("   SEKCJE:    " + " | ".join(i["sections"]))
    out.append(f"   SYGNAŁY:   spór: {s['dispute'] or '-'} ({s['n_pairs']} par) · pomost: {s['bridge'] or '-'}"
               f" · prac w bibliotece: {s['library_papers']} · istniejących przeglądów: {s['existing_reviews']}")
    for p in i["papers"][:4]:
        out.append(f"     - {p['title'][:100]}")
    for r in i.get("existing_reviews", [])[:3]:
        out.append(f"     (istnieje) {r['year']} {r['title'][:85]}")
    return "\n".join(out)


def run(n=5, log=print, min_pairs=2, llm=None, search=None, sat_fns=None, graph=None, topic=None):
    """Pelny przebieg: sygnaly -> propozycje. Zaleznosci wstrzykiwane (testy bez modelu)."""
    import sys
    sys.path.insert(0, str(Path.home() / "labai" / "app"))
    if llm is None or search is None or graph is None:
        import kag
        llm = llm or (lambda p: kag._llm(p, json_mode=True, num_predict=700, timeout=240))
        search = search or kag.search
        graph = graph or kag.load_graph()
    if sat_fns is None:
        import sci_search as ss
        sat_fns = [lambda q: ss.epmc_search(q, page_size=12), lambda q: ss.pubmed_search(q, page_size=12)]
    disp = [d for d in disputes(min_pairs=min_pairs)]
    log(f"Spory w bibliotece: {len(disp)} (po >= {min_pairs} pary)")
    br = bridges(graph)
    log(f"Pomosty między obszarami grafu: {len(br)}")
    if topic:
        # temat od uzytkownika zastepuje wymog sporu: to on nadaje kierunek
        disp = sorted((d for d in disputes(min_pairs=1)), key=lambda d: -_match_topic(topic, d["terms"]))
        disp = [d for d in disp if _match_topic(topic, d["terms"])] or [None]
        br = sorted(br, key=lambda b: -_match_topic(topic, [b["entity"]] + b["communities"]))
        log(f"Temat: {topic}\n  pasujacych sporow: {sum(1 for d in disp if d)}")
    elif not disp:
        log("Brak sporow o co najmniej dwoch parach - nie ma z czego budowac propozycji.")
        return []
    ideas, used_bridges = [], []
    angles = disp[:n] if not topic else (disp + [None] * n)[:n]
    for i, d in enumerate(angles):            # bez tematu: kazda propozycja opiera sie na sporze
        terms = set(w.lower() for w in (d["terms"] if d else []))
        b = next((x for x in br if x["entity"] not in used_bridges
                  and x["entity"].lower() not in terms), None)
        if not d and not b and ideas:
            break                              # brak nowego katu spojrzenia - lepiej mniej niz blizniaczo
        if b:
            used_bridges.append(b["entity"])
        # zapytanie: terminy sporu + encja pomostu z nazwami laczonych obszarow (kontekst!)
        query = topic if topic else " ".join(d["terms"][:4] + ([b["entity"]] if b else []))
        if topic and b:
            query = f"{topic} {b['entity']}"
        try:
            papers = [{"title": h["title"], "year": h.get("year", ""), "url": h.get("url", "")}
                      for h in (search(query, 10) or [])]
        except Exception as e:
            log(f"  (biblioteka: {type(e).__name__})")
            papers = []
        sat = saturation(query, sat_fns)
        log(f"[{i + 1}/{n}] {query[:60]} — prac: {len(papers)}, istniejących przeglądów: {len(sat)}")
        idea = propose(d, b, papers, sat, llm, topic=topic)
        if idea:
            ideas.append(idea)
        else:
            log("  (model nie zwrócił propozycji)")
    if ideas:
        save(ideas)
        log(f"Zapisano {len(ideas)} propozycji w data/review_ideas.jsonl")
    return ideas


if __name__ == "__main__":
    import sys
    cnt = next((int(a) for a in sys.argv[1:] if a.isdigit()), 5)
    tp = None
    if "--topic" in sys.argv:
        i = sys.argv.index("--topic")
        tp = " ".join(a for a in sys.argv[i + 1:] if not a.isdigit()) or None
    for k, idea in enumerate(run(n=cnt, topic=tp), 1):
        print("\n" + render(idea, k))
