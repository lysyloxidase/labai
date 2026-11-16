"""KAG-lite: Knowledge Augmented Generation na grafie i bibliotece LabAI.

Odpowiedz powstaje w pieciu krokach:
  1. plan                  typ pytania i do 3 podpytan (uproszczona forma logiczna KAG)
  2. linkowanie encji      pytanie -> encje grafu (n-gramy nazw + encje wskazane przez model)
  3. rozumowanie w grafie  sciezki miedzy encjami, wspolni sasiedzi, najwazniejsze relacje
  4. wyszukiwanie sterowane grafem
                           fragmenty z Qdrant; premia dla dokumentow, z ktorych pochodza
                           fakty grafu (wzajemny indeks graf <-> tekst przez sekcje Sources)
  5. odpowiedz             graf jako mapa polaczen, fragmenty jako dowody [n]

Modul jest niezalezny od czatu i niczego w nim nie zmienia.
Test:  python app/kag.py "what connects ferroptosis and PARP inhibitor resistance?"
"""
import heapq
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import ollama

OLLAMA = os.environ.get("LABAI_OLLAMA", "http://localhost:11434")
MODEL = os.environ.get("LABAI_MODEL", "qwen35-rag")
EMBED = os.environ.get("LABAI_EMBED", "qwen3-embedding:0.6b")
QDRANT_HOST = os.environ.get("LABAI_QDRANT", "localhost")
QDRANT_PORT = int(os.environ.get("LABAI_QDRANT_PORT", "6333"))
COLLECTION = os.environ.get("LABAI_COLLECTION", "labai_docs")
VAULT = Path(os.environ.get("LABAI_VAULT", Path.home() / "labai" / "vault"))
NOTES = VAULT / "graf"
SOURCES = VAULT / "zrodla"

LINK = re.compile(r"\[\[([^\]|#]+)(?:[#|][^\]]*)?\]\]")
GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta",
         "η": "eta", "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu",
         "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau",
         "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega"}
# encje zbyt ogolne, by laczyc przez nie mechanizmy (nie sa wezlami posrednimi sciezek)
GENERIC = {"cancer", "cancers", "tumor", "tumors", "tumour", "tumours", "disease", "diseases",
           "cell", "cells", "cancercells", "tumorcells", "patient", "patients", "therapy",
           "therapies", "treatment", "treatments", "mice", "mouse", "human", "humans",
           "protein", "proteins", "gene", "genes", "expression", "ai", "model", "models",
           "study", "studies", "risk", "drug", "drugs", "cancertherapy", "cancertreatment",
           "resistance", "drugresistance", "therapyresistance", "treatmentresistance",
           "sensitivity", "response", "responses", "pathway", "pathways", "signaling",
           "signalling", "regulation", "activation", "inhibition", "inhibitor", "inhibitors",
           "death", "celldeath", "survival", "progression", "growth", "proliferation",
           "efficacy", "outcome", "outcomes", "prognosis"}
# pojedyncze slowa pytania, ktorych nie traktujemy jako nazw encji
STOP = {"the", "and", "for", "with", "what", "which", "how", "why", "does", "are", "was",
        "that", "this", "from", "into", "role", "roles", "link", "links", "linked", "connect",
        "connects", "connected", "between", "cause", "causes", "effect", "effects",
        "mechanism", "mechanisms", "library", "papers", "paper", "about", "their", "there",
        "these", "those", "can", "could", "would", "should", "may", "via", "through", "its",
        "not", "any", "all", "more", "less", "than", "when", "where", "who", "whom", "explain"}
TYPES = {"connection", "mechanism", "comparison", "fact", "open"}


# ---------------------------------------------------------------- normalizacja nazw

def _tok(s):
    s = "".join(GREEK.get(ch, ch) for ch in (s or "").lower())
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", s))


def _compact(s):
    return _tok(s).replace(" ", "")


# Znaki relacji. Kolejnosc ma znaczenie: "deubiquitinates" zawiera "ubiquitinat",
# "inactivates" zawiera "activat", "contributes to resistance" ma byc minusem.
SIGN_RULES = [("deubiquitinat", 1), ("positively", 1), ("negatively", -1), ("confers resistance", -1),
              ("against", -1), ("protects from", -1), ("treat", -1), ("inactivat", -1),
              ("ubiquitinat", -1), ("destabiliz", -1), ("inhibit", -1), ("suppress", -1),
              ("repress", -1), ("decreas", -1), ("downregulat", -1), ("down-regulat", -1),
              ("block", -1), ("prevent", -1), ("reduc", -1), ("attenuat", -1), ("antagoni", -1),
              ("degrad", -1), ("impair", -1), ("abrogat", -1), ("diminish", -1), ("counteract", -1),
              ("alleviat", -1), ("ameliorat", -1), ("mitigat", -1), ("abolish", -1), ("lower", -1),
              ("limit", -1), ("restrain", -1), ("resist", -1), ("silenc", -1), ("deplet", -1),
              ("protect", 1), ("induc", 1), ("promot", 1), ("activat", 1), ("increas", 1),
              ("upregulat", 1), ("up-regulat", 1), ("enhanc", 1), ("stabiliz", 1), ("stabilis", 1),
              ("driv", 1), ("trigger", 1), ("caus", 1), ("facilitat", 1), ("potentiat", 1),
              ("elevat", 1), ("boost", 1), ("augment", 1), ("sensitiz", 1), ("accelerat", 1),
              ("amplif", 1), ("stimulat", 1), ("mediat", 1), ("contribut", 1), ("required for", 1),
              ("essential", 1), ("support", 1), ("maintain", 1), ("lead", 1), ("result", 1)]
# czasowniki bez kierunku: znak przy nich nie ma sensu (TME nie jest wielkoscia do zwiekszenia)
NO_DIR = ("shape", "reshap", "remodel", "encompass", "includ", "compris", "contain", "consist",
          "part of", "type of", "kind of", "form of", "subtype", "characteriz", "defin", "mark",
          "biomarker", "indicat", "linked", "associat", "correlat", "relat", "modulat", "regulat",
          "affect", "influenc", "interact", "bind", "target", "express", "detect", "measur",
          "involv", "implicat", "compar")


def lex_sign(phrase):
    low = (phrase or "").lower()
    return next((s for pat, s in SIGN_RULES if pat in low), 0)


def fix_sign(phrase, s):
    """Korekta znaku podanego przez model: jednoznaczny czasownik wygrywa ('treats' zawsze -),
    czasownik bez kierunku ('shapes', 'encompasses') zdejmuje znak. Zwraca +1, -1 albo None."""
    lx = lex_sign(phrase)
    if lx:
        return lx
    low = (phrase or "").lower()
    if any(w in low for w in NO_DIR):
        return None
    return s


def edge_sign(g, u, v):
    """Znak relacji u -> v: jawny z ekstrakcji, a dla starych etykiet - ze slownika."""
    s = g["sign"].get((u, v))
    return s if s is not None else lex_sign(g["edges"].get(u, {}).get(v, ""))


def _family(k):
    """Wspolny klucz wariantow jednej encji: inhibitor/inhibitors/inhibition, liczba mnoga.
    Krotkich nazw (RAS, ROS, AKT) nie ruszamy, zeby nie skleic roznych bytow."""
    k = re.sub(r"(inhibition|inhibitors)$", "inhibitor", k)
    if len(k) >= 5 and k.endswith("s") and not k.endswith("ss"):
        k = k[:-1]
    return k


# ---------------------------------------------------------------- graf

_G = {"t": 0.0, "data": None}


def load_graph(max_age=600):
    """Wczytuje notatki encji z vault/graf. Wynik trzymany w pamieci przez max_age sekund."""
    if _G["data"] is not None and time.time() - _G["t"] < max_age:
        return _G["data"]
    nodes, raw = {}, {}
    head2id, compact = {}, defaultdict(list)
    for f in sorted(NOTES.glob("*.md")):
        if f.name.startswith("_"):
            continue
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        sid = f.stem
        m = re.search(r"^# (.+)$", t, re.M)
        name = m.group(1).strip() if m else sid
        ty = re.search(r'^type:\s*"?([^"\n]+)"?\s*$', t, re.M)
        d = re.search(r"^\*[^*\n]+\*\s*[—–-]\s*(.+)$", t, re.M)
        s = re.search(r"^sources:\s*(\d+)", t, re.M)
        nodes[sid] = {"name": name, "type": ty.group(1).strip() if ty else "",
                      "desc": d.group(1).strip()[:220] if d else "",
                      "nsrc": int(s.group(1)) if s else 1, "docs": []}
        raw[sid] = t
        head2id[name.lower()] = sid
        for key in {_compact(name), _compact(sid)}:
            if key and sid not in compact[key]:
                compact[key].append(sid)

    # Wyrownanie wiedzy (KAG "knowledge alignment"): warianty tej samej encji zapisane
    # w grafie osobno (PARP inhibitor / inhibitors / inhibition / PARPi) lacza sie na czas
    # rozumowania w jeden wezel. Notatki w vault zostaja bez zmian.
    fam = defaultdict(list)
    for sid, nd in nodes.items():
        fam[_family(_compact(nd["name"]))].append(sid)
    for k in [k for k in fam if k.endswith("i") and 4 <= len(k) <= 8]:
        if k in fam and (k[:-1] + "inhibitor") in fam:      # skrot typu PARPi
            fam[k[:-1] + "inhibitor"] += fam.pop(k)
    canon = {}
    for members in fam.values():
        if len(members) > 1:
            head = max(members, key=lambda s: (nodes[s]["nsrc"], len(raw[s])))
            for s in members:
                canon[s] = head
            nodes[head]["aliases"] = sorted(nodes[s]["name"] for s in members if s != head)
    for key in list(compact):
        compact[key] = list(dict.fromkeys(canon.get(s, s) for s in compact[key]))

    def resolve(x):
        x = x.strip()
        if x in nodes:
            sid = x
        elif x.lower() in head2id:
            sid = head2id[x.lower()]
        else:
            ids = compact.get(_compact(x))
            sid = ids[0] if ids else None
        return canon.get(sid, sid) if sid else None

    edges = defaultdict(dict)       # edges[u][v] = etykieta relacji "u <etykieta> v"

    sign = {}                       # (u, v) -> +1 / -1, gdy ekstrakcja zapisala znak efektu

    def add(u, v, lab, s=None):
        if not u or not v or u == v:
            return
        if s is not None:           # relacja ze znakiem wygrywa z dawnymi etykietami bez znaku
            sign[(u, v)] = s
            edges[u][v] = lab
        elif (u, v) not in sign and (lab or v not in edges[u]):
            edges[u][v] = lab or edges[u].get(v, "")
        edges[v].setdefault(u, "")

    # Formaty z graph.py:  "- rel → [[B|B]]"  = wlasciciel notatki <rel> B
    #                      "- [[A|A]] → rel"  = A <rel> wlasciciel notatki
    #                      "- [[A]] — rel → [[B]]" = A <rel> B
    for sid, t in raw.items():
        lb = re.search(r"## Links\n(.*?)(?=\n## |\Z)", t, re.S)
        if lb:
            for ln in lb.group(1).splitlines():
                targets = LINK.findall(ln)
                if not targets:
                    continue
                body = re.sub(r"^\s*-\s*", "", ln.strip())
                mk = re.search(r"\((\+|−|-)\)", body)
                s = (1 if mk.group(1) == "+" else -1) if mk else None
                body = re.sub(r"\s*\((?:\+|−|-)\)", "", body)
                lab = re.sub(r"[→←—–>:()\[\]*•]+", " ", LINK.sub(" ", body))
                lab = " ".join(lab.split())[:80]
                if s is not None:
                    s = fix_sign(lab, s)
                own = canon.get(sid, sid)
                if len(targets) >= 2:
                    add(resolve(targets[0]), resolve(targets[1]), lab, s)
                elif body.startswith("[["):
                    add(resolve(targets[0]), own, lab, s)
                else:
                    add(own, resolve(targets[0]), lab, s)
        sb = re.search(r"## Sources\n(.*?)(?=\n## |\Z)", t, re.S)
        if sb:
            nodes[sid]["docs"] = [x.strip() for x in LINK.findall(sb.group(1))][:300]

    for s, head in canon.items():
        if s != head:
            nodes[head]["docs"] = list(dict.fromkeys(nodes[head]["docs"] + nodes[s]["docs"]))[:300]
            nodes[head]["nsrc"] += nodes[s]["nsrc"]

    srcurl = {}                     # notatka zrodlowa -> url/DOI dokumentu (wzajemny indeks)
    for f in SOURCES.glob("*.md"):
        try:
            head = f.read_text(encoding="utf-8", errors="replace")[:1500]
        except OSError:
            continue
        m = re.search(r'^url:\s*"?([^"\n]*)"?\s*$', head, re.M)
        if m and m.group(1).strip():
            srcurl[_compact(f.stem)] = m.group(1).strip()

    deg = {u: len(vs) for u, vs in edges.items()}
    generic = {sid for sid, n in nodes.items() if _compact(n["name"]) in GENERIC}
    data = {"nodes": nodes, "edges": edges, "deg": deg, "compact": compact,
            "generic": generic, "n_edges": sum(deg.values()) // 2, "srcurl": srcurl,
            "sign": sign}
    _G.update(t=time.time(), data=data)
    return data


def _lookup(g, gram):
    for cand in (gram, gram[:-1] if gram.endswith("s") else None, gram + "s"):
        if cand and cand in g["compact"]:
            ids = g["compact"][cand]
            return max(ids, key=lambda s: (g["nodes"][s]["nsrc"], g["deg"].get(s, 0)))
    return None


def link_entities(g, question, extra=(), limit=6):
    """Encje grafu wymienione w pytaniu: najdluzsze n-gramy najpierw, bez nakladania sie."""
    toks = _tok(question).split()
    used = [False] * len(toks)
    found, spans = [], []
    for n in range(min(6, len(toks)), 0, -1):
        for i in range(len(toks) - n + 1):
            if any(used[i:i + n]):
                continue
            gram = "".join(toks[i:i + n])
            if len(gram) < 3 or gram.isdigit() or gram in GENERIC:
                continue
            if n == 1 and gram in STOP:
                continue
            sid = _lookup(g, gram)
            if sid:
                found.append(sid)
                spans.append((i, n))
                for j in range(i, i + n):
                    used[j] = True
    # "ferroptosis resistance" -> takze "ferroptosis": dluzsza nazwa jest precyzyjna,
    # ale wezel ogolniejszy ma zwykle wielokrotnie wiecej polaczen
    for i, n in spans:
        for m in range(n - 1, 0, -1):
            for k in range(i, i + n - m + 1):
                gram = "".join(toks[k:k + m])
                if len(gram) < 3 or gram in GENERIC or (m == 1 and gram in STOP):
                    continue
                sid = _lookup(g, gram)
                if sid and sid not in found:
                    found.append(sid)
    for name in extra:                      # encje, ktore model wskazal w planie
        key = _compact(name)
        if len(key) >= 3 and key not in GENERIC:
            sid = _lookup(g, key)
            if sid:
                found.append(sid)
    out = []
    for sid in found:
        if sid not in out and sid not in g["generic"]:
            out.append(sid)
    return out[:limit]


def triple(g, u, v):
    """Relacja miedzy u i v w kierunku, w ktorym zostala zapisana."""
    e = g["edges"]
    if e.get(u, {}).get(v):
        return (u, e[u][v], v)
    if e.get(v, {}).get(u):
        return (v, e[v][u], u)
    return (u, "related to", v)


def _dijkstra(g, a, b, max_hops, banned_nodes, banned_edges):
    """Najtansza sciezka a->b. Wejscie do wezla posredniego kosztuje 1 + 0.7*ln(1+stopien),
    wiec sciezki przez wezly-huby (np. 'apoptosis') przegrywaja z konkretnymi ogniwami."""
    E, deg = g["edges"], g["deg"]
    best = {a: 0.0}
    heap = [(0.0, 0, a, (a,))]
    while heap:
        d, hops, u, path = heapq.heappop(heap)
        if u == b:
            return list(path), d
        if hops >= max_hops or d > best.get(u, 1e9) + 1e-9:
            continue
        for v in E.get(u, {}):
            if v in path or v in banned_nodes or (u, v) in banned_edges or (v, u) in banned_edges:
                continue
            if v != b and v in g["generic"]:
                continue
            nd = d + (1.0 if v == b else 1.0 + 0.7 * math.log1p(deg.get(v, 1)))
            if nd < best.get(v, 1e9):
                best[v] = nd
                heapq.heappush(heap, (nd, hops + 1, v, path + (v,)))
    return None, None


def k_paths(g, a, b, max_hops=4, k=2, slack=1.4):
    """Do k roznych sciezek; kolejne omijaja wezly posrednie (i krawedz bezposrednia) poprzednich
    i sa przyjmowane tylko, gdy kosztuja najwyzej slack x tyle co najlepsza - objazdy przez
    ogolne wezly (np. apoptosis) odpadaja."""
    out, bn, be, best = [], set(), set(), None
    for _ in range(k):
        p, cost = _dijkstra(g, a, b, max_hops, bn, be)
        if not p or (best is not None and cost > best * slack):
            break
        best = cost if best is None else best
        out.append(p)
        if len(p) == 2:
            be.add((a, b))
        bn.update(p[1:-1])
    return out


def common_neighbors(g, ids, limit=8):
    """Wezly polaczone bezposrednio z co najmniej dwiema encjami pytania - kandydaci na ogniwo."""
    if len(ids) < 2:
        return []
    hit = defaultdict(set)
    for x in ids:
        for v in g["edges"].get(x, {}):
            if v not in ids and v not in g["generic"]:
                hit[v].add(x)
    N = g["nodes"]
    ranked = sorted(((v, sorted(s)) for v, s in hit.items() if len(s) >= 2),
                    key=lambda vs: (-len(vs[1]), -N[vs[0]]["nsrc"], g["deg"].get(vs[0], 0)))
    return ranked[:limit]


def _stems(text):
    return {w[:6] for w in _tok(text).split() if len(w) >= 5 and w not in STOP}


GENERIC_STEMS = {w[:6] for w in GENERIC if len(w) >= 5}


def neighborhood(g, x, limit=6, qstems=frozenset()):
    """Sasiedzi encji: najpierw ci, ktorych relacja, nazwa lub opis pasuja do pytania
    ("which deubiquitinases..." -> relacje "deubiquitinates", "stabilizes"), potem
    najczesciej opisywani. Przy limit=0 zwraca tylko pasujacych."""
    N = g["nodes"]
    vs = [v for v in g["edges"].get(x, {}) if v not in g["generic"]]

    w = qstems if isinstance(qstems, dict) else {s: 1.0 for s in qstems}
    hits = {}
    for v in vs:
        _, lab, _ = triple(g, x, v)
        hits[v] = (set(w) & _stems(f"{lab} {N[v]['name']} {N[v]['desc']} {N[v]['type']}")
                   if w else set())
    freq = defaultdict(int)
    for st in hits.values():
        for s in st:
            freq[s] += 1
    sc = {v: sum(w[s] / freq[s] for s in hits[v]) for v in vs}
    hit = sorted((v for v in vs if sc[v] > 0), key=lambda v: (-sc[v], -N[v]["nsrc"]))[:15]
    rest = sorted((v for v in vs if sc[v] == 0), key=lambda v: (-N[v]["nsrc"], g["deg"].get(v, 0)))
    return hit + rest[:max(0, limit - len(hit))]


def _contains(longer, shorter):
    """Czy sciezka shorter jest spojnym fragmentem longer (w dowolnym kierunku)."""
    n, m = len(longer), len(shorter)
    if m >= n:
        return False
    return any(longer[i:i + m] == seq for seq in (shorter, shorter[::-1]) for i in range(n - m + 1))


def graph_reasoning(g, ids, qstems=frozenset()):
    paths, rels = [], []
    if len(ids) >= 2:
        pairs = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))][:6]
        seen = set()
        for a, b in pairs:
            for p in k_paths(g, a, b):
                key = tuple(p)
                if key not in seen and tuple(reversed(p)) not in seen:
                    seen.add(key)
                    paths.append(p)
        paths = [p for p in paths if not any(q is not p and _contains(q, p) for q in paths)]
        paths.sort(key=len)
        paths = paths[:6]
    shared = common_neighbors(g, ids)
    per = 5 if len(ids) > 2 else 8
    for x in ids:
        for v in neighborhood(g, x, per, qstems):
            rels.append(triple(g, x, v))
    for p in paths:
        for u, v in zip(p, p[1:]):
            rels.append(triple(g, u, v))
    uniq, seen = [], set()
    for t in rels:
        if (t[0], t[2]) not in seen:
            seen.add((t[0], t[2]))
            uniq.append(t)
    return paths, shared, uniq[:40]


def provenance(g, ids, paths, rels):
    """Dokumenty, z ktorych pochodza fakty grafu (wzajemny indeks graf <-> tekst)."""
    N = g["nodes"]
    docs = []
    for u, _, v in rels:
        both = set(N[u]["docs"]) & set(N[v]["docs"])
        if not both:        # np. OTUD3 -> SLC7A11: relacja pochodzi z pracy o wezszej encji
            both = set(min((N[u]["docs"], N[v]["docs"]), key=len)[:3])
        docs += sorted(both)
    for p in paths:
        for x in p:
            docs += N[x]["docs"][:4]
    for x in ids:
        docs += N[x]["docs"][:6]
    out = []
    for d in docs:
        if d not in out:
            out.append(d)
    return out[:150]


def provenance_urls(g, names):
    out = []
    for nm in names:
        u = g["srcurl"].get(_compact(nm))
        if u and u not in out:
            out.append(u)
    return out


def _nurl(u):
    u = (u or "").strip().lower()
    return re.sub(r"^https?://(dx\.)?doi\.org/", "doi:", u).rstrip("/")


def render_path(g, p):
    N = g["nodes"]
    s = N[p[0]]["name"]
    for u, v in zip(p, p[1:]):
        a, lab, _ = triple(g, u, v)
        lab = lab or "related to"
        s += (f" —[{lab}]→ " if a == u else f" ←[{lab}]— ") + N[v]["name"]
    return s


def render_graph(g, ids, paths, shared, rels, clusters="", cand=()):
    N = g["nodes"]
    if not ids:
        return "(no entity from the question was found in the knowledge graph)"
    lines = ["Entities in the question: " + "; ".join(
        f"{N[x]['name']} ({N[x]['type'] or 'entity'}, {N[x]['nsrc']} paper(s))" for x in ids)]
    if cand:
        strong = [f"{N[v]['name']} ({rel})" for v, rel, m in cand if m]
        other = [f"{N[v]['name']} ({rel})" for v, rel, m in cand if not m]
        if strong:
            lines.append("Graph entities matching the class asked about: " + "; ".join(strong[:12]))
            if other:
                lines.append("Other graph entities linked to the question (NOT of that class): "
                             + "; ".join(other[:8]))
        else:
            lines.append("Graph entities relevant to the question: " + "; ".join(other[:15]))
    if paths:
        lines.append("Paths between them:")
        lines += [f"  P{i}: {render_path(g, p)}" for i, p in enumerate(paths, 1)]
    if shared:
        lines.append("Shared neighbours (each is linked to several question entities):")
        for v, srcs in shared:
            desc = f" — {N[v]['desc'][:110]}" if N[v]["desc"] else ""
            lines.append(f"  - {N[v]['name']}: linked to {', '.join(N[s]['name'] for s in srcs)}{desc}")
    if rels:
        lines.append("Direct relations:")
        lines += [f"  - {N[u]['name']} —[{lab or 'related to'}]→ {N[v]['name']}" for u, lab, v in rels]
    if clusters:
        lines.append("Topic clusters: " + clusters)
    return "\n".join(lines)[:4500]


# ---------------------------------------------------------------- model

def _llm(prompt, json_mode=False, num_predict=900, timeout=240, temperature=0.2, think=False):
    c = ollama.Client(host=OLLAMA, timeout=timeout)
    r = c.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], think=think,
               format="json" if json_mode else None,
               options={"temperature": temperature, "num_predict": num_predict})
    return r.message.content


PLAN = """You plan how to answer a biomedical question using a knowledge graph and a library of papers.
Question: {q}

Return JSON only:
{{"type": "connection" | "mechanism" | "comparison" | "fact" | "open",
 "entities": ["key biomedical entities named or clearly implied by the question, canonical names, max 5"],
 "subquestions": ["1-3 short self-contained search questions that together answer it"]}}

Types: connection = how two or more things are linked; mechanism = how or why something happens;
comparison = differences between things; fact = one specific fact; open = anything else.

Example from an unrelated field (do NOT reuse its entities):
"what links vitamin D deficiency to bone fractures in older adults?" ->
{{"type": "connection", "entities": ["vitamin D", "calcium absorption", "osteoporosis"],
 "subquestions": ["How does vitamin D deficiency affect calcium absorption?",
                  "How does impaired calcium absorption lead to osteoporosis?",
                  "Does vitamin D supplementation reduce fracture risk?"]}}
Use only entities that belong to the question above."""


def make_plan(question, log):
    try:
        d = json.loads(_llm(PLAN.format(q=question), json_mode=True, num_predict=350,
                            timeout=90, temperature=0.1))
        ty = str(d.get("type", "open")).lower().strip()
        ents = [str(x).strip() for x in (d.get("entities") or []) if str(x).strip()][:5]
        subs = [str(x).strip() for x in (d.get("subquestions") or []) if len(str(x)) > 8][:3]
        return {"type": ty if ty in TYPES else "open", "entities": ents, "subquestions": subs}
    except Exception as e:
        log(f"  (planner failed: {type(e).__name__} — continuing with plain retrieval)")
        return {"type": "open", "entities": [], "subquestions": []}


# ---------------------------------------------------------------- Qdrant

_Q = {}


def _qdrant():
    if "c" not in _Q:
        from qdrant_client import QdrantClient
        c = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30)
        vec = c.get_collection(COLLECTION).config.params.vectors
        if isinstance(vec, dict):           # wektory nazwane (np. tryb hybrydowy LlamaIndex)
            name = "text-dense" if "text-dense" in vec else next(iter(vec))
            size = vec[name].size
        else:
            name, size = None, vec.size
        _Q.update(c=c, name=name, size=size)
    return _Q["c"], _Q["name"], _Q["size"]


_EMB = {}


def _embed(text):
    if text not in _EMB:
        r = ollama.Client(host=OLLAMA, timeout=60).embed(model=EMBED, input=text)
        _EMB[text] = list(r["embeddings"][0])
    return _EMB[text]


def _is_report(pl):
    """Raporty LabAI to synteza tego samego modelu - nie moga byc dowodem (cytat w kolko)."""
    title = str(pl.get("title") or pl.get("file_name") or "")
    kind = str(pl.get("kind") or "").lower()
    return title.upper().startswith("RAPORT") or "raport" in kind or "report" in kind


def search(query, limit=25, urls=None):
    """Wyszukiwanie gestym wektorem; z urls - tylko wsrod dokumentow o tych DOI/URL."""
    c, name, size = _qdrant()
    v = _embed(query)
    if size and len(v) != size:
        raise RuntimeError(f"embedding '{EMBED}' gives {len(v)} dims, collection expects {size}; "
                           "set LABAI_EMBED to the model used by labai_service.py")
    flt = None
    if urls:
        from qdrant_client.models import FieldCondition, Filter, MatchAny
        flt = Filter(must=[FieldCondition(key="url", match=MatchAny(any=list(urls)[:300]))])
    try:
        pts = c.query_points(COLLECTION, query=v, using=name, query_filter=flt,
                             limit=limit + 8, with_payload=True).points
    except AttributeError:                  # starsze qdrant-client
        pts = c.search(COLLECTION, query_vector=(name, v) if name else v, query_filter=flt,
                       limit=limit + 8, with_payload=True)
    out = []
    for p in pts:
        pl = p.payload or {}
        if _is_report(pl):
            continue
        text = ""
        if pl.get("_node_content"):
            try:
                text = json.loads(pl["_node_content"]).get("text", "")
            except Exception:
                text = ""
        text = text or pl.get("text") or pl.get("document") or ""
        if not text.strip():
            continue
        dense = text.replace(" ", "")
        if text.count("<br>") > 4 or sum(ch.isalpha() for ch in dense) < 0.6 * max(1, len(dense)):
            continue        # fragment z tabeli/rysunku - bez wartosci dowodowej
        out.append({"score": float(p.score or 0.0), "text": text,
                    "title": str(pl.get("title") or pl.get("file_name") or ""),
                    "authors": str(pl.get("authors") or ""), "year": str(pl.get("year") or ""),
                    "journal": str(pl.get("journal") or ""), "url": str(pl.get("url") or ""),
                    "file": str(pl.get("file_name") or "")})
        if len(out) >= limit:
            break
    return out


def gather_passages(queries, prov, urls, log, graph_queries=(), per_query=25, keep=10,
                    max_per_doc=2, boost=0.08):
    """Wyszukiwanie sterowane grafem (wzajemny indeks):
    - zwykle zapytania; fragmenty z dokumentow stojacych za faktami grafu dostaja premie,
    - dodatkowo zapytania zawezone filtrem do tych dokumentow (po DOI/URL z notatek zrodlowych),
      zeby trafily do puli nawet wtedy, gdy zwykle wyszukiwanie ich nie wylowi."""
    urlset = {_nurl(u) for u in urls}
    provn = [p for p in (_compact(x)[:45] for x in prov) if len(p) >= 15]
    pool = {}

    def consider(h, forced=False):
        tn = _compact(h["title"])
        linked = (forced or (bool(h["url"]) and _nurl(h["url"]) in urlset)
                  or (bool(tn) and any(tn.startswith(p) or p in tn for p in provn)))
        key = (tn[:60], _compact(h["text"][:150]))
        s = h["score"] + (boost if linked else 0.0)
        if key not in pool or s > pool[key]["s"]:
            pool[key] = dict(h, s=s, linked=linked)

    for q in queries:
        try:
            for h in search(q, per_query):
                consider(h)
        except Exception as e:
            log(f"  (search failed for '{q[:50]}': {e})")
    if urls:
        for q in graph_queries:
            try:
                for h in search(q, 8, urls=urls):
                    consider(h, forced=True)
            except Exception as e:
                log(f"  (graph-backed search failed: {e})")
    # Premia i gwarantowane miejsce tylko dla fragmentow z dokumentow grafu, ktore sa mniej
    # wiecej tak trafne jak reszta. Zapytanie zawezone do ~20 prac zawsze zwraca "najlepsze
    # z nich", nawet slabe - bez progu graf wciagalby do odpowiedzi prace z boku tematu.
    raw = sorted((h["score"] for h in pool.values()), reverse=True)
    floor = raw[min(len(raw), keep) - 1] - 0.03 if raw else 0.0
    for h in pool.values():
        if h["linked"] and h["score"] < floor:
            h["s"], h["linked"] = h["score"], False
    ranked = sorted(pool.values(), key=lambda h: -h["s"])
    out, per = [], defaultdict(int)
    for h in ranked:
        dk = _compact(h["title"])[:60] or h["file"]
        if per[dk] >= max_per_doc:
            continue
        per[dk] += 1
        out.append(h)
        if len(out) >= keep:
            break
    if sum(1 for h in out if h["linked"]) < 3:  # zawsze kilka fragmentow z dokumentow grafu
        for h in ranked:
            if h["linked"] and h not in out:
                out.append(h)
                if sum(1 for x in out if x["linked"]) >= 3:
                    break
    return out


# ---------------------------------------------------------------- odpowiedz

ANSWER = """You answer a biomedical research question for a scientist, using two kinds of evidence from their own library.

QUESTION: {q}

KNOWLEDGE GRAPH (relations extracted earlier from the library; a map of how things connect — use it to structure the answer, but it is NOT proof):
{graph}

PASSAGES (the evidence; cite them as [n]):
{passages}

Rules:
- Start with a direct answer in 2-3 sentences, already citing passages [n].
- Then explain the connecting mechanism step by step, following the graph paths wherever the passages support them.
- Every factual sentence, including the opening ones, must cite at least one passage [n]. If a link appears only in the graph and no passage supports it, say so explicitly: "(graph only, not confirmed in the passages)".
- Never invent numbers, genes, drugs or effects that are not in the passages.
- If passages disagree, say so and cite both sides.
- If the question asks which or what kinds of things, list every candidate of the class asked about found in the passages or in the graph, marking those found only in the graph as "(graph only)". Never list entities marked "NOT of that class" as members of the class.
- Never say the library lacks something that appears in the KNOWLEDGE GRAPH section; say it appears in the graph but not in the passages.
- Cite each passage in its own brackets, e.g. [3][6], never [3, 6].
- Finish with one sentence on what the library does NOT answer about this specific question.
Write in English, plain prose, no headings, at most 350 words."""


def anchor_passages(g, targets, ids, have, log):
    """Po jednym fragmencie z wlasnych prac kazdego ogniwa grafu (lactate, OTUD3...), i tylko
    takim, ktory wymienia to ogniwo - zeby odpowiedz mogla je cytowac zamiast pisac 'graph only'
    albo twierdzic, ze biblioteka o nim milczy."""
    N = g["nodes"]
    seen = {_compact(h["title"])[:60] for h in have}
    focus = " ".join(N[x]["name"] for x in ids[:2])
    out, got = [], []
    for t in targets:
        urls = provenance_urls(g, N[t]["docs"][:12])
        if not urls:
            continue
        try:
            hits = search(f"{N[t]['name']} {focus}", 4, urls=urls)
        except Exception as e:
            log(f"  (evidence search failed for {N[t]['name']}: {type(e).__name__})")
            continue
        for h in hits:
            k = _compact(h["title"])[:60]
            if k not in seen and N[t]["name"].lower() in (h["text"] + " " + h["title"]).lower():
                seen.add(k)
                out.append(dict(h, s=h["score"], linked=True))
                got.append(N[t]["name"])
                break
    if got:
        log("  evidence for graph links: " + ", ".join(got))
    return out


GAP = re.compile(r"\b(?:does|do) not (?:address|answer|cover|provide|mention|discuss|describe|explain)"
                 r"|\bnot addressed\b", re.I)


def guard_gaps(text, known):
    """Zdanie 'biblioteka nie mowi o X' sprawdzane z grafem: gdy X jest ogniwem grafu
    zwiazanym z pytaniem, dopisujemy ⚠ - biblioteka X zna, tylko fragmenty go nie objely."""
    parts = re.split(r"(?<=[.!?])(\s+)", text)
    cited = " ".join(s.lower() for s in parts if re.search(r"\[\d+\]", s))
    pat = lambda k: r"(?<![\w-])" + re.escape(k.lower()) + r"(?![\w-])"
    for i, s in enumerate(parts):
        if not GAP.search(s) or "⚠" in s:
            continue
        low = s.lower()
        # "non-SLC7A11 pathways" w odpowiedzi o SLC7A11 to nie luka - SLC7A11 jest omowiony z cytatami
        hit = [k for k in known if len(k) >= 4 and re.search(pat(k), low)
               and not re.search(pat(k), cited)]
        if hit:
            s2 = s.rstrip()
            m = re.search(r"[.!?]$", s2)
            note = f" ⚠ (the knowledge graph does contain: {', '.join(hit[:3])})"
            parts[i] = (s2[:m.start()] + note + s2[m.start():]) if m else s2 + note
    return "".join(parts)


GENE = re.compile(r"(?<![\w-])([A-Z][A-Z0-9]{1,6}-?[0-9][A-Z0-9]*)(?!\w)")


def _gene_family(tok):
    lead = re.match(r"[A-Z]+", tok).group(0)
    return lead[:3] if len(lead) >= 3 else ""


def check_gene_citations(text, docs):
    """Straznik bez modelu: zdanie wymienia gen X, a cytowana praca X nie zna, za to zna jego
    'rodzenstwo' (OTUD1 vs OTUB1, SLC1A1 vs SLC7A11) - cytat jest prawie na pewno pomylony."""
    parts = re.split(r"(?<=[.!?])(\s+)", text)
    flagged = 0
    for i, s in enumerate(parts):
        nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", s) if 1 <= int(x) <= len(docs)})
        if not nums or "⚠" in s:
            continue
        cited = " ".join(docs[k - 1]["title"] + " " + " ".join(docs[k - 1]["chunks"]) for k in nums)
        ctoks, low = set(GENE.findall(cited)), cited.lower()
        notes = []
        for tok in dict.fromkeys(GENE.findall(re.sub(r"\[\d+\]", "", s))):
            if tok in ctoks or tok.lower() in low:
                continue
            fam = _gene_family(tok)
            sib = sorted(c for c in ctoks if fam and c != tok and _gene_family(c) == fam)
            if sib:
                notes.append(f"cited source names {', '.join(sib[:2])}, not {tok}")
        if notes:
            s2 = s.rstrip()
            m = re.search(r"[.!?]$", s2)
            note = " ⚠ (" + "; ".join(notes[:2]) + ")"
            parts[i] = (s2[:m.start()] + note + s2[m.start():]) if m else s2 + note
            flagged += 1
    return "".join(parts), flagged


def group_by_document(ps):
    """Fragmenty tej samej pracy pod jednym numerem - inaczej jedna praca wyglada jak dwie."""
    docs, where = [], {}
    for p in ps:
        k = _nurl(p.get("url")) or _compact(p["title"])[:60] or p.get("file", "")
        if k not in where:
            where[k] = len(docs)
            docs.append(dict(p, chunks=[], linked=False))
        d = docs[where[k]]
        d["chunks"].append(p["text"])
        d["linked"] = d["linked"] or p["linked"]
    return docs


def render_passages(docs, chars=1100):
    out = []
    for i, d in enumerate(docs, 1):
        head = f"[{i}] {d['title'][:140]}" + (f" ({d['year']})" if d.get("year") else "")
        per = chars if len(d["chunks"]) == 1 else chars * 3 // 4
        body = "\n…\n".join(" ".join(c.split())[:per] for c in d["chunks"][:2])
        out.append(head + "\n" + body)
    return "\n\n".join(out)


def _expand_cites(m):
    nums = []
    for part in re.split(r"\s*[,;]\s*", m.group(1)):
        r = re.match(r"(\d+)\s*[–-]\s*(\d+)$", part)
        if r and 0 < int(r.group(2)) - int(r.group(1)) < 10:
            nums += range(int(r.group(1)), int(r.group(2)) + 1)
        elif part.isdigit():
            nums.append(int(part))
    return "".join(f"[{x}]" for x in nums)


def clean_citations(text, n):
    text = re.sub(r"\[(\d+(?:\s*[,;–-]\s*\d+)+)\]", _expand_cites, text)   # [3, 6] -> [3][6]
    text = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= n else "", text)
    text = re.sub(r"(\[(\d+)\])(?:\s*\[\2\])+", r"\1", text)      # [1][1][1] -> [1]
    return text.strip()


VERIFY = """You check whether each claim is supported by the passages it cites.
A claim counts as supported only if its cited passages state it, including its specifics:
the genes or proteins, the direction of the effect, the disease, cell type or model, the drug and any numbers.
Treat standard synonyms and abbreviations as the same thing (HCC = hepatocellular carcinoma = liver cancer,
ROS = reactive oxygen species, TIS = therapy-induced senescence, SLC7A11 = xCT = the light chain
of system Xc-, GSH = glutathione, NRF2 = NFE2L2, PARPi = PARP inhibitors such as olaparib,
niraparib, rucaparib and talazoparib).
A claim with several citations is supported when the cited passages together support it;
not every cited passage has to support every part.
Statements about the knowledge graph, or about what the passages do or do not contain, are not
claims to check: judge only the scientific content.

PASSAGES:
{passages}

CLAIMS (each lists the passages it cites):
{claims}

Reply with JSON only, one entry per claim:
{{"S1": {{"verdict": "yes" | "partial" | "no", "missing": "the specific detail not found in the cited passages, at most 6 words, or empty"}}, "S2": ...}}"""

CASE = Path.home() / "labai" / "data" / "kag_last.json"


def _body(d, chars=1100):
    per = chars if len(d["chunks"]) == 1 else chars * 3 // 4
    return "\n…\n".join(" ".join(c.split())[:per] for c in d["chunks"][:2])


META_LEAD = re.compile(
    r"^\s*(?:(?:however|moreover|additionally|also|furthermore|notably|thus)\s*,?\s+)?"
    r"(?:according to the (?:knowledge )?graph,?\s*|(?:the |our )?(?:knowledge )?graph\s+(?:also\s+)?"
    r"(?:suggests|indicates|shows|lists|links|connects|implies|proposes)\s+(?:that\s+)?)", re.I)
META_TAIL = re.compile(r",\s*(?:though|but|although|whereas)\b[^.;]*\b(?:passages?|library|provided texts?)\b[^.;]*",
                       re.I)


def _strip_meta(claim):
    """Zdejmuje z twierdzenia warstwe meta ('the graph suggests that...', '...though not detailed
    in the provided passages') - weryfikator ocenia tresc naukowa, nie opis grafu czy fragmentow."""
    c = META_LEAD.sub("", claim.strip())
    return META_TAIL.sub("", c).strip(" ,;")


def verify_sentences(text, docs, log, max_items=12):
    """Kazde zdanie z cytatem porownane ze WSZYSTKIMI cytowanymi fragmentami (kazdy podany raz);
    niepotwierdzone dostaja ⚠ z nazwa brakujacego szczegolu, zeby alarm dalo sie sprawdzic
    w sekunde. Zwraca (tekst, liczba oznaczen, raport)."""
    parts = re.split(r"(?<=[.!?])(\s+)", text)
    sents = [i for i, s in enumerate(parts)
             if re.search(r"\[\d+\]", s) and "graph only" not in s.lower()
             and len(_strip_meta(re.sub(r"\[\d+\]", "", s))) >= 25][:max_items]
    if not sents:
        return text, 0, []
    claims, used = [], []
    for k, i in enumerate(sents, 1):
        nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", parts[i])
                       if 1 <= int(x) <= len(docs)})[:4]
        used += [m for m in nums if m not in used]
        claim = _strip_meta(re.sub(r"\[\d+\]", "", parts[i]))
        claims.append(f"S{k} (cites {', '.join(f'[{m}]' for m in nums)}): {claim}")
    # tytul tez jest dowodem - model piszacy odpowiedz go widzial, weryfikator musi tez
    passages = "\n\n".join(
        f"[{m}] {docs[m - 1]['title'][:160]}"
        + (f" ({docs[m - 1]['year']})" if docs[m - 1].get("year") else "")
        + f"\n{_body(docs[m - 1])}" for m in sorted(used))
    global _VRAW
    try:
        _VRAW = _llm(VERIFY.format(passages=passages, claims="\n".join(claims)), json_mode=True,
                     num_predict=120 + 60 * len(sents), timeout=180, temperature=0.0)
    except Exception as e:
        log(f"  (verification skipped: {type(e).__name__})")
        return text, 0, []
    res = _parse_verdicts(_VRAW)
    if not res:
        log("  (verification skipped: no readable verdicts)")
        return text, 0, []
    flagged, report = 0, []
    for k, i in enumerate(sents, 1):
        v = res.get(f"S{k}", {})
        v = v if isinstance(v, dict) else {"verdict": str(v)}
        verdict = str(v.get("verdict", "yes")).lower().strip()
        missing = " ".join(str(v.get("missing", "") or "").split())[:80]
        report.append({"claim": parts[i].strip(), "verdict": verdict, "missing": missing})
        if verdict.startswith(("no", "partial")):
            s = parts[i].rstrip()
            note = f" ⚠ (not in source: {missing})" if missing else " ⚠"
            m = re.search(r"[.!?]$", s)
            parts[i] = (s[:m.start()] + note + s[m.start():]) if m else s + note
            flagged += 1
    out = "".join(parts)
    if flagged:
        out += ("\n\n⚠ = the cited passage does not fully support this sentence "
                "— check the source before relying on it.")
    log(f"Verification: {flagged} of {len(sents)} cited sentences not fully supported")
    return out, flagged, report


_VRAW = ""


def _parse_verdicts(raw):
    """JSON werdyktow; gdy model urwal odpowiedz w polowie, odzyskujemy kompletne wpisy."""
    try:
        res = json.loads(raw)
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    res = {}
    for k, body in re.findall(r'"(S\d+)"\s*:\s*(\{[^{}]*\}|"[^"]*")', raw or ""):
        try:
            res[k] = json.loads(body)
        except Exception:
            continue
    return res


def _save_case(question, answer_raw, docs, report, prompt=""):
    """Ostatnia odpowiedz z fragmentami i werdyktami - do kontrolowanej oceny weryfikatora."""
    try:
        CASE.parent.mkdir(parents=True, exist_ok=True)
        CASE.write_text(json.dumps(
            {"question": question, "answer_raw": answer_raw, "verification": report,
             "verifier_raw": _VRAW[:4000], "prompt": prompt[:60000],
             "docs": [{"title": d["title"], "url": d.get("url", ""), "chunks": d["chunks"]}
                      for d in docs]}, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass

def fmt_source(i, p):
    who = " ".join(b for b in (p.get("authors", ""), f"({p['year']})" if p.get("year") else "") if b)
    s = f"[{i}] " + (who + ". " if who else "") + (p.get("title") or p.get("file") or "untitled")
    if p.get("journal"):
        s += f". {p['journal']}"
    if p.get("url"):
        s += f". {p['url']}"
    if p.get("linked"):
        s += "  [graph-linked]"
    return s


METRICS = Path.home() / "labai" / "data" / "kag_metrics.jsonl"


def _log_metrics(row):
    """Jeden wiersz pomiarow na odpowiedz - trendy jakosci w czasie (labai-metrics)."""
    try:
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        with METRICS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def answer(question, log=print):
    t0 = time.time()
    g = load_graph()
    log(f"Knowledge graph: {len(g['nodes'])} entities, {g['n_edges']} relations")
    plan = make_plan(question, log)
    log(f"Plan: {plan['type']}; sub-questions: " + (" | ".join(plan["subquestions"]) or "none"))
    ids = link_entities(g, question, plan["entities"])
    N = g["nodes"]
    log("Linked entities: " + (", ".join(
        N[x]["name"] + (f" (+{len(N[x]['aliases'])} variants)" if N[x].get("aliases") else "")
        for x in ids) or "none"))
    qstems = (_stems(question) - GENERIC_STEMS
              - {s for x in ids for s in _stems(N[x]["name"])})
    # slowo po "which" to szukana klasa ("which deubiquitinases ...") - wazy trzy razy wiecej
    head = re.match(r"\s*(?:which|what)\s+(?:kinds?\s+of\s+|types?\s+of\s+)?([A-Za-z0-9-]+)",
                    question, re.I)
    qstems = {s: (3.0 if head and s in _stems(head.group(1)) else 1.0) for s in qstems}
    paths, shared, rels = graph_reasoning(g, ids, qstems)
    head_st = {s for s, wt in qstems.items() if wt > 1}
    cand, seen_c = [], set()
    for x in ids:
        for v in neighborhood(g, x, 0, qstems):
            if v in seen_c:
                continue
            seen_c.add(v)
            a, lab, b = triple(g, x, v)
            match = bool(head_st & _stems(f"{lab} {N[v]['name']} {N[v]['desc']} {N[v]['type']}"))
            cand.append((v, f"{N[a]['name']} {lab or 'related to'} {N[b]['name']}", match))
    relevant = [v for v, _, _ in cand]
    log(f"Graph reasoning: {len(paths)} path(s), {len(shared)} shared neighbour(s), {len(rels)} relation(s)")
    for p in paths:
        log("  " + render_path(g, p))
    if shared:
        log("  shared neighbours: " + ", ".join(N[v]["name"] for v, _ in shared[:6]))
    strong = [N[v]["name"] for v, _, m in cand if m]
    other = [N[v]["name"] for v, _, m in cand if not m]
    if strong:
        log(f"  matching '{head.group(1)}': " + ", ".join(strong[:10]))
    if other:
        log(("  other related: " if strong else "  relevant to the question: ") + ", ".join(other[:8]))
    prov = provenance(g, ids, paths, rels)
    urls = provenance_urls(g, prov)
    log(f"Documents behind the graph facts: {len(prov)} ({len(urls)} matched by DOI/URL)")
    queries = [question] + plan["subquestions"]
    bridge = [N[x]["name"] for x in ids]
    bridge += [N[x]["name"] for p in paths for x in p[1:-1]]
    bridge += [N[v]["name"] for v, _ in shared[:3]]
    bridge += [N[v]["name"] for v in relevant[:6]]
    bridge = list(dict.fromkeys(bridge))[:8]
    graph_queries = [question]
    if len(bridge) >= 2:
        queries.append(" ".join(bridge))         # fragmenty o ogniwach posrednich
        graph_queries.append(" ".join(bridge))
    enum = bool(re.match(r"\s*(which|what are|what kinds|list|name)\b", question, re.I))
    passages = gather_passages(queries, prov, urls, log, graph_queries,
                               keep=14 if enum else 10, max_per_doc=1 if enum else 2)
    targets = [x for p in paths[:4] for x in p[1:-1]] + [v for v, _ in shared[:3]]
    targets += [v for v, _, m in cand if m][:5]
    targets = [x for x in dict.fromkeys(targets) if x not in ids][:5]
    anch = anchor_passages(g, targets, ids, passages, log)
    passages += anch
    docs = group_by_document(passages)
    linked = sum(1 for d in docs if d["linked"])
    log(f"Passages: {len(passages)} from {len(docs)} papers "
        f"({linked} papers behind the graph facts)")
    clusters = ""
    try:
        import communities
        clusters = (communities.context_for(question, limit=2) or "")[:900]
    except Exception:
        pass
    trace = {"plan": plan, "entities": [N[x]["name"] for x in ids],
             "paths": [render_path(g, p) for p in paths],
             "shared": [N[v]["name"] for v, _ in shared], "graph_docs": len(urls),
             "passages": len(passages), "papers": len(docs),
             "graph_linked": linked}
    if not docs:
        _log_metrics({"ts": time.strftime("%Y-%m-%dT%H:%M"), "q": question[:200], "failed": "no passages"})
        return {"answer": "No relevant passages were found in the library.", "sources": [],
                "trace": trace}
    prompt = ANSWER.format(q=question, graph=render_graph(g, ids, paths, shared, rels, clusters, cand),
                           passages=render_passages(docs))
    log("Writing the answer…")
    try:
        think = os.environ.get("LABAI_KAG_THINK") == "1"
        text = _llm(prompt, num_predict=4000 if think else 900, timeout=600 if think else 300,
                    think=think)
    except Exception as e:
        log(f"  (answer failed: {type(e).__name__})")
        _log_metrics({"ts": time.strftime("%Y-%m-%dT%H:%M"), "q": question[:200],
                      "failed": f"answer {type(e).__name__}"})
        return {"answer": f"Answer generation failed ({type(e).__name__}).", "sources": [],
                "trace": trace}
    text = clean_citations(text, len(docs))
    log("Verifying cited sentences…")
    answer_raw = text
    text, trace["flagged"], vrep = verify_sentences(text, docs, log)
    _save_case(question, answer_raw, docs, vrep, prompt)
    known = [N[x]["name"] for x in dict.fromkeys(
        [y for p in paths for y in p[1:-1]] + [v for v, _ in shared] + relevant) if x not in ids]
    text = guard_gaps(text, known)
    text, gflag = check_gene_citations(text, docs)
    if gflag:
        trace["flagged"] = (trace.get("flagged") or 0) + gflag
        log(f"Citation check: {gflag} sentence(s) cite a paper about a related gene instead")
        if "⚠ =" not in text:
            text += ("\n\n⚠ = the cited passage does not fully support this sentence "
                     "— check the source before relying on it.")
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", text)})
    sources = [fmt_source(i, docs[i - 1]) for i in cited]
    trace["seconds"] = round(time.time() - t0)
    _log_metrics({
        "ts": time.strftime("%Y-%m-%dT%H:%M"), "q": question[:200], "type": plan["type"],
        "entities": len(N), "linked_entities": len(ids), "paths": len(paths), "shared": len(shared),
        "graph_docs": len(prov), "passages": len(passages), "papers": len(docs), "graph_linked": linked,
        "anchors": len(anch), "cited_checked": len(vrep),
        "flag_verifier": sum(1 for r in vrep if str(r.get("verdict", "")).startswith(("no", "partial"))),
        "flag_gene": gflag, "flag_gap": text.count("the knowledge graph does contain:"),
        "sources_cited": len(cited), "seconds": trace["seconds"]})
    log(f"Done in {trace['seconds']} s.")
    return {"answer": text, "sources": sources, "trace": trace}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]).strip()
    if not q:
        print('usage: python app/kag.py "your question"')
        sys.exit(1)
    res = answer(q)
    print("\n" + "=" * 72 + "\n")
    print(res["answer"])
    if res["sources"]:
        print("\nSources:")
        print("\n".join(res["sources"]))
