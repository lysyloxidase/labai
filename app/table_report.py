"""Przeglad ustrukturyzowany: tabela ustalen zamiast eseju.

Kazdy wiersz pochodzi of JEDNEJ pracy (ekstrakcja, nie synteza), wiec nie ma ryzyka
pomylenia zrodel. Triangulacja dodaje liczbe prac potwierdzajacych.
"""
import re

import numpy as np
import ollama

OLLAMA = "http://localhost:11434"
EMBED = "qwen3-embedding:0.6b"
PROG = 0.70


def _facts(items):
    """Pojedyncze ustalenia of numerem i metadanymi zrodla."""
    out = []
    for i, (d, ex, rel) in enumerate(items, 1):
        for line in re.split(r"\n+", ex or ""):
            line = line.strip(" -•\t")
            if len(line) >= 50:
                out.append({"n": i, "txt": line, "rel": rel, "year": d.get("year", ""),
                            "doi": d.get("doi", ""), "db": bool(d.get("db")),
                            "title": d.get("title", "")[:90]})
    return out


def _embed(texts, log):
    c = ollama.Client(host=OLLAMA)
    vecs = []
    for i in range(0, len(texts), 16):
        try:
            r = c.embed(model=EMBED, input=[t[:480] for t in texts[i:i + 16]])
            vecs.extend(r["embeddings"])
        except Exception as e:
            log(f"  (finding clustering aborted: {type(e).__name__})")
            return None
    X = np.array(vecs, dtype="float32")
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _cluster(X, k):
    rng = np.random.default_rng(0)
    cent = X[rng.choice(len(X), min(k, len(X)), replace=False)]
    lab = np.zeros(len(X), dtype=int)
    for _ in range(30):
        lab = (X @ cent.T).argmax(axis=1)
        for j in range(len(cent)):
            m = X[lab == j]
            if len(m):
                v = m.mean(axis=0)
                cent[j] = v / (np.linalg.norm(v) + 1e-9)
    return lab


def _name(topic, sample, log, used=()):
    zajete = ("\nNames already used, do NOT repeat them or variants: " + "; ".join(used) + ".\n") if used else ""
    prompt = (f"Research topic: {topic}\n\nBelow are findings from several papers in one theme.\n"
              "Give ONLY the theme name in English, 3-6 words: a specific mechanism, protein, cell type "
              "or class of phenomena that links these findings.\n"
              f"ZAKAZANE: powtarzanie tematu researchu („{topic}”) ani jego parafrazy; "
              "generic names like 'mechanisms', 'role', 'significance'. No quotes, no full stop."
              + zajete + "\n" + "\n".join(sample[:8]))
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model="qwen35-rag", messages=[{"role": "user", "content": prompt}], think=False,
            options={"temperature": 0.2, "num_predict": 40})
        return (r.message.content or "").strip().strip('"').split("\n")[0][:70] or "Other"
    except Exception:
        return "Other"


def build(topic, items, log=print, min_rel=4):
    """Zwraca markdown of tabelami findings pogrupowanymi tematycznie."""
    META = re.compile(
        r"^(ogranicz|brak danych|nie (jest|podano|opisano)|autorzy (nie|zwracaj)|"
        r"wymaga (dalszych|potwierdz)|artykuł |artikel|article |praca |przegląd |niniejsz|"
        r"aktualizacja |podsumowanie |omówienie |opis |streszczenie |"
        r"badanie (zostało|przeprowadzono|wykorzystuje|oparte|objęło|obejmuje|ma charakter|"
        r"przeprowadzone)|badań dokonano|analizę przeprowadzono|wyniki sugerują konieczność|"
        r"w tekście nie|w pracy (omówiono|przedstawiono|opisano)|dane pochodzą z)", re.I)
    METODY = re.compile(
        r"(linie komórkow|liniach komórkowych|modele? (in vitro|in vivo|PDX|zwierzęc)|"
        r"xenograft|ksenograft|myszach|immunohistochemi|analizę statystyczn|"
        r"co ogranicza (bezpośrednie )?wnioskowanie|dalszych badań)", re.I)
    facts = [f for f in _facts(items)
             if f["rel"] >= min_rel
             and not META.match(f["txt"].strip())
             and not METODY.search(f["txt"][:160])]
    if len(facts) < 15:
        return ""
    log(f"Structured overview: {len(facts)} findings from {len(items)} sources…")

    X = _embed([f["txt"] for f in facts], log)
    if X is None:
        return ""
    k = max(5, min(14, len(facts) // 25))
    lab = _cluster(X, k)

    # ile prac potwierdza kazde ustalenie
    sim = X @ X.T
    for i, f in enumerate(facts):
        others = {facts[j]["n"] for j in np.where(sim[i] >= PROG)[0]}
        f["support"] = len(others)

    used_names = []
    md = ["\n## Findings overview\n",
          "_Each row comes from a single paper. Papers = how many independent "
          "sources contain a similar finding._\n"]
    for j in range(k):
        idx = [i for i in range(len(facts)) if lab[i] == j]
        if len(idx) < 3:
            continue
        idx.sort(key=lambda i: (-facts[i]["support"], -facts[i]["rel"]))
        name = _name(topic, [facts[i]["txt"] for i in idx], log, used_names)
        def _key(s):
            stop = {"rola", "w", "na", "i", "oporności", "oporność", "inhibitory", "mechanizmy",
                    "funkcji", "białka", "drogi", "szlaku", "aktywacja", "utrata", "kompensacyjna"}
            return frozenset(w for w in re.findall(r"[a-ząćęłńóśźż0-9/]{3,}", s.lower())
                             if w not in stop)
        kl = _key(name)
        if any(kl and len(kl & _key(u)) >= max(1, min(len(kl), len(_key(u))) - 0) for u in used_names):
            log(f"  (duplicate theme skipped: {name})")
            continue
        used_names.append(name)
        log(f"  theme: {name} ({len(idx)} findings)")
        md.append(f"\n### {name}\n")
        md.append("| Finding | Papers | Year | Source |")
        md.append("|---|---|---|---|")
        for i in idx[:18]:
            f = facts[i]
            txt = f["txt"].replace("|", "/").strip()
            tag = " (database)" if f["db"] else ""
            md.append(f"| {txt[:230]}{tag} | {f['support']} | {f['year']} | [{f['n']}] |")
    return "\n".join(md)