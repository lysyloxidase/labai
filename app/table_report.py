"""Structured overview: a findings table instead of an essay.

Each row comes from ONE paper (extraction, not synthesis), so there is no risk of
mixing up sources. Triangulation adds the number of confirming papers.
"""
import re

import numpy as np
import ollama

OLLAMA = "http://localhost:11434"
EMBED = "qwen3-embedding:0.6b"
THRESHOLD = 0.70     # similarity at which two findings count as the same


def _facts(items):
    """Single findings with the source number and metadata."""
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
    taken = ("\nNames already used, do NOT repeat them or variants: " + "; ".join(used) + ".\n") if used else ""
    prompt = (f"Research topic: {topic}\n\nBelow are findings from several papers in one theme.\n"
              "Give ONLY the theme name in English, 3-6 words: a specific mechanism, protein, cell type "
              "or class of phenomena that links these findings.\n"
              f"FORBIDDEN: repeating the research topic (\"{topic}\") or paraphrasing it; "
              "generic names like 'mechanisms', 'role', 'significance'. No quotes, no full stop."
              + taken + "\n" + "\n".join(sample[:8]))
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model="qwen35-rag", messages=[{"role": "user", "content": prompt}], think=False,
            options={"temperature": 0.2, "num_predict": 40})
        return (r.message.content or "").strip().strip('"').split("\n")[0][:70] or "Other"
    except Exception:
        return "Other"


def build(topic, items, log=print, min_rel=4):
    """Returns markdown with findings tables grouped by theme."""
    # META drops statements about the paper itself, METHODS drops method descriptions;
    # the patterns match findings written in Polish by older extraction prompts.
    META = re.compile(
        r"^(ogranicz|brak danych|nie (jest|podano|opisano)|autorzy (nie|zwracaj)|"  # pl-ok: Polish model output
        r"wymaga (dalszych|potwierdz)|artykuł |artikel|article |praca |przegląd |niniejsz|"  # pl-ok: Polish model output
        r"aktualizacja |podsumowanie |omówienie |opis |streszczenie |"  # pl-ok: Polish model output
        r"badanie (zostało|przeprowadzono|wykorzystuje|oparte|objęło|obejmuje|ma charakter|"  # pl-ok: Polish model output
        r"przeprowadzone)|badań dokonano|analizę przeprowadzono|wyniki sugerują konieczność|"  # pl-ok: Polish model output
        r"w tekście nie|w pracy (omówiono|przedstawiono|opisano)|dane pochodzą z)", re.I)  # pl-ok: Polish model output
    METHODS = re.compile(
        r"(linie komórkow|liniach komórkowych|modele? (in vitro|in vivo|PDX|zwierzęc)|"  # pl-ok: Polish model output
        r"xenograft|ksenograft|myszach|immunohistochemi|analizę statystyczn|"  # pl-ok: Polish model output
        r"co ogranicza (bezpośrednie )?wnioskowanie|dalszych badań)", re.I)  # pl-ok: Polish model output
    facts = [f for f in _facts(items)
             if f["rel"] >= min_rel
             and not META.match(f["txt"].strip())
             and not METHODS.search(f["txt"][:160])]
    if len(facts) < 15:
        return ""
    log(f"Structured overview: {len(facts)} findings from {len(items)} sources…")

    X = _embed([f["txt"] for f in facts], log)
    if X is None:
        return ""
    k = max(5, min(14, len(facts) // 25))
    lab = _cluster(X, k)

    # how many papers confirm each finding
    sim = X @ X.T
    for i, f in enumerate(facts):
        others = {facts[j]["n"] for j in np.where(sim[i] >= THRESHOLD)[0]}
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
            # filler words ignored when comparing theme names (names were once generated in Polish)
            stop = {"rola", "w", "na", "i", "oporności", "oporność", "inhibitory", "mechanizmy",  # pl-ok: Polish theme names
                    "funkcji", "białka", "drogi", "szlaku", "aktywacja", "utrata", "kompensacyjna"}  # pl-ok: Polish theme names
            return frozenset(w for w in re.findall(r"[a-ząćęłńóśźż0-9/]{3,}", s.lower())  # pl-ok: Polish letters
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