"""Communities in the knowledge graph (a GraphRAG equivalent, without heavy dependencies).

The LabAI graph is shaped like stars around a few hubs (ferroptosis, SLC7A11, p53...): hundreds of
entities linked only to a hub. Any algorithm would lump them together with the hub into one huge
cluster, so grouping runs on two tracks:
  1. mechanism axes - Louvain on the graph without hubs (e.g. NRF2-KEAP1-p62, PINK1-Parkin),
  2. hub neighbourhoods - entities linked mainly to a hub, split into genes/proteins,
     compounds/drugs, diseases and processes, assigned to the most specific hub.
The graph is read via kag.load_graph, so name variants (Ferroptosis/ferroptosis,
PARP inhibitor/inhibitors) are already merged and overly generic entities are skipped.
"""
import json
import re
from collections import Counter, defaultdict

import ollama

import kag

OLLAMA = kag.OLLAMA
MODEL = kag.MODEL
OUT = kag.NOTES / "_communities.json"


def _kind(t):
    t = (t or "").lower()
    if any(w in t for w in ("gene", "protein", "enzyme", "receptor", "factor", "kinase", "rna",
                            "channel", "transporter")):
        return "genes and proteins"
    if any(w in t for w in ("compound", "drug", "chemical", "agent", "molecule", "metabolite",
                            "inhibitor", "nanoparticle", "extract")):
        return "compounds and drugs"
    if any(w in t for w in ("disease", "disorder", "cancer", "tumor", "tumour", "syndrome",
                            "condition", "injury")):
        return "diseases"
    if any(w in t for w in ("process", "pathway", "mechanism", "death", "signal", "response",
                            "function")):
        return "processes"
    return "other entities"


def _summarise(g, members, log, context=""):
    N = g["nodes"]
    top = sorted(members, key=lambda m: -N[m]["nsrc"])[:25]
    lines = [f"- {N[m]['name']}" + (f": {N[m]['desc']}" if N[m]["desc"] else "") for m in top]
    prompt = ("Below are related entities from a biomedical knowledge graph, with short "
              "descriptions. They form one cluster.\n"
              + (context + "\n" if context else "")
              + "Write JSON only: {\"name\": \"3-6 word name of what links them\", "
              "\"summary\": \"2-3 sentences in English on what this cluster is about and how the "
              "entities relate\"}\n"
              "Name a concrete mechanism, pathway or domain — not 'biological processes'.\n\n"
              + "\n".join(lines))
    try:
        r = ollama.Client(host=OLLAMA, timeout=120).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            format="json", options={"temperature": 0.2, "num_predict": 300})
        d = json.loads(r.message.content)
        return str(d.get("name", ""))[:80], str(d.get("summary", ""))[:600]
    except Exception as e:
        log(f"  (cluster summary failed: {type(e).__name__})")
        return "", ""


def build(log=print, min_size=8, max_clusters=40, hub_degree=40):
    g = kag.load_graph(max_age=0)
    N, E, deg, generic = g["nodes"], g["edges"], g["deg"], g["generic"]
    nodes = [u for u in E if E[u] and u not in generic]
    log(f"Graph: {len(nodes)} linked entities, {g['n_edges']} relations")
    if len(nodes) < 50:
        log("Graph too small for community detection.")
        return []
    hubs = sorted((u for u in nodes if deg.get(u, 0) >= hub_degree), key=lambda u: -deg[u])
    hubset = set(hubs)
    log("Hubs: " + (", ".join(f"{N[h]['name']} ({deg[h]})" for h in hubs[:15]) or "none"))

    # 1. mechanism axes: Louvain on the graph without hubs
    groups = []
    try:
        import networkx as nx
        G = nx.Graph()
        for u in nodes:
            if u in hubset:
                continue
            for v in E[u]:
                if v != u and v not in hubset and v not in generic:
                    G.add_edge(u, v)
        # a small, connected component is a ready-made axis; Louvain splits only large components
        # (on a single component it would always cut it, because the whole has zero modularity)
        for comp in nx.connected_components(G):
            if len(comp) < min_size:
                continue
            if len(comp) <= 40:
                groups.append(sorted(comp))
            else:
                for c in nx.community.louvain_communities(G.subgraph(comp), resolution=1.0, seed=0):
                    if len(c) >= min_size:
                        groups.append(sorted(c))
    except ImportError:
        log("(networkx not installed - hub neighbourhoods only)")
    clustered = {u for grp in groups for u in grp}

    # 2. hub neighbourhoods: every remaining entity goes to the most specific hub
    #    (the one with the lowest degree), split by entity kind
    hood = defaultdict(list)
    for u in nodes:
        if u in hubset or u in clustered:
            continue
        near = [h for h in E[u] if h in hubset]
        if near:
            h = min(near, key=lambda x: deg[x])
            hood[(h, _kind(N[u]["type"]))].append(u)

    items = [("axis", grp, None, None) for grp in groups]
    items += [("hub", mem, h, kind) for (h, kind), mem in hood.items() if len(mem) >= min_size]
    items.sort(key=lambda it: -len(it[1]))
    items = items[:max_clusters]
    log(f"Clusters: {sum(1 for it in items if it[0] == 'axis')} mechanism axes, "
        f"{sum(1 for it in items if it[0] == 'hub')} hub neighbourhoods")

    out = []
    for i, (what, mem, h, kind) in enumerate(items, 1):
        if what == "hub":
            anchors = [h]
            ctx = f"All these entities are directly linked to {N[h]['name']}; they are {kind}."
        else:
            cnt = Counter(x for m in mem for x in E[m] if x in hubset)
            anchors = [x for x, c in cnt.most_common(3) if c >= 2]
            ctx = ("They are also connected to: " + ", ".join(N[x]["name"] for x in anchors) + "."
                   if anchors else "")
        name, summary = _summarise(g, mem, log, ctx)
        if not summary:
            continue
        top = sorted(mem, key=lambda m: -N[m]["nsrc"])
        out.append({"id": i, "name": name, "summary": summary, "size": len(mem),
                    "hubs": [N[x]["name"] for x in anchors],
                    "members": [N[m]["name"] for m in top[:40]]})
        log(f"  {i}. {name} ({len(mem)} entities" + (f"; around {N[h]['name']}" if h else "") + ")")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Saved: {OUT}")
    return out


def context_for(question, limit=3):
    """Summaries of communities matching the question - for the system prompt."""
    try:
        data = json.loads(OUT.read_text(encoding="utf-8"))
    except Exception:
        return ""
    # Polish letters in the class let questions typed in Polish split into words correctly
    words = {w for w in re.findall(r"[a-ząćęłńóśźż0-9-]{4,}", question.lower())}  # pl-ok: matches user input
    scored = []
    for c in data:
        hay = (c["name"] + " " + c["summary"] + " " + " ".join(c["members"]) + " "
               + " ".join(c.get("hubs", []))).lower()
        hits = sum(1 for w in words if w in hay)
        if hits:
            scored.append((hits, c))
    if not scored:
        return ""
    scored.sort(key=lambda x: -x[0])
    parts = []
    for _, c in scored[:limit]:
        parts.append(f"[{c['name']}] {c['summary']} Key entities: " + ", ".join(c["members"][:12])
                     + (f" (around: {', '.join(c['hubs'])})" if c.get("hubs") else ""))
    return "\n\n".join(parts)


if __name__ == "__main__":
    build()
