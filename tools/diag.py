import collections
import networkx as nx
import kag

g = kag.load_graph(max_age=0)
N, E, deg, generic = g["nodes"], g["edges"], g["deg"], g["generic"]
hub = {u for u in E if deg.get(u, 0) >= 40}

RULES = [("deubiquitinat", 1), ("positively", 1), ("negatively", -1), ("confers resistance", -1),
         ("inactivat", -1), ("ubiquitinat", -1), ("destabiliz", -1), ("inhibit", -1),
         ("suppress", -1), ("repress", -1), ("decreas", -1), ("downregulat", -1),
         ("down-regulat", -1), ("block", -1), ("prevent", -1), ("reduc", -1), ("attenuat", -1),
         ("antagoni", -1), ("degrad", -1), ("impair", -1), ("abrogat", -1), ("diminish", -1),
         ("counteract", -1), ("protect", -1), ("alleviat", -1), ("ameliorat", -1), ("mitigat", -1),
         ("abolish", -1), ("lower", -1), ("limit", -1), ("restrain", -1), ("resist", -1),
         ("silenc", -1), ("deplet", -1), ("induc", 1), ("promot", 1), ("activat", 1),
         ("increas", 1), ("upregulat", 1), ("up-regulat", 1), ("enhanc", 1), ("stabiliz", 1),
         ("stabilis", 1), ("driv", 1), ("trigger", 1), ("caus", 1), ("facilitat", 1),
         ("potentiat", 1), ("elevat", 1), ("boost", 1), ("augment", 1), ("sensitiz", 1),
         ("accelerat", 1), ("amplif", 1), ("stimulat", 1), ("mediat", 1), ("contribut", 1),
         ("required for", 1), ("essential", 1), ("support", 1), ("maintain", 1), ("lead", 1),
         ("result", 1)]


def sign(label):
    low = (label or "").lower()
    return next((s for pat, s in RULES if pat in low), 0)


lab_cnt, signed = collections.Counter(), {}
for u, vs in E.items():
    for v, lab in vs.items():
        if lab:
            lab_cnt[lab.lower()] += 1
            s = sign(lab)
            if s and u not in generic and v not in generic:
                signed[(u, v)] = s
total = sum(lab_cnt.values())
pos = sum(1 for s in signed.values() if s > 0)
print(f"1. ZNAKI: {total} relacji z etykieta, ze znakiem {len(signed)} "
      f"({100 * len(signed) // max(1, total)}%): plus {pos}, minus {len(signed) - pos}")
uns = collections.Counter({l: c for l, c in lab_cnt.items() if not sign(l)})
print("   najczestsze bez znaku:", ", ".join(f"{l} ({c})" for l, c in uns.most_common(10)))

DG = nx.DiGraph()
for (u, v), s in signed.items():
    DG.add_edge(u, v, s=s)
cyc = list(nx.simple_cycles(DG, length_bound=4))
by_len = collections.Counter(len(c) for c in cyc)
nohub = [c for c in cyc if not set(c) & hub]
print(f"2. PETLE: {len(cyc)} cykli (dl. 2: {by_len[2]}, 3: {by_len[3]}, 4: {by_len[4]}), "
      f"bez hubow: {len(nohub)}, z tego dl. 3-4: {sum(1 for c in nohub if len(c) > 2)}")
for c in sorted(nohub, key=lambda c: -len(c))[:6]:
    ring = list(zip(c, c[1:] + c[:1]))
    prod = 1
    for a, b in ring:
        prod *= DG[a][b]["s"]
    papers = set().union(*(set(N[a]["docs"]) & set(N[b]["docs"]) for a, b in ring))
    chain = " ".join(f"{N[a]['name']} {'→' if DG[a][b]['s'] > 0 else '⊣'}" for a, b in ring)
    print(f"   {'wzmacniajaca ' if prod > 0 else 'stabilizujaca'}: {chain} {N[c[0]]['name']}"
          f"   ({len(papers)} prac)")

print("3. ODWROTNA INZYNIERIA (wejscia do fenotypu):")
for ph in ["ferroptosis resistance", "PARP inhibitor resistance", "chemoresistance",
           "radioresistance", "senescence", "neurodegeneration"]:
    sid = kag._lookup(g, kag._compact(ph))
    if not sid:
        print(f"   {ph}: brak w grafie")
        continue
    inc1 = [u for u in E if (u, sid) in signed]
    inc2 = {w for u in inc1 for w in E if (w, u) in signed and w != sid}
    print(f"   {N[sid]['name']}: bezposrednich wejsc ze znakiem {len(inc1)} "
          f"(w tym hubow {sum(1 for u in inc1 if u in hub)}), 2 kroki wstecz: {len(inc2)} wezlow")

print("4. UKRYTE POWIAZANIA (model ABC), A = inhibitory PARP:")
A = kag._lookup(g, "parpinhibitors")
if A:
    docs = lambda x: set(N[x]["docs"])
    nbA = set(E[A])
    cands = collections.defaultdict(set)
    for B in nbA:
        if B in hub or B in generic:
            continue
        ab = docs(A) & docs(B)
        for C in E[B]:
            if C == A or C in nbA or C in hub or C in generic:
                continue
            bc = docs(B) & docs(C)
            if ab and bc and not ab & bc:
                cands[C].add(B)
    multi = sorted(((C, Bs) for C, Bs in cands.items() if len(Bs) >= 2), key=lambda x: -len(x[1]))
    print(f"   kandydatow C: {len(cands)}; z >=2 niezaleznymi ogniwami: {len(multi)}; "
          f"z >=3: {sum(1 for _, b in multi if len(b) >= 3)}")
    for C, Bs in multi[:6]:
        print(f"   {N[A]['name']} ~ {N[C]['name']}  przez: {', '.join(N[b]['name'] for b in list(Bs)[:4])}")
else:
    print("   brak encji PARP inhibitors")
