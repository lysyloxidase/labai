"""Structured-database specialists: Open Targets, ChEMBL, ClinicalTrials.gov.

Pattern: Virtual Biotech (Stanford) - domain agents query fact databases.
Routing is deterministic (code); the model only extracts entities from the topic.
"""
import json
import time

import ollama
import requests

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
UA = {"User-Agent": "LabAI/1.0 (personal research assistant)"}
OT_GQL = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
CTGOV = "https://clinicaltrials.gov/api/v2/studies"
YEAR = time.strftime("%Y")


def _get(url, **kw):
    kw.setdefault("timeout", 25)
    kw.setdefault("headers", UA)
    r = requests.get(url, **kw)
    r.raise_for_status()
    return r.json()


def _gql(query, variables):
    r = requests.post(OT_GQL, json={"query": query, "variables": variables},
                      headers=UA, timeout=30)
    r.raise_for_status()
    d = r.json()
    if d.get("errors"):
        raise RuntimeError(str(d["errors"])[:200])
    return d["data"]


def entities(topic_en, log=print):
    """Names of genes/proteins, drugs and diseases that appear in the topic."""
    prompt = (
        "From the research topic, list names that can be queried in biomedical databases.\n"
        "- targets: official HGNC protein symbols (TP53, LIN28A, EGFR). Expand a family without "
        "a letter into variants: LIN28 → LIN28A, LIN28B. Do NOT list microRNAs, lncRNAs or pathways.\n"
        "- drugs: names of specific drugs or compounds mentioned in the topic.\n"
        "- diseases: a specific disease or tumour type in English; omit it when the topic only "
        "speaks of cancer in general (plain 'cancer' is useless).\n"
        "Do not add anything absent from the topic — empty lists are fine.\n\n"
        "EXAMPLE\n"
        "topic: LIN28 inhibitors as a strategy to restore let-7 in cancers\n"
        '{"targets": ["LIN28A", "LIN28B"], "drugs": [], "diseases": []}\n\n'
        "EXAMPLE\n"
        "topic: PARP inhibitor resistance in BRCA-mutated ovarian cancer\n"
        '{"targets": ["PARP1", "BRCA1", "BRCA2"], "drugs": [], "diseases": ["ovarian cancer"]}\n\n'
        'Reply with JSON only, in this format.\n\n'
        f"topic: {topic_en}")
    try:
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            format="json", options={"temperature": 0.0, "num_predict": 300})
        d = json.loads(r.message.content)
    except Exception as e:
        log(f"  (entities not extracted: {e!r})")
        return {}
    out = {}
    for k in ("targets", "drugs", "diseases"):
        vals = [str(x).strip() for x in (d.get(k) or []) if str(x).strip()]
        out[k] = [v for v in vals if 2 <= len(v) <= 40][:3]
    log(f"  entities — targets: {out.get('targets')}, drugs: {out.get('drugs')}, "
        f"diseases: {out.get('diseases')}")
    return out


OT_SEARCH = ('query S($q:String!){search(queryString:$q,entityNames:["target"],'
             'page:{index:0,size:1}){hits{id name}}}')
OT_TARGET = ("query T($id:String!){target(ensemblId:$id){id approvedSymbol approvedName biotype "
             "tractability{label modality value} "
             "drugAndClinicalCandidates{count} "
             "associatedDiseases(page:{index:0,size:10}){rows{score disease{name}}}}}")


def open_targets(symbol, log=print):
    """Target-disease associations, druggability, known drugs."""
    try:
        hits = _gql(OT_SEARCH, {"q": symbol})["search"]["hits"]
        if not hits:
            return None
        eid = hits[0]["id"]
        time.sleep(0.4)
        t = _gql(OT_TARGET, {"id": eid})["target"]
        if not t:
            return None
    except Exception as e:
        log(f"  Open Targets ({symbol}): {e!r}")
        return None

    sym = t.get("approvedSymbol") or symbol
    L = [f"Target: {sym} — {t.get('approvedName', '')} ({t.get('biotype', '')})"]
    tr = [x for x in (t.get("tractability") or []) if x.get("value")]
    if tr:
        mods = {}
        for x in tr:
            mods.setdefault(x.get("modality", "?"), []).append(x.get("label", ""))
        L.append("Druggability: " + "; ".join(f"{m}: {', '.join(v[:3])}" for m, v in mods.items()))
    ad = (t.get("associatedDiseases") or {}).get("rows") or []
    if ad:
        L.append("Most strongly associated diseases (score 0-1): " + ", ".join(
            f"{r['disease']['name']} {r['score']:.2f}" for r in ad[:8]))
    kd = t.get("drugAndClinicalCandidates") or {}
    if kd.get("count"):
        L.append(f"Open Targets lists {kd['count']} drugs and clinical candidates "
                 f"targeting {sym} (details in the ChEMBL record).")
    if len(L) < 2:
        return None
    return {
        "id": f"ot:{eid}", "source": "Open Targets", "db": True, "own": False,
        "title": f"Open Targets: {sym} — disease associations, druggability, known drugs",
        "authors": "Open Targets Platform", "year": YEAR,
        "journal": "Open Targets Platform (database)", "doi": "",
        "url": f"https://platform.opentargets.org/target/{eid}",
        "abstract": "\n".join(L), "cited": 0, "oa": True, "pdf": None,
        "pmid": None, "pmcid": None,
    }


def chembl(symbol, log=print):
    """Compounds acting on the target: mechanism and maximum clinical phase."""
    try:
        s = _get(f"{CHEMBL}/target/search.json", params={"q": symbol, "limit": 10})
        tg = [x for x in (s.get("targets") or []) if x.get("target_chembl_id")]
        if not tg:
            return None
        single = [x for x in tg if x.get("target_type") == "SINGLE PROTEIN"
                  and x.get("organism") == "Homo sapiens"]
        pick = single[0] if single else tg[0]
        tid = pick["target_chembl_id"]
        tname = pick.get("pref_name") or symbol
        time.sleep(0.4)
        m = _get(f"{CHEMBL}/mechanism.json", params={"target_chembl_id": tid, "limit": 25})
        mechs = m.get("mechanisms") or []
        if not mechs:
            return None
        ids = [x["molecule_chembl_id"] for x in mechs if x.get("molecule_chembl_id")][:20]
        names = {}
        if ids:
            time.sleep(0.4)
            mol = _get(f"{CHEMBL}/molecule.json",
                       params={"molecule_chembl_id__in": ",".join(ids), "limit": 20})
            for x in (mol.get("molecules") or []):
                names[x.get("molecule_chembl_id")] = (
                    x.get("pref_name") or x.get("molecule_chembl_id"), x.get("max_phase"))
    except Exception as e:
        log(f"  ChEMBL ({symbol}): {e!r}")
        return None

    L = [f"ChEMBL target: {tname} ({tid}) — {len(mechs)} documented mechanisms of action."]
    for x in mechs[:15]:
        mid = x.get("molecule_chembl_id")
        nm, ph = names.get(mid, (mid, None))
        L.append(f"  - {nm}: {x.get('action_type') or '?'}, "
                 f"{x.get('mechanism_of_action') or ''}"
                 + (f" (max. clinical phase: {ph})" if ph is not None else ""))
    return {
        "id": f"chembl:{tid}", "source": "ChEMBL", "db": True, "own": False,
        "title": f"ChEMBL: compounds acting on {tname} — mechanisms and clinical phases",
        "authors": "ChEMBL / EMBL-EBI", "year": YEAR,
        "journal": "ChEMBL (database)", "doi": "",
        "url": f"https://www.ebi.ac.uk/chembl/target_report_card/{tid}/",
        "abstract": "\n".join(L), "cited": 0, "oa": True, "pdf": None,
        "pmid": None, "pmcid": None,
    }


def _study_row(st):
    p = st.get("protocolSection") or {}
    idm = p.get("identificationModule") or {}
    stm = p.get("statusModule") or {}
    dsm = p.get("designModule") or {}
    cnd = (p.get("conditionsModule") or {}).get("conditions") or []
    iv = [(i.get("name") or "") for i in
          ((p.get("armsInterventionsModule") or {}).get("interventions") or [])]
    return {
        "nct": idm.get("nctId", "?"), "title": (idm.get("briefTitle") or "")[:110],
        "status": stm.get("overallStatus", "?"), "why": stm.get("whyStopped") or "",
        "phase": ", ".join(dsm.get("phases") or []) or "n/a",
        "cond": ", ".join(cnd[:3]), "iv": ", ".join([x for x in iv if x][:3]),
    }


def trials(term, log=print, n=20, cond=None):
    """Clinical trials: status, phase, reason for stopping."""
    params = {"query.term": term, "pageSize": n}
    if cond:
        params["query.cond"] = cond
    try:
        d = _get(CTGOV, params=params)
    except Exception as e:
        log(f"  ClinicalTrials ({term}): {e!r}")
        return None
    studies = d.get("studies") or []
    if not studies:
        return None
    rows = [_study_row(s) for s in studies]
    stopped = [r for r in rows if r["why"]]
    L = [f"ClinicalTrials.gov — {len(rows)} studies for the query \"{term}\":"]
    for r in rows[:15]:
        L.append(f"  - {r['nct']} ({r['phase']}, {r['status']}): {r['title']}"
                 + (f" | intervention: {r['iv']}" if r["iv"] else "")
                 + (f" | condition: {r['cond']}" if r["cond"] else ""))
    if stopped:
        L.append("Stopped studies and the reason given:")
        for r in stopped[:8]:
            L.append(f"  - {r['nct']}: {r['why'][:220]}")
    return {
        "id": f"ctgov:{term[:40]}", "source": "ClinicalTrials.gov", "db": True, "own": False,
        "title": f"ClinicalTrials.gov: clinical trials for \"{term}\" — statuses, phases, reasons for stopping",
        "authors": "ClinicalTrials.gov / NIH", "year": YEAR,
        "journal": "ClinicalTrials.gov (trial registry)", "doi": "",
        "url": f"https://clinicaltrials.gov/search?term={requests.utils.quote(term)}",
        "abstract": "\n".join(L), "cited": 0, "oa": True, "pdf": None,
        "pmid": None, "pmcid": None,
    }


def collect_facts(topic_en, log=print):
    """Returns a list of pseudo-documents from fact databases, ready to be added to items."""
    ents = entities(topic_en, log)
    if not ents:
        return []
    out = []
    for sym in ents.get("targets", []):
        for fn in (open_targets, chembl):
            d = fn(sym, log)
            if d:
                out.append(d)
            time.sleep(0.4)
    # ClinicalTrials.gov: the registry describes studies by drugs and diseases, not protein symbols,
    # so we try progressively broader queries until the first hit.
    tried, got = [], 0
    plans = []
    for d in ents.get("drugs", [])[:2]:
        plans.append((d, None))
    for sym in ents.get("targets", [])[:2]:
        for dis in (ents.get("diseases") or [None])[:1]:
            plans.append((sym, dis))
    for dis in ents.get("diseases", [])[:1]:
        if dis.strip().lower() not in ("cancer", "neoplasm", "tumor", "tumour", "nowotwór"):  # pl-ok: model may answer in Polish
            plans.append((dis, None))
    if not plans:
        plans = [(topic_en[:100], None)]

    for term, cond in plans:
        key = f"{term}|{cond or ''}"
        if key in tried:
            continue
        tried.append(key)
        d = trials(term, log, cond=cond)
        if d:
            out.append(d)
            got += 1
            if got >= 2:
                break
        time.sleep(0.5)
    if not got:
        d = trials(topic_en[:100], log)  # the whole topic as a last attempt
        if d:
            out.append(d)
    log(f"  ClinicalTrials: tried {len(tried)} queries, found {got or (1 if out and out[-1]['source'] == 'ClinicalTrials.gov' else 0)}.")
    log(f"From fact databases: {len(out)} records "
        f"({', '.join(sorted({x['source'] for x in out})) or 'none'}).")
    return out
