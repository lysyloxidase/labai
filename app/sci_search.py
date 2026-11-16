"""Darmowe zrodla literatury (bez kluczy API): Europe PMC, Semantic Scholar, Crossref, arXiv."""
import os
import re
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import feedparser
import pymupdf4llm
import requests

UA = {"User-Agent": "LabAI/0.2 (lokalny asystent naukowy)"}
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
S2 = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,abstract,year,venue,authors,externalIds,citationCount,isOpenAccess,openAccessPdf,url"
S2_KEY = os.environ.get("S2_API_KEY", "")
_S2_GATE = {"t": 0.0}
_S2_LOCK = __import__("threading").Lock()


def s2_wait(min_gap=1.4):
    """Globalna bramka: zadne dwa zapytania do S2 nie wyjda szybciej niz min_gap."""
    with _S2_LOCK:
        d = _S2_GATE["t"] + min_gap - time.time()
        if d > 0:
            time.sleep(d)
        _S2_GATE["t"] = time.time()  # opcjonalny darmowy klucz Semantic Scholar
HOSTS = {"Europe PMC": "www.ebi.ac.uk", "Semantic Scholar": "api.semanticscholar.org",
         "Crossref": "api.crossref.org", "arXiv": "export.arxiv.org", "PubMed": "eutils.ncbi.nlm.nih.gov"}
ERRORS = {}  # host -> ostatni powod niepowodzenia


def _get(url, params=None, timeout=30, retries=3):
    """GET z obsluga limitu 429 i zapisem powodu bledu. Zwraca Response (200) albo None."""
    host = url.split("/")[2]
    headers = dict(UA)
    if host == HOSTS["Semantic Scholar"] and S2_KEY:
        headers["x-api-key"] = S2_KEY
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=timeout)
        except Exception as e:
            ERRORS[host] = f"błąd sieci: {type(e).__name__}"
            return None
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            ra = r.headers.get("Retry-After")
            waits = (3, 8, 20, 45)
            try:
                pause = min(60, int(ra)) if ra else waits[min(attempt, 3)]
            except ValueError:
                pause = waits[min(attempt, 3)]
            time.sleep(pause)
            continue
        if r.status_code != 200:
            ERRORS[host] = f"HTTP {r.status_code}"
            return None
        ERRORS.pop(host, None)
        return r
    return None


# ---------------- Europe PMC ----------------
def epmc_search(query, page_size=15):
    """PubMed/MEDLINE + PMC + preprinty (bioRxiv, medRxiv...)."""
    r = _get(f"{EPMC}/search", {"query": query, "format": "json", "pageSize": page_size,
                                "resultType": "core"})
    time.sleep(0.3)
    if r is None:
        return []
    out = []
    for x in r.json().get("resultList", {}).get("result", []):
        if not x.get("abstractText"):
            continue
        doi = x.get("doi") or ""
        src = x.get("source", "MED")
        journal = (x.get("journalTitle")
                   or x.get("journalInfo", {}).get("journal", {}).get("title", "") or "")
        if not journal:
            journal = "preprint" if src == "PPR" else "b.d."
        out.append({
            "id": f"epmc:{src}:{x.get('id')}", "source": "Europe PMC",
            "title": (x.get("title") or "").strip(),
            "authors": (x.get("authorString") or "")[:200],
            "year": str(x.get("pubYear") or ""), "journal": journal,
            "doi": doi, "pmid": x.get("pmid"), "pmcid": x.get("pmcid"),
            "abstract": x.get("abstractText", ""),
            "cited": int(x.get("citedByCount") or 0),
            "oa": x.get("isOpenAccess") == "Y",
            "url": f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{src}/{x.get('id')}",
            "pdf": None,
        })
    return out


def epmc_related(d, limit=20):
    """Kula sniezna z Europe PMC: bibliografia + prace cytujace (tylko rekordy epmc:SRC:ID)."""
    if not d["id"].startswith("epmc:"):
        return []
    _, src, pid = d["id"].split(":", 2)
    entries = []
    for kind, lst_key, item_key in (("references", "referenceList", "reference"),
                                    ("citations", "citationList", "citation")):
        r = _get(f"{EPMC}/{src}/{pid}/{kind}", {"page": 1, "pageSize": limit, "format": "json"})
        time.sleep(0.3)
        if r is None:
            continue
        for x in ((r.json() or {}).get(lst_key) or {}).get(item_key) or []:
            if isinstance(x, dict) and x.get("id") and x.get("source"):
                entries.append((x["source"], x["id"]))
    if not entries:
        return []
    q = " OR ".join(f"(EXT_ID:{i} AND SRC:{s})" for s, i in entries[:40])
    return epmc_search(q, page_size=40)


def epmc_fulltext(pmcid):
    """Pelny tekst artykulu Open Access (JATS XML) -> czysty tekst z naglowkami sekcji."""
    r = _get(f"{EPMC}/{pmcid}/fullTextXML", timeout=60)
    if r is None or not r.content:
        return ""
    try:
        body = ET.fromstring(r.content).find(".//body")
    except Exception:
        return ""
    if body is None:
        return ""
    parts = []
    for el in body.iter():
        if el.tag == "title":
            t = "".join(el.itertext()).strip()
            if t:
                parts.append(f"\n## {t}")
        elif el.tag == "p":
            t = " ".join("".join(el.itertext()).split())
            if t:
                parts.append(t)
    return "\n".join(parts)


# ---------------- Semantic Scholar ----------------
def _s2_doc(x):
    if not isinstance(x, dict) or not x.get("abstract"):
        return None
    doi = (x.get("externalIds") or {}).get("DOI") or ""
    return {
        "id": f"s2:{x.get('paperId')}", "source": "Semantic Scholar",
        "title": (x.get("title") or "").strip(),
        "authors": ", ".join((a or {}).get("name", "") for a in (x.get("authors") or []))[:200],
        "year": str(x.get("year") or ""), "journal": x.get("venue") or "b.d.",
        "doi": doi, "pmid": None, "pmcid": None,
        "abstract": x.get("abstract", ""),
        "cited": int(x.get("citationCount") or 0),
        "oa": bool(x.get("isOpenAccess")),
        "url": f"https://doi.org/{doi}" if doi else (x.get("url") or ""),
        "pdf": (x.get("openAccessPdf") or {}).get("url"),
    }


def s2_search(query, limit=15):
    """Semantic Scholar: 200+ mln prac, wszystkie dziedziny."""
    s2_wait()
    r = _get(f"{S2}/paper/search", {"query": query, "limit": limit, "fields": S2_FIELDS})
    if r is None:
        return []
    return [d for d in (_s2_doc(x) for x in ((r.json() or {}).get("data") or [])) if d]


def s2_ident(d):
    if d.get("doi"):
        return f"DOI:{d['doi']}"
    if d["id"].startswith("s2:"):
        return d["id"].split(":", 1)[1]
    if d["id"].startswith("arxiv:"):
        return "ARXIV:" + re.sub(r"v\d+$", "", d["id"].split(":", 1)[1])
    if d.get("pmid"):
        return f"PMID:{d['pmid']}"
    return None


def s2_related(d, limit=20):
    """Kula sniezna z Semantic Scholar: bibliografia + prace cytujace."""
    ident = s2_ident(d)
    if not ident:
        return []
    out = []
    for kind, key in (("references", "citedPaper"), ("citations", "citingPaper")):
        s2_wait()
        r = _get(f"{S2}/paper/{ident}/{kind}", {"fields": S2_FIELDS, "limit": limit})
        if r is None:
            continue
        for row in ((r.json() or {}).get("data") or []):
            doc = _s2_doc((row or {}).get(key)) if isinstance(row, dict) else None
            if doc:
                out.append(doc)
    return out


# ---------------- Crossref ----------------
def crossref_search(query, rows=15):
    """Crossref (rejestr DOI); tylko rekordy z abstraktem."""
    r = _get("https://api.crossref.org/works", {
        "query": query, "rows": rows, "filter": "has-abstract:true",
        "select": "DOI,title,author,issued,container-title,abstract,is-referenced-by-count,URL"})
    time.sleep(1.3)
    if r is None:
        return []
    out = []
    for x in (r.json().get("message") or {}).get("items") or []:
        abstract = " ".join(re.sub(r"<[^>]+>", " ", x.get("abstract") or "").split())
        if len(abstract) < 200:
            continue
        doi = x.get("DOI", "")
        authors = ", ".join(f"{a.get('family', '')} {(a.get('given') or '')[:1]}".strip()
                            for a in (x.get("author") or []) if a.get("family"))[:200]
        parts = (x.get("issued") or {}).get("date-parts") or [[""]]
        out.append({
            "id": f"crossref:{doi}", "source": "Crossref",
            "title": " ".join((x.get("title") or [""])[0].split()),
            "authors": authors, "year": str(parts[0][0] or ""),
            "journal": (x.get("container-title") or ["b.d."])[0],
            "doi": doi, "pmid": None, "pmcid": None, "abstract": abstract,
            "cited": int(x.get("is-referenced-by-count") or 0),
            "oa": False, "url": f"https://doi.org/{doi}", "pdf": None,
        })
    return out


# ---------------- arXiv ----------------
def arxiv_search(query, max_results=6):
    """arXiv (fizyka, matematyka, q-bio, CS). Grzecznie: 3 s przerwy."""
    words = [w for w in query.replace('"', "").split() if len(w) > 2][:6]
    if not words:
        return []
    r = _get("https://export.arxiv.org/api/query",
             {"search_query": " AND ".join(f"all:{w}" for w in words), "start": 0,
              "max_results": max_results})
    time.sleep(3)
    if r is None:
        return []
    out = []
    for e in feedparser.parse(r.text).entries:
        aid = e.id.rsplit("/", 1)[-1]
        out.append({
            "id": f"arxiv:{aid}", "source": "arXiv",
            "title": " ".join(e.title.split()),
            "authors": ", ".join(a.name for a in e.get("authors", []))[:200],
            "year": e.published[:4], "journal": "arXiv",
            "doi": e.get("arxiv_doi", ""), "pmid": None, "pmcid": None,
            "abstract": " ".join(e.summary.split()),
            "cited": 0, "oa": True, "url": e.link,
            "pdf": next((l.href for l in e.links if l.get("type") == "application/pdf"), None),
        })
    return out


def pdf_text(url, max_chars=60000, max_sec=60, max_mb=40):
    """Pobiera PDF strumieniowo, z twardym limitem czasu i rozmiaru."""
    start = time.time()
    tmp = None
    try:
        r = requests.get(url, headers=UA, timeout=(10, 20), stream=True)
        r.raise_for_status()
        size = 0
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            tmp = f.name
            for chunk in r.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                size += len(chunk)
                if size > max_mb * 1024 * 1024:
                    raise TimeoutError(f"PDF larger than {max_mb} MB")
                if time.time() - start > max_sec:
                    raise TimeoutError(f"download longer than {max_sec}s")
                f.write(chunk)
        r.close()
        return pymupdf4llm.to_markdown(tmp)[:max_chars]
    finally:
        if tmp:
            Path(tmp).unlink(missing_ok=True)

# ---------- PubMed / NCBI E-utilities ----------
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_PM_LOCK = threading.Lock()
_PM_GATE = {"t": 0.0}


def pm_wait(min_gap=0.4):
    """NCBI bez klucza: max 3 zapytania/s. Trzymamy sie 2,5/s z zapasem."""
    with _PM_LOCK:
        d = _PM_GATE["t"] + min_gap - time.time()
        if d > 0:
            time.sleep(d)
        _PM_GATE["t"] = time.time()


def _pm_doc(art):
    """Jeden rekord PubmedArticle (XML) -> slownik w formacie LabAI."""
    mc = art.find(".//MedlineCitation")
    if mc is None:
        return None
    pmid = mc.findtext("PMID") or ""
    a = mc.find(".//Article")
    if a is None or not pmid:
        return None
    title = " ".join((a.findtext("ArticleTitle") or "").split())
    if not title:
        return None
    parts = []
    for el in a.iter("AbstractText"):
        lab = el.get("Label")
        txt = " ".join((el.text or "").split())
        if txt:
            parts.append(f"{lab}: {txt}" if lab else txt)
    abstract = " ".join(parts)
    authors = []
    for au in a.iter("Author"):
        ln, ini = au.findtext("LastName"), au.findtext("Initials")
        if ln:
            authors.append(f"{ln} {ini}" if ini else ln)
    year = (a.findtext(".//PubDate/Year")
            or (a.findtext(".//PubDate/MedlineDate") or "")[:4] or "")
    # UWAGA: art.iter("ArticleId") lapie tez identyfikatory z listy cytowan.
    # Bierzemy wylacznie wlasciwa liste identyfikatorow artykulu.
    doi, pmcid = "", None
    idlist = art.find("PubmedData/ArticleIdList")
    for aid in (list(idlist) if idlist is not None else []):
        if aid.tag != "ArticleId" or not aid.text:
            continue
        kind = aid.get("IdType")
        if kind == "doi" and not doi:
            doi = aid.text.strip()
        elif kind == "pmc" and not pmcid:
            pmcid = aid.text.strip()
    if not doi:
        eloc = a.find("ELocationID[@EIdType='doi']")
        if eloc is not None and eloc.text:
            doi = eloc.text.strip()
    return {
        "id": f"pmid:{pmid}", "source": "PubMed",
        "title": title,
        "authors": ", ".join(authors[:3]) + (" i in." if len(authors) > 3 else ""),
        "year": year, "journal": a.findtext(".//Journal/Title") or "",
        "doi": doi, "pmid": pmid, "pmcid": pmcid,
        "abstract": abstract, "cited": 0,
        "oa": bool(pmcid), "pdf": None,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }


def pubmed_search(query, page_size=15):
    """PubMed przez E-utilities: esearch -> efetch. Bez klucza API."""
    pm_wait()
    r = _get(f"{EUTILS}/esearch.fcgi",
             {"db": "pubmed", "term": query, "retmax": page_size,
              "retmode": "json", "sort": "relevance"})
    if r is None:
        return []
    try:
        ids = ((r.json() or {}).get("esearchresult") or {}).get("idlist") or []
    except Exception:
        return []
    if not ids:
        return []
    pm_wait()
    r = _get(f"{EUTILS}/efetch.fcgi",
             {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}, timeout=40)
    if r is None or not r.content:
        return []
    try:
        root = ET.fromstring(r.content)
    except Exception:
        return []
    out = []
    for art in root.iter("PubmedArticle"):
        d = _pm_doc(art)
        if d and d["abstract"]:
            out.append(d)
    return out
