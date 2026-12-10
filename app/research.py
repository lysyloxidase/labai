"""Research pipeline v2: queries -> literature databases -> reading -> snowball -> gaps -> report (MD + PDF)."""
import datetime
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import markdown
import ollama
from fpdf import FPDF
from llama_index.core import Document

import communities
import contradictions
import contradictions
import db_agents
import sci_search
import reviewer as rev_mod
import table_report
import triangulate
import verify as verify_mod

OLLAMA = "http://localhost:11434"
EMBED = "qwen3-embedding:0.6b"
# 65536 does not fit on an RTX 3060 (cudaMalloc failed, see LABAI.md); matches the Modelfile
CTX = int(os.environ.get("LABAI_CTX", "16384"))
MODEL = "qwen35-rag"
VAULT = Path.home() / "labai" / "vault" / "research"
STORE = Path.home() / "labai" / "data" / "research"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")

# level -> (minutes, queries, results per query, papers to read, snowball seed papers)
LEVELS = {
    "quick":       (15,  5,  12,  24,  5),
    "thorough":    (45,  7,  40,  70,  8),
    "exhaustive": (240, 10, 100, 400, 12),
    "overnight":        (600, 12, 100, 1000, 15),
}
# old (Polish) level names - may still be in queue.json, API calls and user input
LEVEL_ALIASES = {"szybko": "quick", "szybki": "quick", "dokladny": "thorough", "dokładny": "thorough",  # pl-ok: legacy level names
                 "wyczerpujacy": "exhaustive", "wyczerpujący": "exhaustive", "nocny": "overnight"}  # pl-ok: legacy level names


def where():
    """File name and line number of the last exception - for the log."""
    tb = traceback.extract_tb(sys.exc_info()[2])
    return f"{tb[-1].filename.split('/')[-1]}:{tb[-1].lineno}" if tb else "?"


def llm(prompt, json_mode=False, num_predict=1500, timeout=None):
    """timeout in seconds: when exceeded, raises TimeoutError instead of grinding on forever."""
    c = ollama.Client(host=OLLAMA, timeout=timeout) if timeout else ollama.Client(host=OLLAMA)
    r = c.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
               format="json" if json_mode else None,
               options={"temperature": 0.3, "num_predict": num_predict})
    return r.message.content


def make_queries(topic, log, n_queries=4):
    prompt = (f"Research topic: {topic}\n\n"
              f"Give {n_queries} short English search queries for a scientific literature database "
              "(2-6 words each, no quotes or operators) and a translation of the topic into English. "
              'Reply with JSON only: {"topic_en": "...", "queries": ["...", "..."]}')
    queries, topic_en = [], topic
    try:
        data = json.loads(llm(prompt, json_mode=True, num_predict=300))
        topic_en = (data.get("topic_en") or topic).strip()
        queries = [q.strip() for q in (data.get("queries") or []) if isinstance(q, str) and q.strip()]
    except Exception as e:
        log(f"Model-generated queries failed ({e}) — using the topic as-is.")
    if topic_en.lower() not in [q.lower() for q in queries]:
        queries.insert(0, topic_en)
    return queries[:n_queries + 1], topic_en


def score(d):
    try:
        y = int(d.get("year") or 0)
    except ValueError:
        y = 0
    return math.log1p(d.get("cited") or 0) + 0.25 * max(0, y - 2015)


def topic_words(topic_en):
    """Topic keywords (without noise words), used to check whether a title is on topic."""
    stop = {"the", "and", "for", "with", "from", "into", "their", "this", "that", "are",
            "new", "role", "study", "effect", "effects", "potential", "analysis", "review",
            "find", "discovery", "cell", "cells", "human", "using", "based"}
    return {w for w in re.findall(r"[a-z]{4,}", topic_en.lower()) if w not in stop}


def on_topic(d, words, minimum=1):
    """Whether the paper's title/abstract is about the topic (and not just the method)."""
    if not words:
        return True
    syn = {"intestinal": ("colorect", "colon", "bowel", "gut", "intestin"),
           "intestine": ("colorect", "colon", "bowel", "gut", "intestin"),
           "cancer": ("cancer", "tumor", "tumour", "carcinom", "neoplas", "oncolog"),
           "tumor": ("cancer", "tumor", "tumour", "carcinom", "neoplas"),
           "molecule": ("molecul", "compound", "inhibitor", "ligand", "drug"),
           "molecules": ("molecul", "compound", "inhibitor", "ligand", "drug")}
    text = f"{d.get('title', '')} {d.get('abstract', '')[:600]}".lower()
    hits = 0
    for w in words:
        forms = syn.get(w, (w[:6],))
        if any(f in text for f in forms):
            hits += 1
    return hits >= minimum


def key_of(d):
    return (d.get("doi") or d["id"]).lower()


JUNK = re.compile(
    r"^\s*(data\s+from|supplementary\s+(figure|table|data|material)|figure\s+s?\d|"
    r"abstract\s+[a-z]{0,2}\d+\s*:|table\s+s?\d|correction\s+to|erratum|retraction|"
    r"supplementary\s+movie|movie\s+s?\d|^data\s+from|withdrawn)",
    re.I)
TRIALS_METH = re.compile(
    r"(randomi[sz]ation|trial design|clinical trials?[:,]? (design|conduct|bureaucracy|"
    r"monitoring|recruitment|globalization)|interim monitoring|data monitoring|"
    r"blinded in randomized|phase (i|ii) cancer clinical trials with)", re.I)


def is_junk(d):
    """Records that are not publications, and papers about trial methodology."""
    title = (d.get("title") or "").strip()
    if not title or len(title) < 15:
        return True
    if JUNK.search(title):
        return True
    return bool(TRIALS_METH.search(title))


def norm_title(d):
    s = re.sub(r"<[^>]+>", " ", (d.get("title") or "").lower())
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())[:90]


def dedupe(cands, seen):
    out, local = [], set()
    for d in cands:
        k = key_of(d)
        if k in seen or k in local or not d.get("title"):
            continue
        local.add(k)
        out.append(d)
    return out


def collect(queries, per_query, log):
    docs = []
    for q in queries:
        log(f"Searching: {q}")
        batches = {
            "Europe PMC": sci_search.epmc_search(q, per_query),
            "Semantic Scholar": sci_search.s2_search(q, per_query),
            "Crossref": sci_search.crossref_search(q, per_query),
            "arXiv": sci_search.arxiv_search(q, max(3, per_query // 3)),
            "PubMed": sci_search.pubmed_search(q, per_query),
        }
        parts = []
        for k, v in batches.items():
            err = sci_search.ERRORS.get(sci_search.HOSTS[k])
            parts.append(f"{k}: {len(v)}" + (f" ({err})" if not v and err else ""))
        log("  " + ", ".join(parts))
        for found in batches.values():
            docs += found
    docs = dedupe(docs, set())
    docs.sort(key=score, reverse=True)
    epmc_err = sci_search.ERRORS.get(sci_search.HOSTS["Europe PMC"])
    if epmc_err:
        log(f"NOTE: Europe PMC unavailable ({epmc_err}) — material is thinner, "
            "consider re-running the research later.")
    log(f"Found {len(docs)} unique papers.")
    return docs


def own_docs(topic, topic_en, index, log, k=8):
    """The user's own documents matching the topic (excluding research papers and reports)."""
    found = {}
    for q in (topic, topic_en):
        try:
            nodes = index.as_retriever(similarity_top_k=k, sparse_top_k=k * 2,
                                       vector_store_query_mode="hybrid").retrieve(q)
        except Exception as e:
            log(f"  (own documents not searched: {e})")
            return []
        for n in nodes:
            md = n.metadata or {}
            if md.get("kind") in ("research", "report", "chat", "code"):
                continue
            name = md.get("file_name")
            if not name or not (Path.home() / "labai" / "data" / "parsed" / name).exists():
                continue
            found.setdefault(name, []).append(n.node.get_content())
    out = []
    for name, chunks in found.items():
        meta = meta_for_doc(name)
        out.append({
            "id": f"own:{name}", "source": "my document",
            "title": meta.get("title") or Path(name).stem,
            "authors": meta.get("authors", ""), "year": str(meta.get("year") or ""),
            "journal": meta.get("journal") or "n/a", "doi": meta.get("doi", ""),
            "pmid": None, "pmcid": None, "abstract": "\n\n".join(chunks)[:20000],
            "cited": 0, "oa": True, "own": True,
            "url": f"https://doi.org/{meta['doi']}" if meta.get("doi") else "",
            "pdf": meta.get("pdf", ""),
        })
    log(f"From your documents: {len(out)} matching.")
    return out


def meta_for_doc(md_name):
    import json as _json
    p = Path.home() / "labai" / "data" / "parsed" / "meta" / (Path(md_name).stem + ".json")
    try:
        return _json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _with_timeout(fn, seconds, default=""):
    """Runs fn in a thread and abandons it when it exceeds the limit (hanging download)."""
    import concurrent.futures as _cf
    with _cf.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn)
        try:
            return fut.result(timeout=seconds)
        except _cf.TimeoutError:
            raise TimeoutError(f"exceeded {seconds}s")


def fetch_text(d, deep, log, limit=90):
    text = d.get("abstract", "")
    if d.get("own") or not deep:
        return text
    try:
        if d.get("pmcid"):
            ft = _with_timeout(lambda: sci_search.epmc_fulltext(d["pmcid"]), limit)
            if ft:
                text += "\n\n" + ft
                log(f"  OA full text: {d['title'][:60]}…")
        elif d.get("pdf"):
            ft = _with_timeout(lambda: sci_search.pdf_text(d["pdf"]), limit)
            if ft:
                text += "\n\n" + ft
                log(f"  PDF: {d['title'][:60]}…")
    except TimeoutError:
        log(f"  (skipped — download took >{limit}s)")
    except Exception as e:
        log(f"  (no full text: {type(e).__name__})")
    return text


def extract(d, text, topic_en):
    prompt = (f"Research topic: {topic_en}\n"
              f"Paper: {d['title']} ({d['year']}, {d['journal']})\n\n"
              f"TEXT:\n{text[:24000]}\n\n"
              "Rate the paper's relevance to the topic on a 1-5 scale (5 = empirical study or review exactly "  # pl-ok: English (detector hits 'scale')
              "on topic; 3 = loosely related; 1-2 = different topic, or an essay/commentary with no data) "
              "and list 3-6 bullet points with the key FINDINGS relevant to the topic "
              "(write in English; state WHAT WAS FOUND, with numbers where given; "
              "never describe what the paper discusses or which methods were used) "
              "(include numbers and effect sizes where reported). Concise.\n"
              'Reply with JSON only: {"relevance": 1-5, "points": ["...", "..."]}')
    try:
        data = json.loads(llm(prompt, json_mode=True, num_predict=700, timeout=180))
        rel = int(data.get("relevance") or 3)
        points = [p for p in (data.get("points") or []) if isinstance(p, str)]
    except Exception as e:
        if "timeout" in type(e).__name__.lower() or "Timeout" in repr(e):
            return 2, ""          # paper too expensive - skip it instead of grinding a second time
        try:
            rel, points = 3, [llm(prompt, num_predict=600, timeout=120)]
        except Exception:
            return 2, ""
    return rel, "\n".join(f"- {p}" for p in points)


def find_gaps(topic_en, items, log):
    bullets = "\n".join(f"- {d['title']} ({d['year']}): {ex[:300]}" for d, ex, _ in items[:30])
    prompt = (f"Topic: {topic_en}\nFindings so far:\n{bullets}\n\n"
              "Name 3 gaps, contradictions or unresolved questions that these sources do not close, "
              "and for each give one short English search query (2-6 words). Answer in English.\n"
              'Reply with JSON only: {"gaps": ["...", "...", "..."], "queries": ["...", "...", "..."]}')
    try:
        data = json.loads(llm(prompt, json_mode=True, num_predict=500))
        gaps = [g for g in (data.get("gaps") or []) if isinstance(g, str)][:3]
        queries = [q for q in (data.get("queries") or []) if isinstance(q, str) and q.strip()][:3]
    except Exception as e:
        log(f"Gap analysis failed ({e}).")
        return [], []
    for g in gaps:
        log(f"  gap: {g}")
    return gaps, queries


def index_doc(index, d, text, rel=None):
    label = f"{d['title'][:80]} ({d['year']}) [{d['source']}]"
    safe = re.sub(r"[^\w-]", "_", d["id"])
    (STORE / f"{safe}.md").write_text(
        f"# {d['title']}\n{d['authors']} ({d['year']}) {d['journal']}\n{d.get('url', '')}\n"
        + (f"relevance: {rel}\n" if rel is not None else "")
        + f"\n{text}",
        encoding="utf-8")
    hidden = ["kind", "url", "title", "authors", "journal"]
    index.insert(Document(
        text=f"{d['title']}\n{d['authors']} ({d['year']}, {d['journal']})\n\n{text[:40000]}",
        metadata={"file_name": label, "kind": "research", "url": d.get("url") or "", "year": d["year"],
                  "title": d["title"][:200], "authors": (d.get("authors") or "")[:200],
                  "journal": (d.get("journal") or "")[:100]},
        excluded_embed_metadata_keys=hidden, excluded_llm_metadata_keys=hidden))


def read_docs(cands, items, seen, max_new, min_rel, deep, topic_en, index, log, deadline):
    added = 0
    for n, d in enumerate(cands, 1):
        if added >= max_new:
            break
        if time.time() > deadline:
            log("  (time budget exhausted)")
            break
        k = key_of(d)
        if k in seen:
            continue
        seen.add(k)
        log(f"[{n}/{len(cands)}] Reading: {d['title'][:70]}…")
        _t0 = time.time()
        try:
            text = fetch_text(d, deep, log)
            if time.time() - _t0 > 150:
                log("  (skipped — fetch exceeded 150s)")
                continue
            rel, ex = extract(d, text, topic_en)
            if time.time() - _t0 > 300:
                log(f"  (single paper took {int(time.time() - _t0)}s)")
        except Exception as e:
            log(f"  (read error: {e!r} @ {where()})")
            continue
        log(f"  relevance {rel}/5")
        if rel < min_rel or not ex.strip():
            log("  → skipping")
            continue
        d["_text"] = text[:60000]       # the original, so verification is not done against our own summary
        items.append((d, ex, rel))
        try:
            if not d.get("own"):
                index_doc(index, d, text, rel)
        except Exception as e:
            log(f"  (not indexed: {e!r} @ {where()})")
        added += 1
    return added


def cluster_items(items, log):
    """Groups sources by theme (embeddings + k-means, no new dependencies)."""
    import numpy as np
    import ollama
    c = ollama.Client(host=OLLAMA)
    vecs = []
    for d, ex, _ in items:
        try:
            r = c.embed(model=EMBED, input=f"{d['title']} {ex[:300]}")
            vecs.append(r["embeddings"][0])
        except Exception:
            vecs.append(None)
    dim = next((len(v) for v in vecs if v), 0)
    if not dim:
        return [list(range(len(items)))]
    X = np.array([v if v else [0.0] * dim for v in vecs], dtype="float32")
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    k = max(2, min(12, max(2, len(items) // 18)))
    rng = np.random.default_rng(0)
    cent = X[rng.choice(len(X), k, replace=False)]
    for _ in range(25):
        lab = (X @ cent.T).argmax(axis=1)
        for j in range(k):
            m = X[lab == j]
            if len(m):
                cent[j] = m.mean(axis=0) / (np.linalg.norm(m.mean(axis=0)) + 1e-9)
    groups = [[i for i in range(len(items)) if lab[i] == j] for j in range(k)]
    _min = 6 if len(items) > 60 else 3
    groups = [g for g in groups if len(g) >= _min]
    big = [g for g in groups if len(g) > 24]
    for g in big:
        groups.remove(g)
        groups += [g[:len(g) // 2], g[len(g) // 2:]]
    log(f"  themes: {len(groups)} ({', '.join(str(len(g)) for g in groups)} sources each)")
    return groups


SEC_CITE = re.compile(r"\[(\d+)\]")


def remap_citations(text, idxs):
    """Local numbers [1..n] -> global ones; numbers out of range are dropped."""
    n = len(idxs)

    def sub(m):
        k = int(m.group(1))
        return f"[{idxs[k - 1] + 1}]" if 1 <= k <= n else ""

    return SEC_CITE.sub(sub, text)


def strip_unknown(text, allowed):
    """Removes citations of numbers outside the allowed set."""
    return SEC_CITE.sub(lambda m: m.group(0) if int(m.group(1)) in allowed else "", text)


def theme_section(topic, items, idxs, log, n, used=()):
    """Section written as sentences with an explicit source assignment (JSON) - a number cannot shift."""
    import json as _json
    idxs = sorted(idxs, key=lambda i: items[i][2], reverse=True)[:14]
    refs = "\n\n".join(
        f"[{k}] {items[i][0]['title']} ({items[i][0]['year']})\nFindings:\n{items[i][1][:700]}"
        for k, i in enumerate(idxs, 1))
    taken = ("\nThese names are taken by other sections, do NOT repeat them or variants: "
             + "; ".join(used) + ".\n") if used else ""
    prompt = (
        f"Research topic: {topic}\n\nBelow are the sources of one thematic thread.\n"
        "Write 6-10 sentences in English about the FINDINGS in these papers, plus a short theme name "
        "(3-6 words naming a SPECIFIC mechanism or class, not 'The role of X in...').\n"
        + taken +
        "EVERY sentence must come from EXACTLY ONE source, whose number you give separately. "
        "Do not put square brackets inside the sentence text. Do not summarise papers one by one "
        "— skip sources that add nothing to the theme.\n"
        'Reply with JSON only: {"name": "...", "sentences": [{"text": "...", "source": 3}, ...]}\n'
        f"Allowed source numbers: 1-{len(idxs)}.\n\nSOURCES:\n" + refs)
    try:
        import ollama
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            format="json", options={"temperature": 0.25, "num_ctx": CTX, "num_predict": 1600})
        d = _json.loads(r.message.content)
    except Exception as e:
        log(f"  (section {n} failed: {e!r})")
        return ""
    # pl-ok: keys "nazwa"/"zdania"/"tekst"/"zrodlo" from the old Polish prompt are still accepted
    name = str(d.get("name") or d.get("nazwa") or f"Theme {n}").strip().lstrip("#").strip()  # pl-ok: legacy key
    out = []
    for sent in (d.get("sentences") or d.get("zdania") or []):  # pl-ok: legacy key
        txt = str(sent.get("text") or sent.get("tekst") or "").strip()  # pl-ok: legacy key
        try:
            k = int(sent.get("source", sent.get("zrodlo")))  # pl-ok: legacy key
        except (TypeError, ValueError):
            continue
        if txt and 1 <= k <= len(idxs):
            out.append(f"{txt.rstrip('.')} [{idxs[k - 1] + 1}].")
    if not out:
        log(f"  (section {n}: no sentences)")
        return ""
    log(f"  section {n}: ## {name[:55]} ({len(out)} sentences)")
    return f"## {name}\n\n" + " ".join(out)


def write_report_large(topic, items, log):
    """Report from many sources: thematic threads -> sections -> summary."""
    log(f"Thematic synthesis from {len(items)} sources…")
    groups = cluster_items(items, log)
    if len(items) > 90:
        keep = set(sorted(range(len(items)), key=lambda i: -items[i][2])[:90])
        groups = [[i for i in g if i in keep] for g in groups]
        groups = [g for g in groups if len(g) >= (6 if len(items) > 60 else 3)]
        log(f"  narrative from the {len(keep)} most relevant sources, "
            f"{len(groups)} themes (the full set stays in the findings table)")
    sections, used, by_name = [], [], {}
    for n, g in enumerate(groups, 1):
        s = theme_section(topic, items, g, log, n, used)
        if not s:
            continue
        first = s.strip().splitlines()[0].lstrip("# ").strip()
        key = " ".join(sorted(re.findall(r"[a-z0-9]{4,}", first.lower())))
        if key and key in by_name:
            idx = by_name[key]
            rest = s.split("\n\n", 1)[1] if "\n\n" in s else ""
            if rest.strip():
                sections[idx] = sections[idx].rstrip() + " " + rest.strip()
            log(f"  merged duplicate theme: {first[:50]}")
            continue
        if key:
            by_name[key] = len(sections)
            used.append(first)
        sections.append(s)
    body = "\n\n".join(s for s in sections if s)
    rev = rev_mod.review(topic, body, items, log)
    if rev_mod.needs_fix(rev):
        bad = set()
        for b in rev["errors"]:
            bad |= {int(x) for x in SEC_CITE.findall(b)}
        if bad:
            kept, dropped = [], 0
            for s in sections:
                lines = s.split("\n\n", 1)
                head_ln, txt = (lines[0], lines[1]) if len(lines) == 2 else (lines[0], "")
                keep = []
                for sent in re.split(r"(?<=\]\.)\s+", txt):
                    nums = {int(x) for x in SEC_CITE.findall(sent)}
                    if nums & bad:
                        dropped += 1
                    elif sent.strip():
                        keep.append(sent.strip())
                total = len([x for x in re.split(r"(?<=\]\.)\s+", txt) if x.strip()])
                if total and len(keep) < total * 0.5:   # do not gut a section
                    keep = [x.strip() for x in re.split(r"(?<=\]\.)\s+", txt) if x.strip()]
                    dropped -= (total - len(keep))
                kept.append(f"{head_ln}\n\n" + " ".join(keep) if keep else "")
            sections = [s for s in kept if s.strip() and len(s) > 60]
            body = "\n\n".join(sections)
            log(f"Removed {dropped} flagged sentences; {len(sections)} sections left.")
            rev2 = rev_mod.review(topic, body, items, log)
            if rev2:
                log(f"After revision: answers {rev2['answers']}/5, evidence {rev2['evidence']}/5, "
                    f"completeness {rev2['completeness']}/5")
        else:
            log("Reviewer named no specific sources — leaving sections unchanged.")
    try:
        body, tri = triangulate.annotate(body, items, log)
        sections = body.split("\n\n## ")
        sections = [sections[0]] + ["## " + s for s in sections[1:]]
    except Exception as e:
        log(f"(triangulation skipped: {e!r})")
        tri = {}

    head = llm(f"Research topic: {topic}\n\nBelow are the thematic sections of a report. Write:\n"
               "1. '## Summary' followed by 8-12 sentences of synthesis in English — what follows "
               "from all of this, where the sections agree and where they contradict each other. "
               "Every section must be represented by at least one sentence, and no sentence may be "
               "copied from a section — rephrase. Keep the [n] source numbers.\n"
               "2. '## Discrepancies and open questions' — 4-6 sentences in English.\n"
               "Do not summarise the sections one by one, do not write 'this section describes'. "
               "Do not add a bibliography.\n\nSECTIONS:\n" + body[:20000], num_predict=2000)
    tail = llm(f"Research topic: {topic}\n\nBased on the sections below, write "
               "'## Suggested further research' — 4-6 specific, testable hypotheses or experiments "
               "in English, one sentence each, with the number of the source that motivates it. "
               "No generalities.\n\nSECTIONS:\n" + body[:20000], num_predict=1200)
    allowed = {int(x) for x in SEC_CITE.findall(body)}
    head = strip_unknown(head, allowed)
    tail = strip_unknown(tail, allowed)
    return f"{head}\n\n{body}\n\n{tail}"


def md_to_pdf(md_text, pdf_path, title):
    body = re.sub(r"\A---.*?---\s*", "", md_text, flags=re.S)
    # fpdf does not handle markup in table cells - strip it from table rows
    _lines = []
    for _ln in body.splitlines(keepends=True):
        if _ln.lstrip().startswith("|"):
            _ln = re.sub(r"\*\*|__|`|~~", "", _ln)
            _ln = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", _ln)
        _lines.append(_ln)
    body = "".join(_lines)
    html = markdown.markdown(body, extensions=["extra", "sane_lists"])
    # fpdf does not handle any nested tags inside <td> - remove them
    def _clean_td(m):
        inner = re.sub(r"</?(sup|sub|strong|b|em|i|code|span|small)[^>]*>", "", m.group(2))
        return f"<{m.group(1)}>{inner}</{m.group(1)}>"
    html = re.sub(r"<(td|th)>(.*?)</\1>", _clean_td, html, flags=re.S)
    html = re.sub(r'(?<!href=")(https?://[^\s<]+)', r'<a href="\1">\1</a>', html)
    regular = FONT_DIR / "DejaVuSans.ttf"
    bold = FONT_DIR / "DejaVuSans-Bold.ttf"
    italic = FONT_DIR / "DejaVuSans-Oblique.ttf"
    bold_italic = FONT_DIR / "DejaVuSans-BoldOblique.ttf"
    if not bold.exists():
        bold = regular
    pdf = FPDF()
    pdf.add_font("DejaVu", "", str(regular))
    pdf.add_font("DejaVu", "B", str(bold))
    pdf.add_font("DejaVu", "I", str(italic if italic.exists() else regular))
    pdf.add_font("DejaVu", "BI", str(bold_italic if bold_italic.exists() else bold))
    pdf.set_title(title)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("DejaVu", size=11)
    pdf.write_html(html)
    pdf.output(str(pdf_path))


def save_report(topic, report, items, gaps):
    VAULT.mkdir(parents=True, exist_ok=True)
    date = datetime.date.today().isoformat()
    slug = re.sub(r"[^\w\s-]", "", topic).strip()[:60].replace(" ", "_")
    path = VAULT / f"{date} - {slug}.md"
    biblio = "\n".join(
        f"{i}. {'[YOUR DOCUMENT] ' if d.get('own') else ''}"
        f"{'[DATABASE] ' if d.get('db') else ''}{d['title']} — {d['authors']} "
        f"({d['year']}). *{d['journal']}*. {d.get('url', '')}"
        for i, (d, _, _) in enumerate(items, 1))
    head = (f"---\ntags: [research]\ntopic: \"{topic}\"\ndate: {date}\nsources: {len(items)}\n---\n\n"
            f"# {topic}\n\n")
    gaps_md = ""
    if gaps:
        gaps_md = "\n\n## Gaps and questions identified during research\n" + "\n".join(f"- {g}" for g in gaps)
    path.write_text(head + report.strip() + gaps_md + "\n\n## References\n" + biblio + "\n", encoding="utf-8")
    try:
        md_to_pdf(path.read_text(encoding="utf-8"), path.with_suffix(".pdf"), topic)
    except Exception as e:
        print("PDF not created:", e)
    return path


def _save_contradictions(pairs, log):
    """Appends pairs of contradictory findings (with DOIs) to data/contradictions.jsonl."""
    if not pairs:
        return
    import json as _json
    import time as _time
    from pathlib import Path as _Path
    f = _Path.home() / "labai" / "data" / "contradictions.jsonl"
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        seen = set()
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    r = _json.loads(line)
                    seen.add(frozenset((r["a"].get("url", ""), r["b"].get("url", ""))))
                except Exception:
                    continue
        added = 0
        with f.open("a", encoding="utf-8") as fh:
            for p in pairs:
                ua, ub = p["a"].get("url", ""), p["b"].get("url", "")
                if not ua or not ub or frozenset((ua, ub)) in seen:
                    continue      # without identifiers the pair cannot be recognised later
                seen.add(frozenset((ua, ub)))
                fh.write(_json.dumps({"ts": _time.strftime("%Y-%m-%d"), **p}, ensure_ascii=False) + "\n")
                added += 1
        if added:
            log(f"  {added} contradiction pair(s) recorded for future answers")
    except Exception as e:
        log(f"  (contradictions not saved: {type(e).__name__})")


def run(topic, deep, max_docs, index, log, use_own=True, level="quick"):
    STORE.mkdir(parents=True, exist_ok=True)
    level = LEVEL_ALIASES.get(level, level)
    if level not in LEVELS:
        log(f"Unknown research level {level!r} - using quick.")
        level = "quick"
    budget_min, n_queries, per_query, max_read, n_seeds = LEVELS[level]
    start = time.time()
    deadline = start + budget_min * 60
    try:
        import requests as _rq
        _rq.get(f"{OLLAMA}/api/tags", timeout=5).raise_for_status()
    except Exception:
        raise RuntimeError("Model not responding (Ollama). Start the 'Ollama LabAI' task "
                           "and try again.")
    log(f"Mode: {level} — budget {budget_min} min, up to {max_read} papers. Generating queries…")
    queries, topic_en = make_queries(topic, log, n_queries)
    import re as _re
    # a Polish topic that came back untranslated means query generation failed
    has_polish = bool(_re.search(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]", topic))  # pl-ok: detects Polish user input
    if len(queries) < 2 or (has_polish and topic_en.strip().lower() == topic.strip().lower()):
        raise RuntimeError("Could not build search queries — research aborted.")
    seen, items, gaps = set(), [], []

    if use_own:
        log("Searching your documents…")
        mine = own_docs(topic, topic_en, index, log)
        read_docs(mine, items, seen, len(mine), 3, deep, topic_en, index, log, deadline)

    try:
        log("Querying fact databases (Open Targets, ChEMBL, ClinicalTrials.gov)…")
        for d in db_agents.collect_facts(topic_en, log):
            if d["id"] not in seen:
                seen.add(d["id"])
                items.append((d, d["abstract"][:6000], 5))
    except Exception as e:
        log(f"(fact databases skipped: {e!r})")

    docs = collect(queries, per_query=per_query, log=log)
    read_docs(docs, items, seen, int(max_read * 0.55), 3, deep, topic_en, index, log, deadline)

    # Phase 2: snowball (repeated while time allows)
    rounds = 0
    while items and time.time() < deadline and rounds < (5 if max_read > 300 else 3) and len(items) < max_read:
        rounds += 1
        try:
            words = topic_words(topic_en)
            seeds = [it for it in sorted(items, key=lambda x: x[2], reverse=True)
                     if it[2] >= 4 and on_topic(it[0], words, 2)][:n_seeds]
            seeds = [s for s in seeds if s[0]["id"] not in {x[0]["id"] for x in items[:0]}]
            if not seeds:
                break
            log(f"Snowball (round {rounds}): {len(seeds)} seed papers…")
            cands = []
            for d, _, _ in seeds:
                try:
                    cands += sci_search.s2_related(d) + sci_search.epmc_related(d)
                except Exception as e:
                    log(f"  (related papers skipped: {e!r})")
            cands = dedupe(cands, seen)
            before = len(cands)
            cands = [c for c in cands if on_topic(c, words, 2)]
            cands.sort(key=score, reverse=True)
            log(f"  {len(cands)} candidates (rejected {before - len(cands)} off-topic)")
            if not cands:
                break
            added = read_docs(cands, items, seen, max(10, max_read // 3), 4, deep,
                              topic_en, index, log, deadline)
            if added == 0:
                break
        except Exception as e:
            log(f"Snowball aborted: {e!r} @ {where()} — continuing.")
            break

    # Phase 3: gaps
    if items and time.time() < deadline:
        try:
            log("Looking for gaps in the findings so far…")
            gaps, gap_queries = find_gaps(topic_en, items, log)
            if gap_queries:
                docs3 = dedupe(collect(gap_queries, per_query=max(8, per_query // 2), log=log), seen)
                read_docs(docs3, items, seen, max(10, max_read // 4), 4, deep,
                          topic_en, index, log, deadline)
        except Exception as e:
            log(f"Gap phase aborted: {e!r} @ {where()} — continuing.")

    if not items:
        raise RuntimeError("No relevant papers found for this topic.")
    items.sort(key=lambda x: (x[2], x[0].get("year") or ""), reverse=True)
    strong = [it for it in items if it[2] >= 4]
    if len(items) > 60 and len(strong) >= 30:
        log(f"Taking {len(strong)} sources with relevance ≥4 into the report (of {len(items)} read).")
        items = strong
    mins = int((time.time() - start) / 60)
    log(f"Read {len(items)} papers in {mins} min. Writing report…")
    report = write_report_large(topic, items, log)
    try:
        report, vstats = verify_mod.verify(report, items, log, max_checks=60)
    except Exception as e:
        log(f"(verification skipped: {e!r})")
        vstats = {}
    try:
        con = contradictions.find(topic, items, log)
        if con:
            report = report.rstrip() + "\n" + con
        _save_contradictions(contradictions.LAST_PAIRS, log)   # pairs with DOIs - KAG warns about disputes
    except Exception as e:
        log(f"(contradiction scan skipped: {e!r})")
    try:
        tbl = table_report.build(topic, items, log)
        if tbl:
            report = report.rstrip() + "\n" + tbl
    except Exception as e:
        log(f"(structured overview skipped: {e!r})")
    path = save_report(topic, report, items, gaps)
    try:
        index.insert(Document(text=path.read_text(encoding="utf-8"),
                              metadata={"file_name": f"RAPORT {path.stem}", "kind": "report"}))  # pl-ok: index marker matched elsewhere
    except Exception as e:
        log(f"(report not indexed: {e!r})")
    log("Knowledge graph and communities will update in the background.")
    log(f"Done: {path}")
    return {"report_path": str(path), "pdf_path": str(path.with_suffix(".pdf")),
            "n_sources": len(items), "verify": vstats,
            "report": path.read_text(encoding="utf-8")}
