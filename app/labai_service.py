#!/usr/bin/env python3
"""LabAI backend: RAG + chat + research + memory + graph + tools. HTTP service on port 9000."""
import json
import os
import re
import threading
import uuid
from pathlib import Path

import ollama
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import CitationQueryEngine
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

try:
    import code_mode            # /code mode: local module, outside the repository (not deployed)
except ImportError:
    code_mode = None
import files_in
import communities
import graph
import kag
import memory
import queue_runner
import research
import tools

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
COLLECTION = "labai_docs"
# 65536 does not fit on an RTX 3060 (cudaMalloc failed, LABAI.md); matches the Modelfile
CTX = int(os.environ.get("LABAI_CTX", "16384"))
RAW = Path.home() / "labai" / "data" / "raw"
PARSED = Path.home() / "labai" / "data" / "parsed"
META = PARSED / "meta"
RESEARCH_DOCS = Path.home() / "labai" / "data" / "research"
REPORTS = Path.home() / "labai" / "vault" / "research"
SYSTEM = ("You are the user's personal research assistant. You answer in English. "
          "When given sources, you answer only on their basis and put the source number in "
          "square brackets after each claim, e.g. [1]; if the sources do not contain the "
          "answer, you say so plainly. The user profile, fragments of earlier conversations "
          "and the knowledge graph are context only — never cite them as sources.")

Settings.embed_model = OllamaEmbedding(model_name="qwen3-embedding:0.6b", base_url=OLLAMA)
Settings.llm = Ollama(model=MODEL, base_url=OLLAMA, request_timeout=300.0,
                      context_window=CTX, thinking=False, system_prompt=SYSTEM)
Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=120)
for d in (RAW, PARSED, META):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="LabAI backend")
S = {"client": None, "index": None, "history": []}
JOBS = {}
NO_REPORTS = MetadataFilters(filters=[MetadataFilter(key="kind", value="report", operator=FilterOperator.NE)])


def llm_json(prompt):
    r = ollama.Client(host=OLLAMA).chat(
        model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
        format="json", options={"temperature": 0.0, "num_predict": 400})
    return r.message.content


# ---------- index / engine ----------
def get_index():
    if S["index"] is None:
        S["client"] = QdrantClient(host="localhost", port=6333)
        vs = QdrantVectorStore(client=S["client"], collection_name=COLLECTION,
                               enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25")
        S["index"] = VectorStoreIndex.from_vector_store(vs)
    return S["index"]


def make_engine(include_reports, system_prompt, focus=""):
    llm = Ollama(model=MODEL, base_url=OLLAMA, request_timeout=300.0,
                 context_window=CTX, thinking=False, system_prompt=system_prompt)
    if focus:
        flt = MetadataFilters(filters=[MetadataFilter(key="file_name", value=focus,
                                                      operator=FilterOperator.EQ)])
    else:
        flt = None if include_reports else NO_REPORTS
    kw = {"filters": flt} if flt is not None else {}
    return CitationQueryEngine.from_args(
        get_index(), llm=llm, similarity_top_k=8 if focus else 6, sparse_top_k=12,
        vector_store_query_mode="hybrid", citation_chunk_size=512, **kw)


def system_with_memory(question):
    sp = SYSTEM + "\n\nUSER PROFILE:\n" + memory.profile_for_prompt()
    past = memory.recall(question)
    if past:
        sp += "\n\nFROM EARLIER CONVERSATIONS:\n" + past
    try:
        gctx, ents = graph.context_for(question)
    except Exception:
        gctx, ents = "", []
    if gctx:
        comm = communities.context_for(question)
        if comm:
            sp += ("\n\nKNOWLEDGE GRAPH CLUSTERS (how topics in your library relate; "
                   "background only, never cite as a source):\n" + comm)
        sp += ("\n\nFROM THE KNOWLEDGE GRAPH (notes on concepts and their links; supporting "
                   "context only, do not cite it as a source):\n" + gctx)
    return sp, ents


def maybe_tool(question):
    """Runs a calculation tool if the question needs one. Returns (text, name)."""
    try:
        name, args = tools.plan_tool(question, llm_json)
    except Exception:
        return "", None
    if not name:
        return "", None
    result = tools.run_tool(name, args)
    return (f"\n\nTOOL RESULT {name}({json.dumps(args, ensure_ascii=False)}):\n"
            f"{json.dumps(result, ensure_ascii=False, indent=1)}\n"
            "This result is exact — base your answer on it and give it to the user."), name


TOOL_NOTE = ("\nThis question was answered by a calculation tool, not the literature — "
             "do NOT give any source numbers in square brackets.")
# words that make a question include LabAI reports in retrieval (the user may write Polish or English)
REPORT_CUES = ("raport", "ustalił", "ustalili", "moje wnioski",  # pl-ok: matches user input
               "report", "my conclusions", "my findings")


def wants_reports(question):
    q = question.lower()
    return any(w in q for w in REPORT_CUES)


# ---------- document metadata ----------
def extract_pdf_meta(md_text):
    prompt = ("Extract the metadata from the beginning of the scientific document below. Reply with JSON only: "
              '{"title": "...", "authors": "Surname I, Surname I, ...", "year": "YYYY", '
              '"journal": "...", "doi": "10.xxxx/... or an empty string"}\n\n' + md_text[:4000])
    data = json.loads(llm_json(prompt))
    return {k: str(data.get(k, "") or "").strip() for k in ("title", "authors", "year", "journal", "doi")}


def ensure_meta(md_path, original_name=None):
    p = META / (md_path.stem + ".json")
    if p.exists():
        return
    try:
        meta = extract_pdf_meta(md_path.read_text(encoding="utf-8"))
    except Exception:
        meta = {"title": md_path.stem, "authors": "", "year": "", "journal": "", "doi": ""}
    orig = RAW / (original_name or (md_path.stem + ".pdf"))
    if not orig.exists():
        match = list(RAW.glob(md_path.stem + ".*"))
        orig = match[0] if match else orig
    meta["pdf"] = str(orig)
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def meta_for(md_name):
    p = META / (Path(md_name).stem + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


threading.Thread(target=lambda: [ensure_meta(m) for m in sorted(PARSED.glob("*.md"))], daemon=True).start()


# ---------- APA ----------
def apa_authors(authors):
    names = [a.strip() for a in re.split(r",|;| and ", authors or "") if a.strip()]
    if not names:
        return "n.a."
    if len(names) > 3:
        return ", ".join(names[:3]) + " et al."
    if len(names) > 1:
        return ", ".join(names[:-1]) + " & " + names[-1]
    return names[0]


def apa(meta):
    url = meta.get("url") or (f"https://doi.org/{meta['doi']}" if meta.get("doi") else "")
    s = f"{apa_authors(meta.get('authors'))} ({meta.get('year') or 'n.d.'}). {(meta.get('title') or '').rstrip('.')}."
    if meta.get("journal"):
        s += f" {meta['journal']}."
    if url:
        s += f" {url}"
    return s, url


def build_sources(resp):
    docs, order, mapping = {}, [], {}
    for i, n in enumerate(resp.source_nodes, 1):
        md = n.metadata
        key = md.get("url") or md.get("file_name") or str(i)
        if key not in docs:
            order.append(key)
            docs[key] = md
        mapping[i] = order.index(key) + 1
    text = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping.get(int(m.group(1)), m.group(1))}]", str(resp.response))
    rich = []
    for k, key in enumerate(order, 1):
        md = docs[key]
        if md.get("kind") in ("research", "report"):
            meta = {"title": md.get("title") or md.get("file_name"), "authors": md.get("authors", ""),
                    "year": md.get("year", ""), "journal": md.get("journal", ""), "url": md.get("url", "")}
            file = ""
        else:
            meta = meta_for(md.get("file_name", "")) or {"title": md.get("file_name", "")}
            file = meta.get("pdf", "")
        line, url = apa(meta)
        rich.append({"n": k, "apa": line, "url": url, "file": file})
    used = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    if used:
        rich = [s for s in rich if s["n"] in used]
    return text, rich


# ---------- graph ----------
def graph_sources():
    sources = []
    for md in sorted(PARSED.glob("*.md")):
        m = meta_for(md.name) or {}
        sources.append((md, {"title": m.get("title") or md.stem, "authors": m.get("authors", ""),
                             "year": m.get("year", ""), "kind": "my document",
                             "url": f"https://doi.org/{m['doi']}" if m.get("doi") else ""}))
    for md in sorted(RESEARCH_DOCS.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True):
        lines = md.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip() if lines else md.stem
        authors = lines[1].strip() if len(lines) > 1 else ""
        url = next((l.strip() for l in lines[:4] if l.startswith("http")), "")
        sources.append((md, {"title": title, "authors": authors, "kind": "publication", "url": url}))
    for md in sorted(REPORTS.glob("*.md")):
        sources.append((md, {"title": f"RAPORT {md.stem}", "kind": "report"}))  # pl-ok: "RAPORT" title prefix is matched by kag/research
    return sources


_COMM_LOCK = threading.Lock()


def graph_update_quiet():
    try:
        res = graph.build(graph_sources(), lambda m: None, limit=120)
    except Exception as e:
        print("graph: update failed:", e)
        return
    # communities only on the updated graph, only when something was added, and never two at once
    if res and res.get("documents") and _COMM_LOCK.acquire(blocking=False):
        try:
            communities.build(log=lambda *_: None)
        except Exception as e:
            print("communities: rebuild failed:", e)
        finally:
            _COMM_LOCK.release()


# ---------- API ----------
class Ask(BaseModel):
    question: str
    rag: bool = True
    focus: str = ""
    code: bool = False


class ResearchReq(BaseModel):
    topic: str
    deep: bool = True
    max_docs: int = 15
    use_own: bool = True
    level: str = "quick"


class Text(BaseModel):
    text: str


@app.get("/file_exists")
def file_exists(path: str = ""):
    from pathlib import Path as _P
    return {"ok": bool(path) and _P(path).exists()}


@app.get("/status")
def status():
    try:
        get_index()
        return {"ok": True, "docs": len(list(PARSED.glob("*.md"))),
                "fragments": S["client"].count(COLLECTION).count}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/ask")
def ask(body: Ask):
    sp, ents = system_with_memory(body.question)
    tool_ctx, tool_name = maybe_tool(body.question)
    if tool_ctx:
        sp += tool_ctx + TOOL_NOTE
    if body.rag and not tool_name:
        include_reports = wants_reports(body.question)
        resp = make_engine(include_reports, sp, body.focus).query(body.question)
        answer, rich = build_sources(resp)
    else:
        S["history"].append({"role": "user", "content": body.question})
        S["history"] = S["history"][-20:]
        r = ollama.Client(host=OLLAMA).chat(
            model=MODEL, messages=[{"role": "system", "content": sp}] + S["history"], think=False)
        answer, rich = r.message.content, []
        S["history"].append({"role": "assistant", "content": answer})
    threading.Thread(target=memory.remember,
                     args=(body.question, answer, "rag" if body.rag else "chat"), daemon=True).start()
    return {"answer": answer, "sources": [s["apa"] for s in rich], "sources_rich": rich,
            "entities": ents, "tool": tool_name}


@app.post("/ask_stream")
def ask_stream(body: Ask):
    """Streamed answer: successive JSON lines (type: meta | token | done)."""
    def gen():
        if body.code and code_mode is None:
            yield json.dumps({"type": "meta", "entities": [], "tool": "code"}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "token", "text": "The /code mode is unavailable: app/code_mode.py is missing."},
                             ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "sources_rich": [], "file": ""}, ensure_ascii=False) + "\n"
            return
        if code_mode and (body.code or code_mode.looks_like_code(body.question)):
            sp = code_mode.build_prompt(body.question, body.focus)
            yield json.dumps({"type": "meta", "entities": [], "tool": "code"},
                             ensure_ascii=False) + "\n"
            parts = []
            for chunk in code_mode.chat_stream(body.question, sp, S["history"]):
                piece = chunk.message.content or ""
                if piece:
                    parts.append(piece)
                    yield json.dumps({"type": "token", "text": piece}, ensure_ascii=False) + "\n"
            answer = "".join(parts)
            S["history"] += [{"role": "user", "content": body.question},
                             {"role": "assistant", "content": answer}]
            S["history"] = S["history"][-20:]
            saved = ""
            if body.focus and code_mode.extract_code(answer):
                saved = str(code_mode.save_output(body.focus, code_mode.extract_code(answer)))
            yield json.dumps({"type": "done", "sources_rich": [], "file": saved},
                             ensure_ascii=False) + "\n"
            threading.Thread(target=memory.remember,
                             args=(body.question, answer, "code"), daemon=True).start()
            return
        sp, ents = system_with_memory(body.question)
        tool_ctx, tool_name = maybe_tool(body.question)
        if tool_ctx:
            sp += tool_ctx + TOOL_NOTE
        yield json.dumps({"type": "meta", "entities": ents, "tool": tool_name},
                         ensure_ascii=False) + "\n"
        rich, parts = [], []
        if body.rag and not tool_name:
            include_reports = wants_reports(body.question)
            resp = make_engine(include_reports, sp, body.focus).query(body.question)
            answer, rich = build_sources(resp)
            for i in range(0, len(answer), 24):        # smooth output of the finished answer
                yield json.dumps({"type": "token", "text": answer[i:i + 24]}, ensure_ascii=False) + "\n"
            parts = [answer]
        else:
            S["history"].append({"role": "user", "content": body.question})
            S["history"] = S["history"][-20:]
            stream = ollama.Client(host=OLLAMA).chat(
                model=MODEL, messages=[{"role": "system", "content": sp}] + S["history"],
                think=False, stream=True)
            for chunk in stream:
                piece = chunk.message.content or ""
                if piece:
                    parts.append(piece)
                    yield json.dumps({"type": "token", "text": piece}, ensure_ascii=False) + "\n"
            S["history"].append({"role": "assistant", "content": "".join(parts)})
        answer = "".join(parts)
        yield json.dumps({"type": "done", "sources_rich": rich}, ensure_ascii=False) + "\n"
        threading.Thread(target=memory.remember,
                         args=(body.question, answer, "rag" if body.rag else "chat"), daemon=True).start()

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/add")
def add(files: list[UploadFile] = File(...)):
    get_index()
    added, skipped, rejected = [], [], []
    for f in files:
        name = Path(f.filename).name
        if Path(name).suffix.lower() not in files_in.SUPPORTED:
            rejected.append(name)
            continue
        if code_mode and Path(name).suffix.lower() in code_mode.EXTS and Path(name).suffix.lower() not in (".md", ".txt"):
            dest, n = code_mode.add_file(name, f.file.read())
            added.append(name)
            continue
        md_path = PARSED / f"{Path(name).stem}.md"
        if md_path.exists():
            skipped.append(name)
            continue
        dest = RAW / name
        dest.write_bytes(f.file.read())
        try:
            md = files_in.to_markdown(dest)
        except Exception as e:
            rejected.append(f"{name} ({type(e).__name__})")
            continue
        md_path.write_text(md, encoding="utf-8")
        S["index"].insert(Document(text=md, metadata={"file_name": md_path.name}))
        threading.Thread(target=ensure_meta, args=(md_path, name), daemon=True).start()
        added.append(name)
    if added:
        threading.Thread(target=graph_update_quiet, daemon=True).start()
    return {"added": added, "skipped": skipped, "rejected": rejected}


class QueueReq(BaseModel):
    topics: list[str] = []
    level: str = "overnight"
    deep: bool = True


QSTATE = {"running": False}


@app.post("/queue/add")
def queue_add(body: QueueReq):
    n = 0
    for tp in body.topics:
        tp = (tp or "").strip()
        if tp:
            n = queue_runner.add(tp, body.level, body.deep)
    return {"queued": n, "items": queue_runner.listing()}


@app.get("/queue")
def queue_list():
    return {"running": QSTATE["running"], "items": queue_runner.listing()}


@app.post("/queue/start")
def queue_start():
    if QSTATE["running"]:
        return {"ok": False, "error": "Queue is already running."}
    # only the process that holds the port receives this request, and its queue is not running, so
    # 'running' in the file is a topic interrupted by a restart/crash - it goes back to 'waiting'. (Doing this
    # on import was dangerous: a second, failed service start reset the topic the first process was working on.)
    queue_runner.recover()
    waiting = [x for x in queue_runner.listing() if x["status"] == "waiting"]
    if not waiting:
        return {"ok": False, "error": "Queue is empty."}

    def worker():
        QSTATE["running"] = True
        try:
            queue_runner.run_all(research.run, get_index, after=graph_update_quiet)
        finally:
            QSTATE["running"] = False

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "queued": len(waiting)}


@app.post("/queue/clear")
def queue_clear():
    return {"removed": queue_runner.clear_done()}


@app.post("/research")
def research_start(body: ResearchReq):
    running = [j for j in JOBS.values() if j.get("status") == "running" and j.get("kind") == "research"]
    if running:
        return {"job_id": "", "error": "A research run is already in progress — wait for it to finish."}
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "running", "log": [], "result": None, "kind": "research"}

    def log(msg):
        JOBS[job_id]["log"].append(msg)

    def run():
        try:
            res = research.run(body.topic, body.deep, body.max_docs, get_index(), log,
                               body.use_own, body.level)
            JOBS[job_id].update(status="done", result=res)
            memory.remember(f"Research: {body.topic}", res["report"][:1500], "research")
            graph_update_quiet()
        except Exception as e:
            log(f"Error: {e}")
            JOBS[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/research/{job_id}")
def research_status(job_id: str):
    return JOBS.get(job_id, {"status": "unknown"})


from pydantic import BaseModel as _KagBase


class KagReq(_KagBase):
    question: str


@app.post("/kag")
def kag_start(body: KagReq):
    """KAG-lite: answer from the knowledge graph and the library, in the background like research."""
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "running", "log": [], "result": None, "kind": "kag"}

    def log(msg):
        JOBS[job_id]["log"].append(msg)

    def run():
        try:
            res = kag.answer(body.question, log)
            JOBS[job_id].update(status="done", result=res)
        except Exception as e:
            log(f"Error: {e!r}")
            JOBS[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/kag/{job_id}")
def kag_status(job_id: str):
    return JOBS.get(job_id, {"status": "unknown"})


@app.get("/route")
def route(topic: str):
    """Research/KAG switch for the window (router.decide)."""
    import router
    return router.decide(topic)


@app.post("/graph/build")
def graph_build():
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "running", "log": [], "result": None}

    def log(msg):
        JOBS[job_id]["log"].append(msg)

    def run():
        try:
            sources = graph_sources()
            log(f"To review: {len(sources)} documents.")
            res = graph.build(sources, log)
            JOBS[job_id].update(status="done", result=res)
        except Exception as e:
            log(f"Error: {e}")
            JOBS[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/graph/entity/{name}")
def graph_entity(name: str):
    return {"name": name, "note": graph.note_text(name, 4000),
            "neighbours": sorted(graph.neighbours(name))}


@app.get("/graph/{job_id}")
def graph_status(job_id: str):
    return JOBS.get(job_id, {"status": "unknown"})


@app.get("/memory/profile")
def memory_profile():
    return {"profile": memory.load_profile()}


@app.post("/memory/fact")
def memory_fact(body: Text):
    memory.add_fact(body.text.strip())
    return {"ok": True}


@app.post("/memory/update")
def memory_update():
    threading.Thread(target=memory.update_profile, daemon=True).start()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    # loopback only: the Windows window connects via localhost (WSL networkingMode=mirrored);
    # 0.0.0.0 exposed the unauthenticated service on the LAN address
    uvicorn.run(app, host=os.environ.get("LABAI_HOST", "127.0.0.1"), port=9000)