"""Benchmark (ROADMAP P1): the same questions answered by four systems, then scored against
expert sentence labels.

  run    answer every question in data/bench/questions.jsonl with each system:
           llm     - the model alone, no library
           dense   - dense retrieval + the KAG answer prompt without a graph
           hybrid  - dense + BM25 (Qdrant sparse) + the same prompt
           kag     - the full KAG pipeline (graph, verification, abstention)
         dense and hybrid use KAG's own answer prompt, so the comparison isolates retrieval
         and the graph. Latency and peak GPU memory are recorded per answer.
  sheet  write data/bench/annotate.csv: one row per answer sentence, systems hidden behind
         letters (key in data/bench/blind_key.json) - fill the 'label' column:
           S supported by the cited passage (a sentence with no citation: correct, judged
             by the expert)   P partly supported   U unsupported / wrong
           N no citation, but a claim that needs one   -  not a claim (connective, caveat)
         and 'hallucination' = 1 when the sentence names an entity or number that appears in
         no passage and is wrong.
         VRAM is the whole GPU (nvidia-smi), so close other GPU programs during a run.
  score  per system: supported share, citation correctness, hallucination rate, latency, VRAM;
         abstention; and precision / recall of the KAG verifier's ⚠ against the labels.
         Differences come with a bootstrap 95% interval over questions.

Everything stays in data/bench (local: answers quote papers). Usage:
  python tools/bench.py run [--systems llm,dense,hybrid,kag] [--repeat 2]
  python tools/bench.py sheet
  python tools/bench.py score
"""
import csv
import json
import random
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
BENCH = ROOT / "data" / "bench"
QUESTIONS = BENCH / "questions.jsonl"
RUNS = BENCH / "runs"
SHEET = BENCH / "annotate.csv"
KEY = BENCH / "blind_key.json"
SYSTEMS = ("llm", "dense", "hybrid", "kag")
SENT = re.compile(r"(?<=[.!?])\s+")
LLM_ONLY = ("Answer this biomedical research question for a scientist in at most 250 words, "
            "plain prose. Say when you are unsure.\n\nQUESTION: {q}")


# ---------- measurement ----------
class GpuPeak:
    """Peak used GPU memory (MiB) while the block runs; None when nvidia-smi is unavailable."""
    CMD = None

    def __enter__(self):
        self.peak, self._stop = None, threading.Event()
        if GpuPeak.CMD is None:
            GpuPeak.CMD = next((c for c in ("nvidia-smi.exe", "nvidia-smi") if self._read(c) is not None), "")
        if GpuPeak.CMD:
            self._t = threading.Thread(target=self._poll, daemon=True)
            self._t.start()
        return self

    @staticmethod
    def _read(cmd):
        try:
            out = subprocess.run([cmd, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return int(out.split()[0])
        except Exception:
            return None

    def _poll(self):
        while not self._stop.is_set():
            v = self._read(GpuPeak.CMD)
            if v is not None:
                self.peak = max(self.peak or 0, v)
            self._stop.wait(0.5)

    def __exit__(self, *a):
        self._stop.set()
        if GpuPeak.CMD:
            self._t.join(timeout=6)


# ---------- systems ----------
def _docs_from_hits(hits, keep=10, per_doc=2):
    """Group passages into documents the way KAG does (numbered [n], at most per_doc chunks)."""
    docs, by = [], {}
    for h in hits:
        k = (h["url"] or h["title"])[:200]
        if k not in by:
            if len(docs) >= keep:
                continue
            by[k] = {"title": h["title"], "year": h["year"], "authors": h["authors"],
                     "journal": h["journal"], "url": h["url"], "chunks": []}
            docs.append(by[k])
        if len(by[k]["chunks"]) < per_doc:
            by[k]["chunks"].append(h["text"])
    return docs


def _hybrid_hits(q, limit=25):
    import labai_service as svc
    r = svc.get_index().as_retriever(similarity_top_k=limit, sparse_top_k=limit * 2,
                                     vector_store_query_mode="hybrid", filters=svc.NO_REPORTS)
    out = []
    for n in r.retrieve(q):
        md = n.node.metadata or {}
        out.append({"score": float(n.score or 0), "text": n.node.get_content(),
                    "title": str(md.get("title") or md.get("file_name") or ""),
                    "authors": str(md.get("authors") or ""), "year": str(md.get("year") or ""),
                    "journal": str(md.get("journal") or ""), "url": str(md.get("url") or "")})
    return out


def _rag(q, hits):
    import kag
    docs = _docs_from_hits(hits)
    passages = "\n\n".join(f"[{i}] {d['title'][:160]} ({d['year']})\n{kag._body(d)}"
                           for i, d in enumerate(docs, 1))
    text = kag._llm(kag.ANSWER.format(q=q, graph="(no graph for this system)", passages=passages),
                    num_predict=900, timeout=300)
    return text, docs


def answer(system, q):
    import kag
    if system == "llm":       # neutral system prompt: the Modelfile one tells the model to answer from passages
        import ollama
        r = ollama.Client(host=kag.OLLAMA, timeout=300).chat(
            model=kag.MODEL, think=False, options={"temperature": 0.2, "num_predict": 700},
            messages=[{"role": "system", "content": "You are a biomedical research assistant."},
                      {"role": "user", "content": LLM_ONLY.format(q=q)}])
        return r.message.content, [], {}
    if system == "dense":
        return (*_rag(q, kag.search(q, limit=25)), {})
    if system == "hybrid":
        return (*_rag(q, _hybrid_hits(q)), {})
    r = kag.answer(q, log=lambda m: None)
    case = json.loads(kag.CASE.read_text(encoding="utf-8")) if kag.CASE.exists() else {}
    return r["answer"], case.get("docs", []), {"trace": r["trace"],
                                               "answer_raw": case.get("answer_raw", "")}


def cmd_run(systems, repeat):
    qs = [json.loads(x) for x in QUESTIONS.read_text(encoding="utf-8").splitlines() if x.strip()]
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M')}.jsonl"
    print(f"{len(qs)} question(s) x {len(systems)} system(s) x {repeat} run(s) -> {out}")
    with out.open("a", encoding="utf-8") as f:
        for rep in range(repeat):
            for qd in qs:
                for s in systems:
                    t0 = time.time()
                    try:
                        with GpuPeak() as gp:
                            text, docs, extra = answer(s, qd["q"])
                        err = ""
                    except Exception as e:
                        text, docs, extra, err = "", [], {}, repr(e)
                        gp = type("G", (), {"peak": None})
                    rec = {"id": qd["id"], "q": qd["q"], "system": s, "rep": rep, "answer": text,
                           "docs": docs, "seconds": round(time.time() - t0, 1), "vram_peak_mib": gp.peak,
                           "error": err, **extra}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"  {qd['id']:<14} {s:<7} rep {rep}  {rec['seconds']:6.1f} s  "
                          f"VRAM {gp.peak or '?'} MiB" + (f"  ERROR {err[:80]}" if err else ""))


def _runs():
    recs = []
    for f in sorted(RUNS.glob("*.jsonl")):
        recs += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return recs


# ---------- annotation ----------
def _sentences(text):
    body = re.split(r"\n\n(?:⚠ =|\(unverified\) =|⚠ Sentence verification)", text)[0]
    return [s.strip() for s in SENT.split(body) if len(s.strip()) > 3]


def cmd_sheet():
    recs = [r for r in _runs() if r["rep"] == 0 and not r["error"]]
    old = {}
    if SHEET.exists():         # labels already given are kept when the sheet is rebuilt
        with SHEET.open(encoding="utf-8") as f:
            old = {(r["answer_id"], r["sent"]): r for r in csv.DictReader(f)}
    letters = {}
    rng = random.Random(11)
    for qid in sorted({r["id"] for r in recs}):
        sy = [r["system"] for r in recs if r["id"] == qid]
        rng.shuffle(sy)
        for i, s in enumerate(sy):
            letters[(qid, s)] = "ABCD"[i]
    rows = []
    for r in sorted(recs, key=lambda r: (r["id"], letters[(r["id"], r["system"])])):
        aid = f"{r['id']}-{letters[(r['id'], r['system'])]}"
        for k, s in enumerate(_sentences(r["answer"]), 1):
            nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", s)})
            cited = " || ".join(f"[{n}] {r['docs'][n - 1]['title'][:80]}: "
                                + " … ".join(" ".join(c.split())[:600] for c in r["docs"][n - 1]["chunks"][:2])
                                for n in nums if 1 <= n <= len(r["docs"]))
            prev = old.get((aid, str(k)), {})
            rows.append({"answer_id": aid, "question": r["q"], "sent": k,
                         "sentence": re.sub(r"\s*⚠[^.]*|\s*\(unverified\)", "", s),
                         "cited_passages": cited, "label": prev.get("label", ""),
                         "hallucination": prev.get("hallucination", ""), "note": prev.get("note", "")})
    BENCH.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["answer_id"])
        w.writeheader()
        w.writerows(rows)
    KEY.write_text(json.dumps({f"{q}-{l}": s for (q, s), l in letters.items()}, indent=1), encoding="utf-8")
    print(f"{SHEET}: {len(rows)} sentence(s) from {len(recs)} answer(s); system names are hidden "
          f"(key: {KEY.name} - do not open it before labelling).")


# ---------- scoring ----------
def _boot(a, b, n=2000):
    """95% bootstrap interval of mean(a) - mean(b) over paired questions."""
    keys = sorted(set(a) & set(b))
    if len(keys) < 3:
        return None
    rng = random.Random(3)
    ds = []
    for _ in range(n):
        smp = [rng.choice(keys) for _ in keys]
        ds.append(sum(a[k] - b[k] for k in smp) / len(smp))
    ds.sort()
    return ds[int(0.025 * n)], ds[int(0.975 * n)]


def cmd_score():
    import kag
    with SHEET.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["label"].strip()]
    key = json.loads(KEY.read_text(encoding="utf-8"))
    recs = {(r["id"], r["system"]): r for r in _runs() if r["rep"] == 0}
    per = defaultdict(lambda: defaultdict(list))         # system -> question -> labels
    for r in rows:
        s = key[r["answer_id"]]
        per[s][r["answer_id"].rsplit("-", 1)[0]].append(r)
    print(f"{len(rows)} labelled sentence(s)\n")
    print(f"{'system':<8}{'answers':>8}{'supported':>11}{'cite ok':>9}{'halluc.':>9}{'uncited':>9}"
          f"{'s/answer':>10}{'VRAM MiB':>10}")
    supp = {}
    for s in SYSTEMS:
        if s not in per:
            continue
        qs = per[s]
        claims = [r for v in qs.values() for r in v if r["label"] in "SPUN"]
        cited = [r for r in claims if r["cited_passages"]]
        sup = lambda rs: sum(1 for r in rs if r["label"] == "S") / max(1, len(rs))
        supp[s] = {q: sup([r for r in v if r["label"] in "SPUN"]) for q, v in qs.items()}
        hal = sum(1 for v in qs.values() for r in v if r["hallucination"].strip() == "1")
        sec = [recs[(q, s)]["seconds"] for q in qs if (q, s) in recs]
        vr = [recs[(q, s)]["vram_peak_mib"] for q in qs if (q, s) in recs and recs[(q, s)]["vram_peak_mib"]]
        print(f"{s:<8}{len(qs):>8}{sup(claims):>11.0%}{sup(cited):>9.0%}{hal / max(1, len(claims)):>9.0%}"
              f"{sum(1 for r in claims if r['label'] == 'N') / max(1, len(claims)):>9.0%}"
              f"{sum(sec) / max(1, len(sec)):>10.0f}{(max(vr) if vr else 0):>10}")
    print("\nPaired differences in supported share (bootstrap 95% CI over questions):")
    for a, b in (("kag", "hybrid"), ("hybrid", "dense"), ("dense", "llm")):
        if a in supp and b in supp:
            ci = _boot(supp[a], supp[b])
            print(f"  {a} - {b}: " + (f"[{ci[0]:+.0%}, {ci[1]:+.0%}]" + ("  significant" if ci[0] > 0 or ci[1] < 0 else "")
                                      if ci else "too few shared questions"))
    # the KAG verifier as a classifier: ⚠ should fall on U/P/N, never on S
    tp = fp = fn = tn = 0
    for (qid, s), rec in recs.items():
        if s != "kag":
            continue
        aid = next((a for a, v in key.items() if v == "kag" and a.rsplit("-", 1)[0] == qid), None)
        flagged = ["⚠" in x for x in _sentences(rec["answer"])]
        for r in rows:
            if r["answer_id"] != aid or r["label"] not in "SPUN":
                continue
            k = int(r["sent"]) - 1
            f, bad = k < len(flagged) and flagged[k], r["label"] != "S"
            tp, fp, fn, tn = tp + (f and bad), fp + (f and not bad), fn + (not f and bad), tn + (not f and not bad)
    if tp + fp + fn:
        print(f"\nKAG verifier: precision {tp / max(1, tp + fp):.0%}, recall {tp / max(1, tp + fn):.0%} "
              f"(TP {tp}, FP {fp}, FN {fn}, TN {tn})")
    ab = [r for (q, s), r in recs.items() if s == "kag"]
    if ab:
        n = sum(1 for r in ab if (r.get("trace") or {}).get("abstained") or "Insufficient evidence" in r["answer"][:60])
        print(f"KAG abstained on {n} of {len(ab)} question(s)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "sheet", "score"):
        print(__doc__)
        sys.exit(1)
    if a[0] == "run":
        sy = a[a.index("--systems") + 1].split(",") if "--systems" in a else list(SYSTEMS)
        bad = [s for s in sy if s not in SYSTEMS]
        if bad:
            sys.exit(f"unknown system(s): {bad}")
        cmd_run(sy, int(a[a.index("--repeat") + 1]) if "--repeat" in a else 1)
    elif a[0] == "sheet":
        cmd_sheet()
    else:
        cmd_score()
