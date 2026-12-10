#!/usr/bin/env python3
"""LabAI - check command (harness): syntax, deterministic tests, regression on saved cases.
Usage:  python3 ~/labai/tools/check.py           fast, no model (after every code change)
        python3 ~/labai/tools/check.py --cases   + regression with the model on saved cases"""
import ast
import json
import os
import re
import sys
import time
from pathlib import Path

HOME = Path.home() / "labai"
APP, CASES = HOME / "app", HOME / "data" / "cases"
# Windows copy of the client: LABAI_WIN, else the first C:\Users\<user>\labai\labai_win.py found
WIN = Path(os.environ.get("LABAI_WIN") or next(iter(sorted(Path("/mnt/c/Users").glob("*/labai/labai_win.py"))),
                                               "/nonexistent/labai_win.py"))
sys.path.insert(0, str(APP))
OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {detail[:160]}" if detail and not cond else ""))


print("== 1. Syntax ==")
for f in sorted(APP.glob("*.py")) + ([WIN] if WIN.exists() else []):
    try:
        ast.parse(f.read_text(encoding="utf-8"))
        check(f.name, True)
    except SyntaxError as e:
        check(f.name, False, f"line {e.lineno}: {e.msg}")

print("== 1b. Local imports (will a clean clone start) ==")
# ast.parse does not catch an import of a module missing from the repository (that happened with
# code_mode.py: the service only worked on this machine). What counts is the state after `git add -A`:
# tracked files + new files that are not ignored.
try:
    import subprocess
    _repo = set(subprocess.run(["git", "-C", str(HOME), "ls-files", "--cached", "--others",
                                "--exclude-standard", "app"], capture_output=True, text=True,
                               check=True).stdout.split())
except Exception as e:
    _repo = None
    print(f"  (git unavailable - skipped: {e!r})")
if _repo is not None:
    _local = {f.stem for f in APP.glob("*.py")}
    for f in sorted(APP.glob("*.py")):
        if f"app/{f.name}" not in _repo:
            continue
        bad = []
        for node in ast.parse(f.read_text(encoding="utf-8")).body:      # module level, outside try
            names = ([a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else
                     [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and not node.level
                     and node.module else [])
            bad += [n for n in names if n in _local and f"app/{n}.py" not in _repo]
        if bad:
            check(f"{f.name}: imports from the repository", False,
                  f"{', '.join(bad)} not in repo - a clean clone will not start (add the file or wrap the import in try)")
    check("local imports: all modules are in the repository", True)

print("== 1c. Language (all code in English) ==")
# tools/lang_check.py flags Polish in code; a line that must stay Polish carries `pl-ok` with a reason.
try:
    sys.path.insert(0, str(HOME / "tools"))
    import lang_check
    _lang_files = [f for f in lang_check.files([]) if f.exists()]
    _bad_lang = 0
    for f in _lang_files:
        hits = lang_check.offending(f)
        if hits:
            _bad_lang += 1
            check(f"language: {f.relative_to(HOME)}", False,
                  f"{len(hits)} line(s) not in English, first: {hits[0][0]}: {hits[0][1]}")
    if not _bad_lang:
        check(f"language: all {len(_lang_files)} code files in English", True)
except Exception as e:
    check("language: check could not run", False, repr(e))
finally:
    if sys.path and sys.path[0] == str(HOME / "tools"):
        sys.path.pop(0)

print("== 2. Deterministic tests (no model) ==")
try:
    import kag
except Exception as e:
    check("import kag", False, repr(e))
    print(f"\nResult: {len(OK)} OK, {len(FAIL)} failed")
    sys.exit(1)


def t_signs():
    for phrase, model, want in [("treats", 1, -1), ("shapes", 1, None), ("encompasses", 1, None),
                                ("negatively regulates", 1, -1), ("upregulates", -1, 1),
                                ("protects against", 1, -1), ("produces", 1, 1), ("binds", None, None)]:
        got = kag.fix_sign(phrase, model)
        check(f"sign: '{phrase}' (model {model}) -> {want}", got == want, f"got {got}")


def t_verdicts():
    r = kag._parse_verdicts('{"S1": {"verdict": "partial", "missing": "x"}, "S2": {"verdict": "yes"}, "S3": {"verd')
    check("verifier: S1 and S2 recovered from truncated JSON", set(r) == {"S1", "S2"}, str(r))


def t_gaps():
    g = kag.guard_gaps("PARPi represses SLC7A11 [1]. The library does not address how lactate contributes.",
                       ["lactate", "SLC7A11"])
    check("gap guard: sentence about lactate flagged", "does contain: lactate" in g, g)
    g = kag.guard_gaps("PARPi represses SLC7A11 [1]. The library does not address non-SLC7A11 pathways.",
                       ["lactate", "SLC7A11"])
    check("gap guard: 'non-SLC7A11' not flagged", "⚠" not in g, g)


def t_citations():
    D = lambda t, c: {"title": t, "chunks": [c]}  # noqa: E731
    docs = [D("OTUD1-mediated deubiquitination stabilizes SLC7A11 in hepatocellular carcinoma", "OTUD1 binds SLC7A11."),
            D("The Deubiquitylase OTUB1 Mediates Ferroptosis via Stabilization of SLC7A11", "OTUB1 binds SLC7A11."),
            D("HIF-1α drives resistance to ferroptosis by activating SLC1A1", "HIF-1α induces SLC1A1.")]
    out, n = kag.check_gene_citations("OTUD1-mediated deubiquitination prevents death [2]. "
                                      "OTUD1 stabilizes SLC7A11 [1]. HIF-1α activates SLC7A11 [3].", docs)
    check("citation guard: OTUD1 attributed to an OTUB1 paper", "not OTUD1" in out, out)
    check("citation guard: SLC7A11 attributed to an SLC1A1 paper", "not SLC7A11" in out, out)
    check("citation guard: correct citation not flagged", n == 2, f"flags: {n}")


def t_extract():
    import graph

    class FakeOllama:
        def __init__(self, host=None, timeout=None):
            pass

        def chat(self, **kw):
            msg = type("M", (), {"content": json.dumps({
                "entities": [{"name": "A", "type": "x", "opis": ""}, {"name": "B", "type": "x", "opis": ""}],  # pl-ok: legacy model key the parser still accepts
                "relations": [["A", "treats", "B", "+", "A  treats\nB in mouse liver.", {"species": "mouse", "dose": " "}],
                              ["B", "shapes", "A", "+", "B shapes A strongly in all tissues."]]})})()
            return type("R", (), {"message": msg})()

    orig, graph.ollama.Client = graph.ollama.Client, FakeOllama
    env = {k: os.environ.pop(k) for k in ("LABAI_GRAPH_MODEL", "LABAI_GRAPH_THINK") if k in os.environ}
    try:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            _, rl, ev = graph.extract("Intro. A treats B in mouse liver. B shapes A.", "test")
        rels = {(a, b): rel for a, rel, b in rl}
        e1, e2 = ev[tuple(rl[0])], ev[tuple(rl[1])]
        check("extraction: verbatim quote kept (whitespace ignored), context kept, empty fields dropped",
              e1["quote"] == "A treats B in mouse liver." and e1["context"] == {"species": "mouse"}, str(e1))
        check("extraction: quote not found in the text is not stored as evidence", e2["quote"] == "", str(e2))
        note = graph._evidence(e1) + graph._evidence(e2)
        check("extraction: source note shows quote, context and missing evidence",
              '> "A treats B in mouse liver."' in note and "species: mouse" in note and "no verbatim evidence" in note, note)
        check("extraction: 'treats' saved with minus", rels.get(("A", "B"), "").endswith("(−)"), str(rels))
        check("extraction: 'shapes' saved without sign", "(" not in rels.get(("B", "A"), "("), str(rels))
    finally:
        graph.ollama.Client = orig
        os.environ.update(env)


def t_queue():
    import queue_runner as q
    qd, qlog, calls = {"items": []}, [], []
    saved = (q._read, q._write, q._log, time.sleep)
    q._read, q._write, q._log, time.sleep = (lambda: qd), (lambda d: None), qlog.append, (lambda s: None)
    try:
        qd["items"] = [{"topic": t, "status": "waiting", "deep": True, "level": "thorough"} for t in "ABC"]
        fails = {"B": 2, "C": 9}

        def fake_research(topic, *a):
            if fails.get(topic, 0) > 0:
                fails[topic] -= 1
                raise RuntimeError("Model not responding (Ollama).")
            return {"n_sources": 1, "report_path": ""}

        q.run_all(fake_research, lambda: None, after=lambda: calls.append(1))
        st = {x["topic"]: x["status"] for x in qd["items"]}
        check("queue: Ollama briefly down -> retry and success", st.get("B") == "done", str(st))
        check("queue: Ollama down for good -> error after retries", st.get("C") == "error", str(st))
        check("queue: graph updated after every successful topic", len(calls) == 2, f"calls: {len(calls)}")
    finally:
        q._read, q._write, q._log, time.sleep = saved


def t_meta():
    c = kag._strip_meta("The graph also suggests that lactate contributes to ferroptosis resistance, "
                        "though direct links are not detailed in the provided passages")
    check("verifier: graph sentence checked without the meta layer",
          c == "lactate contributes to ferroptosis resistance", c)
    c = kag._strip_meta("HIF-1α drives ferroptosis resistance by activating SLC7A11")
    check("verifier: plain sentence unchanged", c == "HIF-1α drives ferroptosis resistance by activating SLC7A11", c)


def t_meta_library():
    c = kag._strip_meta("The library indicates that mitochondrial research focuses on fission, fusion and mitophagy "
                        "in energy production, yet it does not explicitly define a standard unit for density")
    check("verifier: library meta layer stripped (lead and 'yet it does not define' tail)",
          c == "mitochondrial research focuses on fission, fusion and mitophagy in energy production", c)
    c = kag._strip_meta("Fission promotes smaller organelles, but Drp1 loss does not increase density")
    check("verifier: scientific 'but ... does not' clause kept", c.endswith("does not increase density"), c)


def t_metrics():
    import tempfile
    orig = kag.METRICS
    with tempfile.TemporaryDirectory() as d:
        kag.METRICS = Path(d) / "m.jsonl"
        try:
            kag._log_metrics({"q": "test", "seconds": 1})
            kag._log_metrics({"q": "test2", "seconds": 2})
            lines = kag.METRICS.read_text(encoding="utf-8").splitlines()
            check("metrics: every answer appends one line", len(lines) == 2
                  and json.loads(lines[1])["q"] == "test2", str(lines))
        finally:
            kag.METRICS = orig


def t_router():
    import datetime as dt
    import tempfile
    import router
    voc = ["fsp1", "dhodh", "ferroptosis", "senescence", "chemotherapy", "osteoarthritis"]
    emb = lambda xs: [[float(w in x.lower()) for w in voc] for x in xs]  # noqa: E731
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "2026-11-06 - a.md").write_text('---\ntopic: "FSP1 DHODH ferroptosis"\n---\n', encoding="utf-8")
            (p / "2025-10-01 - b.md").write_text('---\ntopic: "senescence chemotherapy"\n---\n', encoding="utf-8")
            for topic, want in [("FSP1 DHODH ferroptosis", "kag"), ("senescence chemotherapy", "research"),
                                ("osteoarthritis", "research")]:
                r = router.decide(topic, embed=emb, folder=p, today=dt.date(2026, 11, 16), log=False)
                check(f"router (stub): \"{topic}\" -> {want}", r["route"] == want, r["reason"])
    finally:
        router._CACHE.clear()


def t_review_ideas():
    import json as _j
    import tempfile
    import review_ideas as rv
    orig = (rv.REPORTS, rv.COMM, rv.OUT)
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "r.md").write_text(
                '---\ntopic: "senescence and chemoresistance"\n---\n'
                "- **[1] vs [2]** — The two sources disagree on whether the SASP promotes or suppresses "
                "chemotherapy efficacy in solid tumors. _Possible explanation: x_\n"
                "- **[3] vs [4]** — The two sources disagree on whether the SASP suppresses or enhances "
                "tumor immunity via CD8+ T cells.\n", encoding="utf-8")
            rv.REPORTS = p
            disp = rv.disputes(min_pairs=2)
            check("review ideas: recurring dispute grouped", len(disp) == 1 and disp[0]["n_pairs"] == 2,
                  str([(x["anchor"], x["n_pairs"]) for x in disp]))
            check("review ideas: dispute anchor is a symbol, not a generic word",
                  disp and disp[0]["anchor"] == "SASP", str(disp[:1]))
            rv.COMM = p / "c.json"
            rv.COMM.write_text(_j.dumps([{"id": 1, "name": "A", "entities": ["SASP"]},
                                         {"id": 2, "name": "B", "entities": ["GPX4"]}]), encoding="utf-8")
            N = {"x": {"name": "NRF2", "docs": [1, 2, 3]}, "s": {"name": "SASP", "docs": [1]},
                 "g": {"name": "GPX4", "docs": [1]}, "h": {"name": "hub", "docs": list(range(50))}}
            g = {"nodes": N, "edges": {"x": {"s": 1, "g": 1}, "h": {k: 1 for k in N}}}
            br = rv.bridges(g, min_docs=2, max_degree=3)
            check("review ideas: bridge links two areas, hub rejected",
                  [b["entity"] for b in br] == ["NRF2"], str([b["entity"] for b in br]))
            sat = rv.saturation("x", [lambda q: [{"title": "A comprehensive review of x", "year": "2025"},
                                                 {"title": "Original research on x", "year": "2025"},
                                                 {"title": "An old review of x", "year": "2010"}]])
            check("review ideas: saturation counts only recent reviews", len(sat) == 1, str(sat))
            rv.OUT = p / "out.jsonl"
            bad = rv.propose(disp[0], None, [], [], lambda q: "not json at all")
            check("review ideas: bad model reply creates no proposal", bad is None, str(bad))
    finally:
        rv.REPORTS, rv.COMM, rv.OUT = orig


def t_graph_only():
    docs = [{"title": "Olaparib", "year": "2024", "chunks": ["Olaparib represses SLC7A11 in ovarian cancer."]}]
    text = "Olaparib cures every cancer in all humans [1], and NOX4 drives ROS (graph only)."
    orig = kag._llm
    seen = []
    kag._llm = lambda prompt, **k: seen.append(prompt) or '{"S1": {"verdict": "no", "missing": "cures"}}'
    try:
        out, n, rep = kag.verify_sentences(text, docs, lambda m: None)
        check("verifier: cited part of a 'graph only' sentence is still checked", n == 1 and "⚠" in out, out)
        check("verifier: the 'graph only' clause is not sent as a claim",
              seen and "NOX4" not in seen[0].split("CLAIMS")[-1], seen[0][-300:] if seen else "no call")
    finally:
        kag._llm = orig


def t_verify_fail_closed():
    docs = [{"title": "Olaparib and ferroptosis", "year": "2024",
             "chunks": ["Olaparib induces ferroptosis in ovarian cancer cells."]}]
    text = ("Olaparib induces ferroptosis in ovarian cancer cells [1]. "
            "Olaparib also blocks GPX4 in every tumour type [1]. "
            "Olaparib cures all ovarian cancers in humans [1].")
    orig = kag._llm
    try:
        kag._llm = lambda *a, **k: ('{"S1": {"verdict": "yes"}, "S2": {"verdict": "no", "missing": "GPX4"},'
                                    ' "S3": {"verd')
        out, n, rep = kag.verify_sentences(text, docs, lambda m: None)
        check("verifier: truncated S3 verdict -> (unverified), not 'yes'",
              "humans [1] (unverified)." in out and rep[2]["verdict"] == "unchecked", out)
        check("verifier: 'no' still gives ⚠", n == 1 and "type [1] ⚠ (not in source: GPX4)." in out, out)
        kag._llm = lambda *a, **k: '{"s1": "unsupported", "S2": "maybe", "S3": {"verdict": "yes"}}'
        out, n, rep = kag.verify_sentences(text, docs, lambda m: None)
        check("verifier: 'unsupported' (lowercase key) -> ⚠", n == 1 and "cells [1] ⚠." in out, out)
        check("verifier: unknown verdict -> (unverified)", "type [1] (unverified)." in out, out)

        def boom(*a, **k):
            raise TimeoutError("test")
        kag._llm = boom
        out, n, rep = kag.verify_sentences(text, docs, lambda m: None)
        check("verifier: model error -> explicit note that verification did not run",
              "NOT performed" in out and len(rep) == 3 and all(r["verdict"] == "unchecked" for r in rep), out)
    finally:
        kag._llm = orig


def t_verify_uncited():
    docs = [{"title": "Olaparib and ferroptosis", "year": "2024",
             "chunks": ["Olaparib induces ferroptosis in ovarian cancer cells."]}]
    text = ("Olaparib induces ferroptosis in ovarian cancer cells [1]. "
            "This effect was also confirmed in patients in a large phase III trial. "
            "The library does not address dosing in children.")
    seen = []
    orig = kag._llm
    try:
        kag._llm = lambda p, **k: (seen.append(p), '{"S1": {"verdict": "yes"}, '
                                   '"S2": {"verdict": "no", "missing": "phase III trial"}}')[1]
        out, n, rep = kag.verify_sentences(text, docs, lambda m: None)
    finally:
        kag._llm = orig
    check("verifier: uncited factual sentence checked against the neighbouring passage",
          "has no citation; check it against [1]" in seen[0] and n == 1
          and "trial ⚠ (no citation, not in the passages: phase III trial)." in out, out)
    check("verifier: 'library does not address' sentence is not sent for checking",
          "dosing in children" not in seen[0] and rep[-1].get("uncited"), seen[0][-300:])


def t_abstain():
    ok, no, un = {"verdict": "yes"}, {"verdict": "no"}, {"verdict": "unchecked"}
    check("abstain: no passages", kag.should_abstain([], 0)[0])
    check("abstain: nothing confirmed", kag.should_abstain([no, un], 5)[0])
    check("abstain: mostly unsupported", kag.should_abstain([ok, no, no, un], 5)[0])
    check("abstain: half supported still answers", not kag.should_abstain([ok, ok, no, un], 5)[0])
    check("answer prompt asks to mark interpretations and hypotheses",
          "(interpretation)" in kag.ANSWER and "(hypothesis)" in kag.ANSWER)


def t_report_verify():
    import verify as vm
    orig = vm.check_one
    class R:
        def __init__(self, c):
            self.message = type("M", (), {"content": c})()

    class FakeOllama:
        def __init__(self, host=None, **kw):
            pass

        def chat(self, **kw):
            return R(reply[0])
    reply = ['{"supported": "partial", "reason": "in vitro only"}']
    seen_prompt = []
    FakeOllama.chat = lambda self, **kw: (seen_prompt.append(kw["messages"][0]["content"]), R(reply[0]))[1]
    o = vm.ollama.Client
    vm.ollama.Client = FakeOllama
    try:
        r = vm.check_one("Claim long enough to be checked [1].", {1: ({"title": "t", "year": ""}, "x")})
        check("report: verdict 'partial' -> ⚠ with reason", r == (False, "in vitro only"), str(r))
        reply[0] = '{"pokrycie": "częściowo", "powod": "in vitro only"}'  # pl-ok: legacy reply keys/verdict
        r = vm.check_one("Claim long enough to be checked [1].", {1: ({"title": "t", "year": ""}, "x")})
        check("report: legacy reply keys and verdict still parsed -> ⚠ with reason",
              r == (False, "in vitro only"), str(r))
        paper = ("Introduction about cancer in general. " * 40 + "We found that olaparib induced "
                 "lipid peroxidation and ferroptosis in OVCAR8 cells. " + "Unrelated methods text. " * 40)
        vm.check_one("Olaparib induces ferroptosis in OVCAR8 cells [1].",
                     {1: ({"title": "t", "year": "", "_text": paper}, "summary")})
        check("report: verification sees the original text, not only the model summary",
              "ORIGINAL TEXT" in seen_prompt[-1] and "induced lipid peroxidation" in seen_prompt[-1],
              seen_prompt[-1][:300])
        ex = vm.excerpts(paper, "olaparib ferroptosis OVCAR8", n=1)
        check("report: excerpt picks the matching passage", "ferroptosis in OVCAR8" in ex, ex[:200])
    finally:
        vm.ollama.Client = o
    seq = iter([(True, ""), (False, "different drug"), (None, "not checked: TimeoutError")])
    vm.check_one = lambda s, src: next(seq)
    md = ("# T\n\nOlaparib induces ferroptosis in ovarian cancer cells [1]. "
          "Olaparib cures every ovarian cancer in all patients [1]. "
          "Third sentence that the model could not check at all [1].\n")
    try:
        out, st = vm.verify(md, [({"title": "t", "year": ""}, "x", 3)], lambda m: None)
        check("report: unchecked sentence marked and not counted as checked",
              "at all [1] (unverified)" in out and st == {"checked": 2, "unsupported": 1, "unverified": 1},
              f"{st} {out[-300:]}")
        check("report: verification lists go into the report (before the bibliography)",
              "## Claims requiring verification" in out and "## Claims NOT verified" in out, out[-300:])
    finally:
        vm.check_one = orig


def t_calc():
    import tools as tl
    bad = tl.sympy_calc("__import__('os').getpid()")
    check("calculator: Python code rejected", "error" in bad, str(bad))
    orig, tl.CALC_TIMEOUT = tl.CALC_TIMEOUT, 6
    try:
        hang = tl.sympy_calc("9**Abs(9**9)")
        check("calculator: expensive computation aborted, service does not hang", "aborted" in hang.get("error", ""),
              str(hang))
    finally:
        tl.CALC_TIMEOUT = orig
    ok = tl.sympy_calc("x**2-4=0")
    check("calculator: equation still solved", ok.get("result") == ["-2", "2"], str(ok))
    ok = tl.sympy_calc("(3^2+4^2)^0.5")
    check("calculator: constant powers evaluated", ok.get("result_num", "").startswith("5.0"), str(ok))


def t_queue_recover():
    import queue_runner as q
    qd = {"items": [{"topic": "A", "status": "running"}, {"topic": "B", "status": "done"}]}
    saved = (q._read, q._write, q._log)
    q._read, q._write, q._log = (lambda: qd), (lambda d: None), (lambda m: None)
    try:
        n = q.recover()
        check("queue: topic interrupted by restart returns to 'waiting'",
              n == 1 and [x["status"] for x in qd["items"]] == ["waiting", "done"], str(qd))
    finally:
        q._read, q._write, q._log = saved


def t_atomic():
    import contextlib
    import io
    import tempfile
    import atomic
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.json"
        atomic.write_json(p, {"a": 1})
        check("state: write and read", atomic.read_json(p, {}) == {"a": 1} and len(list(Path(d).iterdir())) == 1)
        p.write_text("{brok", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            r = atomic.read_json(p, {"items": []})
        check("state: corrupt file moved aside, not overwritten",
              r == {"items": []} and not p.exists() and len(list(Path(d).glob("s.json.corrupt-*"))) == 1)
        q = Path(d) / "q.json"
        q.write_bytes('{"items": [{"topic": "\u00e9'.encode("utf-8")[:-1])     # truncated UTF-8 character
        with contextlib.redirect_stdout(io.StringIO()):
            r = atomic.read_json(q, {"items": []})
        check("state: file cut mid UTF-8 character also moved aside", r == {"items": []} and not q.exists())


def t_merge_norm():
    import graph_merge as gm
    check("graph merge: Greek letters kept (IL-1α ≠ IL-1β)", gm.norm("IL-1α") != gm.norm("IL-1β"))
    check("graph merge: K+, Δψm, Ψ are not noise", all(len(gm.norm(x)) >= 2 for x in ("K+", "Δψm", "Ψ")))
    check("graph merge: 'Na K ATPase' keeps Na", gm.norm("Na K ATPase") == "na k atpase", gm.norm("Na K ATPase"))
    check("graph merge: TNF-α = TNF-alpha, IL-1α ≠ IL-1β, TNF ≠ TNF-α",
          not gm._distinguishing("TNF-α", "TNF-alpha") and gm._distinguishing("IL-1α", "IL-1β")
          and gm._distinguishing("TNF", "TNF-α") and not gm._distinguishing("β-catenin", "beta-catenin"))


def t_graph_conflict():
    import tempfile
    import graph
    old = (kag.NOTES, kag.SOURCES, dict(kag._G))
    with tempfile.TemporaryDirectory() as d:
        n, s = Path(d) / "graf", Path(d) / "src"
        n.mkdir(); s.mkdir()
        (n / "AMPK.md").write_text("# AMPK\n\n## Links\n- activates (+) → [[ULK1|ULK1]]\n"
                                   "- activates (+) → [[PGC1A|PGC1A]]\n\n## Sources\n- [[Paper one]]\n"
                                   "- [[RAPORT ferroptosis]]\n", encoding="utf-8")  # pl-ok
        (n / "ULK1.md").write_text("# ULK1\n\n## Links\n- [[AMPK|AMPK]] → inhibits (−)\n", encoding="utf-8")
        (n / "PGC1A.md").write_text("# PGC1A\n", encoding="utf-8")
        kag.NOTES, kag.SOURCES = n, s
        kag._G.update(data=None, t=0)
        try:
            g = kag.load_graph(max_age=0)
        finally:
            kag.NOTES, kag.SOURCES = old[0], old[1]
            kag._G.clear(); kag._G.update(old[2])
    lab = g["edges"]["AMPK"]["ULK1"]
    check("graph: opposite effects kept as a contested edge, not overwritten",
          ("AMPK", "ULK1") in g["conflict"] and "activates" in lab and "inhibits" in lab
          and kag.edge_sign(g, "AMPK", "ULK1") is None, lab)
    check("graph: uncontested signed edge unchanged",
          kag.edge_sign(g, "AMPK", "PGC1A") == 1 and ("AMPK", "PGC1A") not in g["conflict"])
    check("graph: AI report notes are not used as sources", g["nodes"]["AMPK"]["docs"] == ["Paper one"],
          g["nodes"]["AMPK"]["docs"])
    logs = []
    r = graph.process_file(Path(d) / "x.md", {"title": "REPORT x", "kind": "report"}, logs.append)
    check("graph: extraction refuses AI reports", r == 0 and "Skipped" in logs[0], logs)


for name, fn in [("graph conflicts", t_graph_conflict), ("verifier: graph only", t_graph_only), ("verifier: missing verdict", t_verify_fail_closed), ("verifier: uncited", t_verify_uncited), ("abstention", t_abstain), ("report verification", t_report_verify),
                 ("calculator", t_calc), ("queue after restart", t_queue_recover), ("state saving", t_atomic),
                 ("graph merge", t_merge_norm), ("review ideas", t_review_ideas), ("router", t_router),
                 ("metrics", t_metrics), ("meta layer", t_meta), ("meta layer: library", t_meta_library), ("relation signs", t_signs),
                 ("verdict recovery", t_verdicts), ("gap guard", t_gaps),
                 ("citation guard", t_citations), ("graph extraction", t_extract), ("queue", t_queue)]:
    try:
        fn()
    except Exception as e:
        check(f"{name}: test could not run", False, repr(e))

if "--cases" in sys.argv:
    print("== 3. Regression on saved cases (with the model) ==")
    ef = CASES / "expect.json"
    exp = json.loads(ef.read_text(encoding="utf-8")) if ef.exists() else {}
    if not exp:
        print("  (no expectations in data/cases/expect.json)")
    for key, rules in exp.items():
        if key.startswith("_"):
            continue
        files = sorted(CASES.glob(f"*{key}*.json"))
        if not files:
            check(f"{key}: case file", False, "not found - save it with kagsave")
            continue
        c = json.loads(files[-1].read_text(encoding="utf-8"))
        t0 = time.time()
        text = kag.verify_sentences(c["answer_raw"], c["docs"], lambda m: None)[0]
        text = kag.check_gene_citations(text, c["docs"])[0]
        sents = re.split(r"(?<=[.!?])\s+", text)

        def look(sub):
            hit = [s for s in sents if sub.lower() in s.lower()]
            return bool(hit), any("⚠" in s for s in hit)

        for sub in rules.get("flag", []):
            found, f = look(sub)
            check(f"{key}: ⚠ on \"{sub[:45]}...\"", found and f, "sentence missing" if not found else "no ⚠")
        for sub in rules.get("no_flag", []):
            found, f = look(sub)
            check(f"{key}: no ⚠ on \"{sub[:45]}...\"", found and not f, "sentence missing" if not found else "has ⚠")
        for sub in rules.get("todo_no_flag", []):
            found, f = look(sub)
            print(f"  {'FIXED' if found and not f else 'KNOWN'} {key}: (known problem) no ⚠ on \"{sub[:45]}...\"")
        for sub in rules.get("todo_flag", []):
            found, f = look(sub)
            print(f"  {'FIXED' if found and f else 'KNOWN'} {key}: (known problem) ⚠ on \"{sub[:45]}...\"")
        print(f"       ({round(time.time() - t0)} s)")
    routes = exp.get("_router", {})
    if routes:
        print("== 4. Research/KAG router (with the embedding model) ==")
        import router
        for want in ("kag", "research"):
            for topic in routes.get(want, []):
                d = router.decide(topic, log=False)
                check(f"router: \"{topic[:45]}...\" -> {want}", d["route"] == want,
                      f"got {d['route']} (similarity {d.get('sim')})")

print(f"\nResult: {len(OK)} OK, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
