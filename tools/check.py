#!/usr/bin/env python3
"""LabAI - polecenie kontrolne (harness): skladnia, testy deterministyczne, regresja na przypadkach.
Uzycie:  python3 ~/labai/tools/check.py           szybko, bez modelu (po kazdej zmianie kodu)
         python3 ~/labai/tools/check.py --cases   + regresja z modelem na zapisanych przypadkach"""
import ast
import json
import os
import re
import sys
import time
from pathlib import Path

HOME = Path.home() / "labai"
APP, CASES = HOME / "app", HOME / "data" / "cases"
WIN = Path("/mnt/c/Users/<użytkownik>/labai/labai_win.py")
sys.path.insert(0, str(APP))
OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  {'OK  ' if cond else 'BŁĄD'} {name}" + (f"  — {detail[:160]}" if detail and not cond else ""))


print("== 1. Składnia ==")
for f in sorted(APP.glob("*.py")) + ([WIN] if WIN.exists() else []):
    try:
        ast.parse(f.read_text(encoding="utf-8"))
        check(f.name, True)
    except SyntaxError as e:
        check(f.name, False, f"linia {e.lineno}: {e.msg}")

print("== 2. Testy deterministyczne (bez modelu) ==")
try:
    import kag
except Exception as e:
    check("import kag", False, repr(e))
    print(f"\nWynik: {len(OK)} OK, {len(FAIL)} błędów")
    sys.exit(1)


def t_signs():
    for phrase, model, want in [("treats", 1, -1), ("shapes", 1, None), ("encompasses", 1, None),
                                ("negatively regulates", 1, -1), ("upregulates", -1, 1),
                                ("protects against", 1, -1), ("produces", 1, 1), ("binds", None, None)]:
        got = kag.fix_sign(phrase, model)
        check(f"znak: '{phrase}' (model {model}) -> {want}", got == want, f"jest {got}")


def t_verdicts():
    r = kag._parse_verdicts('{"S1": {"verdict": "partial", "missing": "x"}, "S2": {"verdict": "yes"}, "S3": {"verd')
    check("weryfikator: z urwanego JSON-u odzyskane S1 i S2", set(r) == {"S1", "S2"}, str(r))


def t_gaps():
    g = kag.guard_gaps("PARPi represses SLC7A11 [1]. The library does not address how lactate contributes.",
                       ["lactate", "SLC7A11"])
    check("strażnik luk: zdanie o mleczanie oznaczone", "does contain: lactate" in g, g)
    g = kag.guard_gaps("PARPi represses SLC7A11 [1]. The library does not address non-SLC7A11 pathways.",
                       ["lactate", "SLC7A11"])
    check("strażnik luk: 'non-SLC7A11' bez oznaczenia", "⚠" not in g, g)


def t_citations():
    D = lambda t, c: {"title": t, "chunks": [c]}  # noqa: E731
    docs = [D("OTUD1-mediated deubiquitination stabilizes SLC7A11 in hepatocellular carcinoma", "OTUD1 binds SLC7A11."),
            D("The Deubiquitylase OTUB1 Mediates Ferroptosis via Stabilization of SLC7A11", "OTUB1 binds SLC7A11."),
            D("HIF-1α drives resistance to ferroptosis by activating SLC1A1", "HIF-1α induces SLC1A1.")]
    out, n = kag.check_gene_citations("OTUD1-mediated deubiquitination prevents death [2]. "
                                      "OTUD1 stabilizes SLC7A11 [1]. HIF-1α activates SLC7A11 [3].", docs)
    check("strażnik cytatów: OTUD1 przypisane pracy o OTUB1", "not OTUD1" in out, out)
    check("strażnik cytatów: SLC7A11 przypisane pracy o SLC1A1", "not SLC7A11" in out, out)
    check("strażnik cytatów: poprawny cytat bez oznaczenia", n == 2, f"oznaczeń: {n}")


def t_extract():
    import graph

    class FakeOllama:
        def __init__(self, host=None, timeout=None):
            pass

        def chat(self, **kw):
            msg = type("M", (), {"content": json.dumps({
                "entities": [{"name": "A", "type": "x", "opis": ""}, {"name": "B", "type": "x", "opis": ""}],
                "relations": [["A", "treats", "B", "+"], ["B", "shapes", "A", "+"]]})})()
            return type("R", (), {"message": msg})()

    orig, graph.ollama.Client = graph.ollama.Client, FakeOllama
    env = {k: os.environ.pop(k) for k in ("LABAI_GRAPH_MODEL", "LABAI_GRAPH_THINK") if k in os.environ}
    try:
        rels = {(a, b): rel for a, rel, b in graph.extract("A treats B. B shapes A.", "test")[1]}
        check("ekstrakcja: 'treats' zapisane z minusem", rels.get(("A", "B"), "").endswith("(−)"), str(rels))
        check("ekstrakcja: 'shapes' zapisane bez znaku", "(" not in rels.get(("B", "A"), "("), str(rels))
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
        check("kolejka: chwilowy brak Ollamy -> ponowienie i sukces", st.get("B") == "done", str(st))
        check("kolejka: trwały brak Ollamy -> błąd po ponowieniach", st.get("C") == "error", str(st))
        check("kolejka: graf aktualizowany po każdym udanym temacie", len(calls) == 2, f"wywołań: {len(calls)}")
    finally:
        q._read, q._write, q._log, time.sleep = saved


def t_meta():
    c = kag._strip_meta("The graph also suggests that lactate contributes to ferroptosis resistance, "
                        "though direct links are not detailed in the provided passages")
    check("weryfikator: zdanie o grafie sprawdzane bez warstwy meta",
          c == "lactate contributes to ferroptosis resistance", c)
    c = kag._strip_meta("HIF-1α drives ferroptosis resistance by activating SLC7A11")
    check("weryfikator: zwykłe zdanie bez zmian", c == "HIF-1α drives ferroptosis resistance by activating SLC7A11", c)


def t_metrics():
    import tempfile
    orig = kag.METRICS
    with tempfile.TemporaryDirectory() as d:
        kag.METRICS = Path(d) / "m.jsonl"
        try:
            kag._log_metrics({"q": "test", "seconds": 1})
            kag._log_metrics({"q": "test2", "seconds": 2})
            lines = kag.METRICS.read_text(encoding="utf-8").splitlines()
            check("pomiary: każda odpowiedź dopisuje jeden wiersz", len(lines) == 2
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
                check(f"przełącznik (atrapa): „{topic}” -> {want}", r["route"] == want, r["reason"])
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
            check("propozycje: powtarzający się spór zgrupowany", len(disp) == 1 and disp[0]["n_pairs"] == 2,
                  str([(x["anchor"], x["n_pairs"]) for x in disp]))
            check("propozycje: kotwicą sporu jest symbol, nie słowo ogólne",
                  disp and disp[0]["anchor"] == "SASP", str(disp[:1]))
            rv.COMM = p / "c.json"
            rv.COMM.write_text(_j.dumps([{"id": 1, "name": "A", "entities": ["SASP"]},
                                         {"id": 2, "name": "B", "entities": ["GPX4"]}]), encoding="utf-8")
            N = {"x": {"name": "NRF2", "docs": [1, 2, 3]}, "s": {"name": "SASP", "docs": [1]},
                 "g": {"name": "GPX4", "docs": [1]}, "h": {"name": "hub", "docs": list(range(50))}}
            g = {"nodes": N, "edges": {"x": {"s": 1, "g": 1}, "h": {k: 1 for k in N}}}
            br = rv.bridges(g, min_docs=2, max_degree=3)
            check("propozycje: pomost łączy dwa obszary, hub odrzucony",
                  [b["entity"] for b in br] == ["NRF2"], str([b["entity"] for b in br]))
            sat = rv.saturation("x", [lambda q: [{"title": "A comprehensive review of x", "year": "2025"},
                                                 {"title": "Original research on x", "year": "2025"},
                                                 {"title": "An old review of x", "year": "2010"}]])
            check("propozycje: nasycenie liczy tylko świeże przeglądy", len(sat) == 1, str(sat))
            rv.OUT = p / "out.jsonl"
            bad = rv.propose(disp[0], None, [], [], lambda q: "nie jest json")
            check("propozycje: zła odpowiedź modelu nie tworzy propozycji", bad is None, str(bad))
    finally:
        rv.REPORTS, rv.COMM, rv.OUT = orig


for name, fn in [("propozycje przeglądów", t_review_ideas), ("przełącznik", t_router), ("pomiary", t_metrics), ("warstwa meta", t_meta), ("znaki relacji", t_signs), ("odzyskiwanie werdyktów", t_verdicts),
                 ("strażnik luk", t_gaps),
                 ("strażnik cytatów", t_citations), ("ekstrakcja grafu", t_extract), ("kolejka", t_queue)]:
    try:
        fn()
    except Exception as e:
        check(f"{name}: test nie mógł się wykonać", False, repr(e))

if "--cases" in sys.argv:
    print("== 3. Regresja na zapisanych przypadkach (z modelem) ==")
    ef = CASES / "expect.json"
    exp = json.loads(ef.read_text(encoding="utf-8")) if ef.exists() else {}
    if not exp:
        print("  (brak oczekiwań w data/cases/expect.json)")
    for key, rules in exp.items():
        if key.startswith("_"):
            continue
        files = sorted(CASES.glob(f"*{key}*.json"))
        if not files:
            check(f"{key}: plik przypadku", False, "nie znaleziono - zapisz go przez kagsave")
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
            check(f"{key}: ⚠ przy „{sub[:45]}…”", found and f, "brak zdania" if not found else "brak ⚠")
        for sub in rules.get("no_flag", []):
            found, f = look(sub)
            check(f"{key}: bez ⚠ przy „{sub[:45]}…”", found and not f, "brak zdania" if not found else "jest ⚠")
        for sub in rules.get("todo_no_flag", []):
            found, f = look(sub)
            print(f"  {'NAPRAWIONE' if found and not f else 'ZNANY     '} {key}: (znany problem) bez ⚠ przy „{sub[:45]}…”")
        for sub in rules.get("todo_flag", []):
            found, f = look(sub)
            print(f"  {'NAPRAWIONE' if found and f else 'ZNANY     '} {key}: (znany problem) ⚠ przy „{sub[:45]}…”")
        print(f"       ({round(time.time() - t0)} s)")
    routes = exp.get("_router", {})
    if routes:
        print("== 4. Przełącznik research/KAG (z modelem embeddingów) ==")
        import router
        for want in ("kag", "research"):
            for topic in routes.get(want, []):
                d = router.decide(topic, log=False)
                check(f"przełącznik: „{topic[:45]}…” -> {want}", d["route"] == want,
                      f"jest {d['route']} (podobieństwo {d.get('sim')})")

print(f"\nWynik: {len(OK)} OK, {len(FAIL)} błędów")
sys.exit(1 if FAIL else 0)
