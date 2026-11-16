#!/usr/bin/env python3
"""Dopisywanie oczekiwan do zestawu regresyjnego. Pokazuje zdania z cytatami z zapisanego przypadku
i pyta, ktore sa zle (musza miec ⚠), a ktore dobre (nie moga miec ⚠). Regula, ktorej system dzis nie
spelnia stabilnie, trafia do znanych problemow (todo) - nie psuje kontroli, a pokaze NAPRAWIONE.
Uzycie:  labai-expect            najnowszy przypadek
         labai-expect nazwa      przypadek z ta nazwa (np. brca1-odwrocone)"""
import json
import re
import sys
from pathlib import Path

HOME = Path.home() / "labai"
CASES = HOME / "data" / "cases"
sys.path.insert(0, str(HOME / "app"))

files = sorted(p for p in CASES.glob("*.json") if p.name != "expect.json")
if len(sys.argv) > 1:
    files = [p for p in files if sys.argv[1] in p.name]
if not files:
    sys.exit("Brak takiego przypadku w data/cases - najpierw zapisz go przez kagsave.")
path = files[-1]
key = re.sub(r"^\d{4}-\d{2}-\d{2}-\d{4}-", "", path.stem)
c = json.loads(path.read_text(encoding="utf-8"))
import kag  # noqa: E402


def marked_now():
    text = kag.verify_sentences(c["answer_raw"], c["docs"], lambda m: None)[0]
    text = kag.check_gene_citations(text, c["docs"])[0]
    return re.split(r"(?<=[.!?])\s+", text)


def probe(s):
    return s.strip().rstrip(".!?").strip()[:60]


print(f"Przypadek: {path.name}\nPytanie:   {c.get('question', '')}\n")
print("Sprawdzam, jak system ocenia te zdania dzisiaj (dwa przebiegi, ok. pół minuty)…")
runs = [marked_now(), marked_now()]
sents = [s for s in re.split(r"(?<=[.!?])\s+", c["answer_raw"]) if re.search(r"\[\d+\]", s)]


def status(s):
    p = probe(s).lower()
    marks = [any("⚠" in x for x in run if p in x.lower()) for run in runs]
    return "⚠" if all(marks) else "✓" if not any(marks) else "~"


st = [status(s) for s in sents]
print("\n[⚠] system dziś oznacza   [✓] nie oznacza   [~] raz tak, raz nie\n")
for i, (s, m) in enumerate(zip(sents, st), 1):
    print(f"{i:2d}. [{m}] {s[:220]}\n")


def ask(q):
    raw = input(q).replace(",", " ").split()
    return sorted({int(x) for x in raw if x.isdigit() and 1 <= int(x) <= len(sents)})


bad = ask("Numery zdań BŁĘDNYCH (muszą mieć ⚠), np. 2 5 - Enter, jeśli żadne: ")
good = ask("Numery zdań POPRAWNYCH (nie mogą mieć ⚠) - Enter, jeśli żadne: ")
ef = CASES / "expect.json"
exp = json.loads(ef.read_text(encoding="utf-8")) if ef.exists() else {}
r = exp.setdefault(key, {})
added = []
for nums, want, rule, todo in [(bad, "⚠", "flag", "todo_flag"), (good, "✓", "no_flag", "todo_no_flag")]:
    for n in nums:
        p = probe(sents[n - 1])
        slot = rule if st[n - 1] == want else todo
        if p not in r.setdefault(slot, []):
            r[slot].append(p)
            added.append((n, slot))
ef.write_text(json.dumps(exp, ensure_ascii=False, indent=1), encoding="utf-8")
names = {"flag": "pilnowane - musi mieć ⚠", "no_flag": "pilnowane - bez ⚠",
         "todo_flag": "znany problem - system tego błędu jeszcze nie łapie",
         "todo_no_flag": "znany problem - fałszywy alarm"}
print()
for n, slot in added:
    print(f"  zdanie {n}: {names[slot]}")
print(f"\nZapisano w {ef.name} pod nazwą '{key}'. Sprawdzenie: labai-check --cases")
