#!/usr/bin/env python3
"""Add expectations to the regression set. Shows the cited sentences of a saved case and asks
which are wrong (must have ⚠) and which are right (must not have ⚠). A rule the system does not yet
meet reliably goes to known problems (todo) - it does not break the check, and later shows FIXED.
Usage:  labai-expect            newest case
        labai-expect NAME       case whose file name contains NAME (e.g. brca1-reversed)"""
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
    sys.exit("No such case in data/cases - save it first with kagsave.")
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


print(f"Case:     {path.name}\nQuestion: {c.get('question', '')}\n")
print("Checking how the system rates these sentences today (two runs, about half a minute)...")
runs = [marked_now(), marked_now()]
sents = [s for s in re.split(r"(?<=[.!?])\s+", c["answer_raw"]) if re.search(r"\[\d+\]", s)]


def status(s):
    p = probe(s).lower()
    marks = [any("⚠" in x for x in run if p in x.lower()) for run in runs]
    return "⚠" if all(marks) else "✓" if not any(marks) else "~"


st = [status(s) for s in sents]
print("\n[⚠] flagged today   [✓] not flagged   [~] flagged in one run only\n")
for i, (s, m) in enumerate(zip(sents, st), 1):
    print(f"{i:2d}. [{m}] {s[:220]}\n")


def ask(q):
    raw = input(q).replace(",", " ").split()
    return sorted({int(x) for x in raw if x.isdigit() and 1 <= int(x) <= len(sents)})


bad = ask("Numbers of WRONG sentences (must have ⚠), e.g. 2 5 - Enter if none: ")
good = ask("Numbers of CORRECT sentences (must not have ⚠) - Enter if none: ")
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
names = {"flag": "guarded - must have ⚠", "no_flag": "guarded - no ⚠",
         "todo_flag": "known problem - the system does not catch this error yet",
         "todo_no_flag": "known problem - false alarm"}
print()
for n, slot in added:
    print(f"  sentence {n}: {names[slot]}")
print(f"\nSaved in {ef.name} under '{key}'. To check: labai-check --cases")
