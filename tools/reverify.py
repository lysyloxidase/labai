import json
import re
from pathlib import Path


def mark(verdict):
    """⚠ / ✓ / ? (not checked) - same rules as kag.verdict_class."""
    v = str(verdict or "").lower().strip()
    if v.startswith(("yes", "supported", "true")):
        return "✓"
    if v.startswith(("no", "partial", "unsupported", "false", "contradict", "insufficient")):
        return "⚠"
    return "?"

c = json.loads((Path.home() / "labai" / "data" / "kag_last.json").read_text(encoding="utf-8"))
print("QUESTION:", c["question"], "\n")
for r in c["verification"]:
    print(f"{mark(r['verdict'])} [{r['verdict']}] {r['claim'][:170]}")
    if r["missing"]:
        print(f"      missing from source: {r['missing']}")
print("\nCITED PASSAGES (beginning):")
for n in sorted({int(x) for x in re.findall(r"\[(\d+)\]", c["answer_raw"])}):
    if n <= len(c["docs"]):
        d = c["docs"][n - 1]
        print(f"[{n}] {d['title'][:80]}\n    {' '.join(d['chunks'][0].split())[:400]}")
if not c["verification"] or any(r["verdict"] == "unchecked" for r in c["verification"]):
    print("\nRAW VERIFIER REPLY:\n", c.get("verifier_raw", "")[:1500])
