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

d = Path.home() / "labai" / "data" / "cases"
a, b = sorted(d.glob("*przed-kolejka*"))[-1], sorted(d.glob("*po-kolejce*"))[-1]  # pl-ok: names of saved case files (before/after queue)
A, B = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
def cited(c):
    nums = {int(x) for x in re.findall(r"\[(\d+)\]", c["answer_raw"])}
    return {c["docs"][n - 1]["title"][:90] for n in nums if n <= len(c["docs"])}
ca, cb = cited(A), cited(B)
print(f"cited papers: before {len(ca)}, after {len(cb)}")
print("new in the answer:"); [print("  +", t) for t in sorted(cb - ca)]
print("gone:"); [print("  -", t) for t in sorted(ca - cb)]
bad = lambda c: sum(1 for r in c["verification"] if mark(r["verdict"]) == "⚠")  # noqa: E731
print(f"sentences with ⚠: before {bad(A)}/{len(A['verification'])}, after {bad(B)}/{len(B['verification'])}")
