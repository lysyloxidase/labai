import json
import re
from pathlib import Path
d = Path.home() / "labai" / "data" / "cases"
a, b = sorted(d.glob("*przed-kolejka*"))[-1], sorted(d.glob("*po-kolejce*"))[-1]
A, B = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
def cited(c):
    nums = {int(x) for x in re.findall(r"\[(\d+)\]", c["answer_raw"])}
    return {c["docs"][n - 1]["title"][:90] for n in nums if n <= len(c["docs"])}
ca, cb = cited(A), cited(B)
print(f"cytowanych prac: przed {len(ca)}, po {len(cb)}")
print("nowe w odpowiedzi:"); [print("  +", t) for t in sorted(cb - ca)]
print("zniknęły:"); [print("  -", t) for t in sorted(ca - cb)]
bad = lambda c: sum(1 for r in c["verification"] if r["verdict"].startswith(("no", "partial")))
print(f"zdania z ⚠: przed {bad(A)}/{len(A['verification'])}, po {bad(B)}/{len(B['verification'])}")
