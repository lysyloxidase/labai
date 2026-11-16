import json
from pathlib import Path
import kag
c = json.loads((Path.home() / "labai" / "data" / "kag_last.json").read_text(encoding="utf-8"))
_, n, rep = kag.verify_sentences(c["answer_raw"], c["docs"], print)
old = {r["claim"][:80]: r["verdict"] for r in c["verification"]}
print()
for r in rep:
    was = old.get(r["claim"][:80], "?")
    bad_now, bad_was = r["verdict"].startswith(("no", "partial")), was.startswith(("no", "partial"))
    print(f"{'⚠' if bad_now else '✓'} teraz [{r['verdict']}] wcześniej [{was}]"
          f"{'   <-- ZMIANA' if bad_now != bad_was else ''}  {r['claim'][:110]}")
    if r["missing"]:
        print(f"      brak: {r['missing']}")
