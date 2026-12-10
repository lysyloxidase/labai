import json
from pathlib import Path
import kag
c = json.loads((Path.home() / "labai" / "data" / "kag_last.json").read_text(encoding="utf-8"))
_, n, rep = kag.verify_sentences(c["answer_raw"], c["docs"], print)
old = {r["claim"][:80]: r["verdict"] for r in c["verification"]}
print()
for r in rep:
    was = old.get(r["claim"][:80], "?")
    sym = {"flag": "⚠", "ok": "✓", "unchecked": "?"}
    now_c, was_c = kag.verdict_class(r["verdict"]), kag.verdict_class(was)
    print(f"{sym[now_c]} now [{r['verdict']}] before [{was}]"
          f"{'   <-- CHANGED' if now_c != was_c else ''}  {r['claim'][:110]}")
    if r["missing"]:
        print(f"      missing: {r['missing']}")
