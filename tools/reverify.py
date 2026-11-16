import json
import re
from pathlib import Path
c = json.loads((Path.home() / "labai" / "data" / "kag_last.json").read_text(encoding="utf-8"))
print("PYTANIE:", c["question"], "\n")
for r in c["verification"]:
    mark = "⚠" if r["verdict"].startswith(("no", "partial")) else "✓"
    print(f"{mark} [{r['verdict']}] {r['claim'][:170]}")
    if r["missing"]:
        print(f"      brak w źródle: {r['missing']}")
print("\nCYTOWANE FRAGMENTY (początek):")
for n in sorted({int(x) for x in re.findall(r"\[(\d+)\]", c["answer_raw"])}):
    if n <= len(c["docs"]):
        d = c["docs"][n - 1]
        print(f"[{n}] {d['title'][:80]}\n    {' '.join(d['chunks'][0].split())[:400]}")
if not c["verification"]:
    print("\nSUROWA ODPOWIEDŹ WERYFIKATORA:\n", c.get("verifier_raw", "")[:1500])
