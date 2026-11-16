import json
import time
from pathlib import Path
import kag
c = json.loads((Path.home() / "labai" / "data" / "kag_last.json").read_text(encoding="utf-8"))
assert c.get("prompt"), "brak promptu w przypadku - najpierw zadaj pytanie /kag po restarcie"
for k, think in enumerate((False, True, False, True), 1):
    t0 = time.time()
    try:
        txt = kag._llm(c["prompt"], num_predict=4000 if think else 900, timeout=600, think=think)
    except Exception as e:
        txt = f"(błąd: {type(e).__name__})"
    if not txt.strip():
        txt = "(PUSTA ODPOWIEDŹ - myślenie zużyło cały budżet tokenów)"
    print(f"\n===== {k}. {'Z MYŚLENIEM' if think else 'BEZ MYŚLENIA'} - {round(time.time() - t0)} s =====\n{txt}",
          flush=True)
