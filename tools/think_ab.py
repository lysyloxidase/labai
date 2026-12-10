import json
import time
from pathlib import Path
import kag
c = json.loads((Path.home() / "labai" / "data" / "kag_last.json").read_text(encoding="utf-8"))
assert c.get("prompt"), "no prompt in the case - ask a /kag question after a restart first"
for k, think in enumerate((False, True, False, True), 1):
    t0 = time.time()
    try:
        txt = kag._llm(c["prompt"], num_predict=4000 if think else 900, timeout=600, think=think)
    except Exception as e:
        txt = f"(error: {type(e).__name__})"
    if not txt.strip():
        txt = "(EMPTY ANSWER - thinking used up the whole token budget)"
    print(f"\n===== {k}. {'WITH THINKING' if think else 'NO THINKING'} - {round(time.time() - t0)} s =====\n{txt}",
          flush=True)
