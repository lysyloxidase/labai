"""Research queue: topics entered in the evening, reports in the morning."""
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import atomic

QUEUE = Path.home() / "labai" / "data" / "queue.json"
LOGF = Path.home() / "labai" / "data" / "queue.log"
_LOCK = threading.Lock()


def _read():
    d = atomic.read_json(QUEUE, {"items": []})
    return d if isinstance(d, dict) and isinstance(d.get("items"), list) else {"items": []}


def _write(d):
    atomic.write_json(QUEUE, d, indent=1)


def recover():
    """A topic interrupted mid-run ('running') goes back to 'waiting'. Call only when the queue is
    certainly not running: in labai_service on /queue/start, when QSTATE['running'] is False."""
    with _LOCK:
        d = _read()
        back = [x for x in d["items"] if x.get("status") == "running"]
        for x in back:
            x["status"] = "waiting"
            x["interrupted"] = datetime.now().isoformat(timespec="minutes")
        if back:
            _write(d)
            _log(f"RECOVERED after restart: {len(back)} interrupted topic(s) back to waiting")
    return len(back)


def add(topic, level="overnight", deep=True):
    with _LOCK:
        d = _read()
        norm = " ".join(topic.lower().split())
        if any(" ".join(x["topic"].lower().split()) == norm
               and x["status"] in ("waiting", "running") for x in d["items"]):
            return len(d["items"])      # already queued
        d["items"].append({"topic": topic, "level": level, "deep": deep,
                           "status": "waiting", "added": datetime.now().isoformat(timespec="minutes")})
        _write(d)
    return len(d["items"])


def listing():
    with _LOCK:
        return _read()["items"]


def clear_done():
    with _LOCK:
        d = _read()
        n = len(d["items"])
        d["items"] = [x for x in d["items"] if x["status"] in ("waiting", "running")]
        _write(d)
    return n - len(d["items"])


def _log(msg):
    LOGF.parent.mkdir(parents=True, exist_ok=True)
    with LOGF.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}  {msg}\n")


def run_all(run_fn, get_index, stop_flag=None, after=None):
    """Works through the queue one topic at a time. run_fn = research.run; after = graph update
    after each successful topic (in the same thread, so the next research does not compete for the GPU)."""
    while True:
        with _LOCK:
            d = _read()
            nxt = next((x for x in d["items"] if x["status"] == "waiting"), None)
            if not nxt:
                _write(d)
                return
            nxt["status"] = "running"
            nxt["started"] = datetime.now().isoformat(timespec="minutes")
            _write(d)
        if stop_flag and stop_flag():
            return
        _log(f"START: {nxt['topic']} ({nxt['level']})")
        try:
            res = None
            for attempt in range(1, 4):          # Ollama is sometimes briefly unavailable (e.g. after a restart)
                try:
                    res = run_fn(nxt["topic"], nxt["deep"], 15, get_index(), _log, True, nxt["level"])
                    break
                except Exception as e:
                    if attempt < 3 and ("not responding" in str(e) or "Ollama" in str(e)):
                        _log(f"  Ollama not responding — retry {attempt}/2 in 2 min")
                        time.sleep(120)
                        continue
                    raise
            with _LOCK:
                d = _read()
                for x in d["items"]:
                    if x["topic"] == nxt["topic"] and x["status"] == "running":
                        x["status"] = "done"
                        x["report"] = res.get("report_path", "")
                        x["n_sources"] = res.get("n_sources", 0)
                        x["finished"] = datetime.now().isoformat(timespec="minutes")
                _write(d)
            _log(f"DONE: {nxt['topic']} — {res.get('n_sources')} sources")
            if after:
                _log("Updating knowledge graph…")
                try:
                    after()
                    _log("Knowledge graph updated.")
                except Exception as e:
                    _log(f"  graph update failed: {e!r}")
        except Exception as e:
            with _LOCK:
                d = _read()
                for x in d["items"]:
                    if x["topic"] == nxt["topic"] and x["status"] == "running":
                        x["status"] = "error"
                        x["error"] = repr(e)[:200]
                _write(d)
            _log(f"ERROR: {nxt['topic']} — {e!r}")
        time.sleep(5)
