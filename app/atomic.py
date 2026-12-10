"""Safe writes of state files (queue, graph state, memory).

write_text: first a temporary file in the same directory, then os.replace - an interrupted write
(service restart, OOM, power loss) leaves the old file, never half of the new one.
read_json: missing file -> default value; unreadable file -> moved aside as .corrupt-<time>
(instead of being silently replaced by an empty state on the next write)."""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(path, data, **kw):
    write_text(path, json.dumps(data, ensure_ascii=False, **kw))


def read_json(path, default):
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return default
    # other read errors (e.g. a transient /mnt/c error) propagate: an empty state written later
    # in place of the real one would wipe the queue
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError:                       # JSONDecodeError and UnicodeDecodeError (truncated character)
        bad = path.with_name(f"{path.name}.corrupt-{datetime.now():%Y%m%d-%H%M%S}")
        try:
            os.replace(path, bad)
        except OSError:
            pass
        print(f"WARNING: {path} is unreadable - moved aside as {bad.name}, starting from an empty state",
              flush=True)
        return default
