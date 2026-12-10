"""LabAI memory: conversation log (Obsidian vault), conversation index in Qdrant, user profile."""
import datetime
import json
import re
import threading
from pathlib import Path

import ollama
from qdrant_client import QdrantClient
from llama_index.core import Document, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore

import atomic

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
MEM = Path.home() / "labai" / "vault" / "memory"
CHATS = MEM / "rozmowy"  # pl-ok: existing vault folder name
PROFILE = MEM / "profil.md"  # pl-ok: existing vault file name
PROFILE_PREV = MEM / "profil.poprzedni.md"  # pl-ok: existing vault file name (previous profile)
STATE = MEM / ".state.json"
COLLECTION = "labai_memory"
UPDATE_EVERY = 8

FACTS_HEADING = "## Remembered explicitly"
# headings and title written by older versions; profiles on disk may still use them
OLD_FACTS_HEADING = "## Zapamiętane wprost"  # pl-ok: reads profiles written by older versions
PROFILE_TITLES = ("# User profile", "# Profil")  # pl-ok: "# Profil" reads profiles written by older versions

DEFAULT_PROFILE = """---
tags: [memory, profile]
---
# User profile

## Who they are and what they work on
(filled in automatically from conversations)

## Projects and topics
-

## Working hypotheses and beliefs
-

## Preferences (language, style, answer format)
- Language: English

## Remembered explicitly
-

## Recently
-
"""

_S = {"index": None, "lock": threading.Lock(), "updating": threading.Lock()}


def _index():
    if _S["index"] is None:
        client = QdrantClient(host="localhost", port=6333)
        vs = QdrantVectorStore(client=client, collection_name=COLLECTION,
                               enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25")
        _S["index"] = VectorStoreIndex.from_vector_store(vs)
    return _S["index"]


def _state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {"since_update": 0}


def _save_state(st):
    atomic.write_json(STATE, st)


def load_profile():
    if not PROFILE.exists():
        MEM.mkdir(parents=True, exist_ok=True)
        PROFILE.write_text(DEFAULT_PROFILE, encoding="utf-8")
    return PROFILE.read_text(encoding="utf-8")


def profile_for_prompt(max_chars=3000):
    return re.sub(r"\A---.*?---\s*", "", load_profile(), flags=re.S)[:max_chars]


def _facts_marker(prof):
    """The facts heading line used in this profile (new or old form), or None."""
    for h in (FACTS_HEADING, OLD_FACTS_HEADING):
        if h + "\n" in prof:
            return h + "\n"
    return None


def _facts(prof):
    marker = _facts_marker(prof)
    m = re.search(re.escape(marker) + r"(.*?)(?=\n## |\Z)", prof, re.S) if marker else None
    lines = (m.group(1) if m else "").splitlines()
    return [l.strip() for l in lines if l.strip().startswith("- ") and len(l.strip()) > 2]


def remember(question, answer, mode):
    """Saves the exchange to the log and to the conversation index; refreshes the profile every UPDATE_EVERY exchanges."""
    CHATS.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    day = CHATS / f"{now:%Y-%m-%d}.md"
    if not day.exists():
        day.write_text(f"---\ntags: [memory, conversation]\ndate: {now:%Y-%m-%d}\n---\n"
                       f"# Conversations {now:%Y-%m-%d}\n\n", encoding="utf-8")
    with day.open("a", encoding="utf-8") as f:
        f.write(f"## {now:%H:%M} ({mode})\n**You:** {question}\n\n**LabAI:** {answer[:3000]}\n\n")
    try:
        _index().insert(Document(
            text=f"[{now:%Y-%m-%d %H:%M}] Question: {question}\nAnswer: {answer[:2000]}",
            metadata={"file_name": f"chat {now:%Y-%m-%d}", "date": f"{now:%Y-%m-%d}", "kind": "chat"}))
    except Exception as e:
        print("memory: conversation not indexed:", e)
    with _S["lock"]:
        st = _state()
        st["since_update"] = st.get("since_update", 0) + 1
        _save_state(st)
    if st["since_update"] >= UPDATE_EVERY:
        threading.Thread(target=update_profile, daemon=True).start()


def recall(question, k=3):
    """Best-matching fragments of earlier conversations."""
    try:
        nodes = _index().as_retriever(similarity_top_k=k, sparse_top_k=k * 2,
                                      vector_store_query_mode="hybrid").retrieve(question)
    except Exception:
        return ""
    return "\n\n".join(n.node.get_content() for n in nodes)


def recent_exchanges(n=12):
    files = sorted(CHATS.glob("*.md"))[-3:] if CHATS.exists() else []
    text = "\n".join(f.read_text(encoding="utf-8") for f in files)
    parts = text.split("\n## ")
    return "\n## ".join(parts[-n:])[-12000:]


def update_profile():
    # one update at a time; the model call is OUTSIDE _S["lock"], so /memory/fact does not wait for minutes
    if not _S["updating"].acquire(blocking=False):
        return
    try:
        _update_profile()
    finally:
        _S["updating"].release()


def _update_profile():
    with _S["lock"]:
        st = _state()
        st["since_update"] = 0
        _save_state(st)
        current = load_profile()
    recent = recent_exchanges()
    if len(recent.strip()) < 200:
        print("memory: no new conversations — profile unchanged")
        return
    prompt = (
        "You are the memory module of a personal research assistant. Update the USER PROFILE based on the "
        "NEW CONVERSATIONS: add only facts that the user expressed themselves or that clearly follow from their "
        "questions (what they work on, projects, topics, preferences about answer style and format). "
        "Enter hypotheses and beliefs only if the user stated them explicitly. Remove outdated items, "
        "keep all sections. Copy the 'Remembered explicitly' section unchanged. "
        "The 'Recently' section = 3-5 sentences about what the user has recently been working on. "
        "(Older profiles name these sections 'Zapamiętane wprost' and 'Ostatnio'.) "  # pl-ok: older profile headings
        "Return ONLY the finished profile in Markdown, starting with the line '---'.\n\n"
        f"USER PROFILE (current):\n{current}\n\nNEW CONVERSATIONS:\n{recent}")
    try:
        r = ollama.Client(host=OLLAMA, timeout=600).chat(
            model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
            options={"temperature": 0.2, "num_predict": 1500})
        new = r.message.content.strip()
        if new.startswith("---") and any(t in new for t in PROFILE_TITLES) and len(new) > 200:
            marker = _facts_marker(new) or _facts_marker(new + "\n")
            if marker is None:
                marker = FACTS_HEADING + "\n"
                new += "\n\n" + marker
            elif marker not in new:          # heading is the last line (output was stripped)
                new += "\n"
            with _S["lock"]:
                latest = load_profile()       # with facts added while the model was running
                for fact in _facts(latest):
                    if fact not in new:
                        new = new.replace(marker, f"{marker}{fact}\n", 1)
                atomic.write_text(PROFILE_PREV, latest)
                atomic.write_text(PROFILE, new + "\n")
    except Exception as e:
        print("memory: profile update failed:", e)


def add_fact(text):
    # same lock as update_profile: otherwise a fact added while the model is running
    # disappears when update_profile writes a profile built from the old version
    with _S["lock"]:
        prof = load_profile()
        if f"- {text}" in prof:
            return
        marker = _facts_marker(prof)
        if marker:
            prof = prof.replace(marker, f"{marker}- {text}\n", 1)
        else:
            prof += f"\n{FACTS_HEADING}\n- {text}\n"
        atomic.write_text(PROFILE, prof)