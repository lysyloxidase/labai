"""Pamiec LabAI: dziennik rozmow (skarbiec Obsidiana), indeks rozmow w Qdrant, profil uzytkownika."""
import datetime
import json
import re
import threading
from pathlib import Path

import ollama
from qdrant_client import QdrantClient
from llama_index.core import Document, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
MEM = Path.home() / "labai" / "vault" / "memory"
CHATS = MEM / "rozmowy"
PROFILE = MEM / "profil.md"
STATE = MEM / ".state.json"
COLLECTION = "labai_memory"
UPDATE_EVERY = 8

DEFAULT_PROFILE = """---
tags: [pamiec, profil]
---
# Profil użytkownika

## Kim jest i czym się zajmuje
(uzupełni się automatycznie z rozmów)

## Projekty i tematy
-

## Hipotezy i przekonania robocze
-

## Preferencje (język, styl, format odpowiedzi)
- Język: polski

## Zapamiętane wprost
-

## Ostatnio
-
"""

_S = {"index": None, "lock": threading.Lock()}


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
    MEM.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st), encoding="utf-8")


def load_profile():
    if not PROFILE.exists():
        MEM.mkdir(parents=True, exist_ok=True)
        PROFILE.write_text(DEFAULT_PROFILE, encoding="utf-8")
    return PROFILE.read_text(encoding="utf-8")


def profile_for_prompt(max_chars=3000):
    return re.sub(r"\A---.*?---\s*", "", load_profile(), flags=re.S)[:max_chars]


def _facts(prof):
    m = re.search(r"## Zapamiętane wprost\n(.*?)(?=\n## |\Z)", prof, re.S)
    lines = (m.group(1) if m else "").splitlines()
    return [l.strip() for l in lines if l.strip().startswith("- ") and len(l.strip()) > 2]


def remember(question, answer, mode):
    """Zapisuje wymiane do dziennika i do indeksu rozmow; co UPDATE_EVERY wymian odswieza profil."""
    CHATS.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    day = CHATS / f"{now:%Y-%m-%d}.md"
    if not day.exists():
        day.write_text(f"---\ntags: [pamiec, rozmowa]\ndate: {now:%Y-%m-%d}\n---\n"
                       f"# Rozmowy {now:%Y-%m-%d}\n\n", encoding="utf-8")
    with day.open("a", encoding="utf-8") as f:
        f.write(f"## {now:%H:%M} ({mode})\n**Ty:** {question}\n\n**LabAI:** {answer[:3000]}\n\n")
    try:
        _index().insert(Document(
            text=f"[{now:%Y-%m-%d %H:%M}] Pytanie: {question}\nOdpowiedź: {answer[:2000]}",
            metadata={"file_name": f"rozmowa {now:%Y-%m-%d}", "date": f"{now:%Y-%m-%d}", "kind": "chat"}))
    except Exception as e:
        print("pamięć: nie zaindeksowano rozmowy:", e)
    st = _state()
    st["since_update"] = st.get("since_update", 0) + 1
    _save_state(st)
    if st["since_update"] >= UPDATE_EVERY:
        threading.Thread(target=update_profile, daemon=True).start()


def recall(question, k=3):
    """Najbardziej pasujace fragmenty wczesniejszych rozmow."""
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
    with _S["lock"]:
        st = _state()
        st["since_update"] = 0
        _save_state(st)
        current = load_profile()
        recent = recent_exchanges()
        if len(recent.strip()) < 200:
            print("pamięć: brak nowych rozmów — profil bez zmian")
            return
        prompt = (
            "Jesteś modułem pamięci osobistego asystenta naukowego. Zaktualizuj PROFIL UŻYTKOWNIKA na podstawie "
            "NOWYCH ROZMÓW: dopisz wyłącznie fakty, które użytkownik sam wyraził lub które jasno wynikają z jego "
            "pytań (czym się zajmuje, projekty, tematy, preferencje co do stylu i formatu odpowiedzi). "
            "Hipotezy i przekonania wpisuj tylko, jeśli użytkownik je wprost sformułował. Usuń nieaktualne, "
            "zachowaj wszystkie sekcje. Sekcję 'Zapamiętane wprost' przepisz bez zmian. "
            "Sekcja 'Ostatnio' = 3-5 zdań o tym, nad czym użytkownik ostatnio pracował. "
            "Zwróć WYŁĄCZNIE gotowy profil w Markdown, zaczynając od linii '---'.\n\n"
            f"PROFIL UŻYTKOWNIKA (obecny):\n{current}\n\nNOWE ROZMOWY:\n{recent}")
        try:
            r = ollama.Client(host=OLLAMA).chat(
                model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
                options={"temperature": 0.2, "num_predict": 1500})
            new = r.message.content.strip()
            if new.startswith("---") and "# Profil" in new and len(new) > 200:
                if "## Zapamiętane wprost" not in new:
                    new += "\n\n## Zapamiętane wprost\n"
                for fact in _facts(current):
                    if fact not in new:
                        new = new.replace("## Zapamiętane wprost\n", f"## Zapamiętane wprost\n{fact}\n", 1)
                (MEM / "profil.poprzedni.md").write_text(current, encoding="utf-8")
                PROFILE.write_text(new + "\n", encoding="utf-8")
        except Exception as e:
            print("pamięć: aktualizacja profilu nie powiodła się:", e)


def add_fact(text):
    prof = load_profile()
    if f"- {text}" in prof:
        return
    marker = "## Zapamiętane wprost\n"
    if marker in prof:
        prof = prof.replace(marker, f"{marker}- {text}\n", 1)
    else:
        prof += f"\n{marker}- {text}\n"
    PROFILE.write_text(prof, encoding="utf-8")