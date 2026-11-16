"""Tryb kodu: rozpoznawanie kodu, kolekcja plikow kodu, odpowiedzi z modelu kodujacego."""
import re
from pathlib import Path

import ollama
from qdrant_client import QdrantClient
from llama_index.core import Document, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore

OLLAMA = "http://localhost:11434"
CODE_MODEL = "qwen2.5-coder:7b"
COLLECTION = "labai_code"
CODE_DIR = Path.home() / "labai" / "data" / "code"
OUT_DIR = Path.home() / "labai" / "data" / "downloads"
EXTS = {".py", ".ipynb", ".txt", ".md", ".toml", ".cfg", ".yaml", ".yml", ".json", ".sh"}

SYSTEM = (
    "Jesteś doświadczonym programistą Pythona. Odpowiadasz po polsku, zwięźle i konkretnie. "
    "Kod podajesz w blokach ```python. Gdy poprawiasz kod, zwracasz CAŁY poprawiony plik lub funkcję, "
    "gotową do wklejenia, i krótko wymieniasz zmiany. Nie wymyślasz bibliotek ani API — jeśli czegoś "
    "nie wiesz, mówisz o tym wprost. Nie podajesz numerów źródeł w nawiasach kwadratowych."
)

_S = {"index": None}
CODE_RE = re.compile(
    r"^\s*(def |class |import |from \w+ import|@|\w+\s*=\s*\w+\(|if __name__|async def |for \w+ in |while )",
    re.M)


def looks_like_code(text):
    """Heurystyka: czy wiadomosc zawiera kod Pythona albo traceback."""
    if "```" in text or "Traceback (most recent call last)" in text:
        return True
    hits = len(CODE_RE.findall(text))
    lines = text.count("\n") + 1
    return hits >= 2 or (hits >= 1 and lines >= 5)


def index():
    if _S["index"] is None:
        client = QdrantClient(host="localhost", port=6333)
        vs = QdrantVectorStore(client=client, collection_name=COLLECTION,
                               enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25")
        _S["index"] = VectorStoreIndex.from_vector_store(vs)
    return _S["index"]


def add_file(name, data: bytes):
    """Zapisuje plik kodu i dodaje do kolekcji kodu."""
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CODE_DIR / Path(name).name
    dest.write_bytes(data)
    text = dest.read_text(encoding="utf-8", errors="replace")
    if dest.suffix == ".ipynb":
        import json as _json
        try:
            nb = _json.loads(text)
            cells = []
            for c in nb.get("cells", []):
                src = "".join(c.get("source", []))
                if src.strip():
                    cells.append(f"# --- {c.get('cell_type')} ---\n{src}")
            text = "\n\n".join(cells)
        except Exception:
            pass
    index().insert(Document(text=text, metadata={"file_name": dest.name, "kind": "code",
                                                 "path": str(dest)}))
    return dest, len(text)


def context(question, k=4):
    """Fragmenty wlasnych plikow kodu pasujace do pytania."""
    try:
        nodes = index().as_retriever(similarity_top_k=k, sparse_top_k=k * 2,
                                     vector_store_query_mode="hybrid").retrieve(question)
    except Exception:
        return ""
    parts = [f"### {n.metadata.get('file_name')}\n{n.node.get_content()[:2500]}" for n in nodes]
    return "\n\n".join(parts)[:12000]


def file_text(name, max_chars=40000):
    p = CODE_DIR / Path(name).name
    return p.read_text(encoding="utf-8", errors="replace")[:max_chars] if p.exists() else ""


def save_output(name, text):
    """Zapisuje wynik (np. poprawiony plik) do pobrania."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / Path(name).name
    p.write_text(text, encoding="utf-8")
    return p


def extract_code(answer):
    """Pierwszy blok ```python z odpowiedzi."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", answer, re.S)
    return m.group(1).rstrip() if m else ""


def build_prompt(question, focus_file="", use_context=True):
    sp = SYSTEM
    if focus_file:
        src = file_text(focus_file)
        if src:
            sp += f"\n\nPLIK, KTÓREGO DOTYCZY PYTANIE ({focus_file}):\n```python\n{src}\n```"
    elif use_context:
        ctx = context(question)
        if ctx:
            sp += "\n\nFRAGMENTY TWOICH PLIKÓW KODU (kontekst pomocniczy):\n" + ctx
    return sp


def chat_stream(question, system_prompt, history):
    c = ollama.Client(host=OLLAMA)
    msgs = [{"role": "system", "content": system_prompt}] + history[-10:] + \
           [{"role": "user", "content": question}]
    return c.chat(model=CODE_MODEL, messages=msgs, stream=True,
                  options={"temperature": 0.2, "num_ctx": 32768})