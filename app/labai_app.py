#!/usr/bin/env python3
"""LabAI - lokalna aplikacja: czat + RAG + dodawanie dokumentow (przycisk i folder na pulpicie)."""
import shutil
import subprocess
import threading
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import ollama
import pymupdf4llm
from qdrant_client import QdrantClient
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import CitationQueryEngine
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
COLLECTION = "labai_docs"
RAW = Path.home() / "labai" / "data" / "raw"
PARSED = Path.home() / "labai" / "data" / "parsed"
SYSTEM = ("Jesteś asystentem naukowym. Odpowiadasz po polsku, wyłącznie na podstawie "
          "dostarczonych sources, cytując numer źródła w nawiasie, np. [1]. "
          "Jeśli źródła nie zawierają odpowiedzi, mówisz to wprost.")

Settings.embed_model = OllamaEmbedding(model_name="qwen3-embedding:0.6b", base_url=OLLAMA)
Settings.llm = Ollama(model=MODEL, base_url=OLLAMA, request_timeout=300.0,
                      context_window=32768, thinking=False, system_prompt=SYSTEM)
Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=120)
RAW.mkdir(parents=True, exist_ok=True)
PARSED.mkdir(parents=True, exist_ok=True)


def win_folder(kind):
    """Sciezka do folderu Windows (Desktop / UserProfile) widziana z Ubuntu."""
    cmd = "[Environment]::GetFolderPath('Desktop')" if kind == "desktop" else "$env:USERPROFILE"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd],
                         capture_output=True, text=True, timeout=10).stdout.strip()
    return Path(subprocess.run(["wslpath", out], capture_output=True, text=True).stdout.strip())


def resolve_inbox():
    try:
        p = win_folder("desktop") / "LabAI - wrzuc tutaj"
    except Exception:
        p = Path.home() / "labai" / "data" / "inbox"
    p.mkdir(parents=True, exist_ok=True)
    (p / "dodane").mkdir(exist_ok=True)
    return p


def windows_downloads():
    try:
        d = win_folder("profile") / "Downloads"
        return str(d if d.exists() else d.parent)
    except Exception:
        return str(Path.home())


INBOX = resolve_inbox()


class LabAI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("LabAI")
        self.geometry("960x720")
        ctk.set_appearance_mode("dark")
        self.client = None
        self.index = None
        self.engine = None
        self.history = []
        self.pending = {}          # pliki w skrzynce: nazwa -> rozmiar przy ostatnim sprawdzeniu
        self.ingesting = False

        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=12, pady=(12, 6))
        self.add_btn = ctk.CTkButton(top, text="Dodaj dokumenty", width=150, command=self.add_documents)
        self.add_btn.pack(side="left", padx=8, pady=8)
        self.status = ctk.CTkLabel(top, text="Connecting…", anchor="w")
        self.status.pack(side="left", fill="x", expand=True, padx=8)

        self.chat = ctk.CTkTextbox(self, wrap="word", font=("Sans", 14))
        self.chat.pack(fill="both", expand=True, padx=12, pady=6)
        self.chat.configure(state="disabled")

        bar = ctk.CTkFrame(self)
        bar.pack(fill="x", padx=12, pady=(0, 12))
        self.rag_on = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(bar, text="Użyj moich dokumentów",
                        variable=self.rag_on).pack(side="left", padx=(8, 10))
        self.entry = ctk.CTkEntry(bar, placeholder_text="Zadaj pytanie i naciśnij Enter...",
                                  font=("Sans", 14))
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 8), pady=8)
        self.entry.bind("<Return>", lambda e: self.send())
        self.send_btn = ctk.CTkButton(bar, text="Wyślij", width=90, command=self.send)
        self.send_btn.pack(side="left", padx=(0, 8))

        self.append("LabAI", f"Gotowy. Zadaj pytanie, użyj przycisku albo przeciągnij PDF-y "
                             f"na folder „{INBOX.name}” na pulpicie.")
        threading.Thread(target=self.refresh_status, daemon=True).start()
        self.after(2000, self.poll_inbox)

    # --- baza (leniwie) ---
    def get_index(self):
        if self.index is None:
            self.client = QdrantClient(host="localhost", port=6333)
            vs = QdrantVectorStore(client=self.client, collection_name=COLLECTION,
                                   enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25")
            self.index = VectorStoreIndex.from_vector_store(vs)
            self.engine = CitationQueryEngine.from_args(
                self.index, similarity_top_k=5, sparse_top_k=10,
                vector_store_query_mode="hybrid", citation_chunk_size=512)
        return self.index

    def refresh_status(self):
        try:
            self.get_index()
            n_docs = len(list(PARSED.glob("*.md")))
            n_frag = self.client.count(COLLECTION).count
            txt = f"Dokumentów: {n_docs}   |   fragmentów w bazie: {n_frag}"
        except Exception as e:
            txt = f"Baza niedostępna (czy Docker działa?): {e}"
        self.after(0, lambda: self.status.configure(text=txt))

    # --- UI ---
    def append(self, who, text):
        self.chat.configure(state="normal")
        self.chat.insert("end", f"{who}:\n{text}\n\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def set_status(self, text):
        self.after(0, lambda: self.status.configure(text=text))

    # --- skrzynka na pulpicie: sprawdzana co 3 sekundy ---
    def poll_inbox(self):
        try:
            ready = []
            for p in INBOX.glob("*.pdf"):
                size = p.stat().st_size
                if self.pending.get(p.name) == size:   # rozmiar stabilny = kopiowanie skonczone
                    ready.append(p)
                self.pending[p.name] = size
            if ready and not self.ingesting:
                threading.Thread(target=self.ingest, args=(ready, True), daemon=True).start()
        except Exception:
            pass
        self.after(3000, self.poll_inbox)

    # --- dodawanie dokumentow ---
    def add_documents(self):
        files = filedialog.askopenfilenames(title="Wybierz pliki PDF",
                                            initialdir=windows_downloads(),
                                            filetypes=[("PDF", "*.pdf")])
        if files and not self.ingesting:
            threading.Thread(target=self.ingest, args=([Path(f) for f in files], False),
                             daemon=True).start()

    def ingest(self, files, from_inbox):
        self.ingesting = True
        added, skipped = 0, 0
        try:
            idx = self.get_index()
            for src in files:
                md_path = PARSED / f"{src.stem}.md"
                if md_path.exists():
                    skipped += 1
                else:
                    self.set_status(f"Parsuję: {src.name}")
                    shutil.copy(src, RAW / src.name)
                    md = pymupdf4llm.to_markdown(str(src))
                    md_path.write_text(md, encoding="utf-8")
                    self.set_status(f"Indeksuję: {src.name}")
                    idx.insert(Document(text=md, metadata={"file_name": md_path.name}))
                    added += 1
                if from_inbox:
                    shutil.move(str(src), str(INBOX / "dodane" / src.name))
                    self.pending.pop(src.name, None)
            msg = f"Dodano {added} dokument(ów)."
            if skipped:
                msg += f" Pominięto {skipped} (już były w bazie)."
        except Exception as e:
            msg = f"Błąd podczas dodawania: {e}"
        self.ingesting = False
        self.after(0, lambda: self.append("LabAI", msg))
        threading.Thread(target=self.refresh_status, daemon=True).start()

    # --- czat ---
    def send(self):
        q = self.entry.get().strip()
        if not q:
            return
        self.entry.delete(0, "end")
        self.append("Ty", q)
        self.send_btn.configure(state="disabled", text="Myślę…")
        threading.Thread(target=self.work, args=(q,), daemon=True).start()

    def work(self, q):
        try:
            if self.rag_on.get():
                self.get_index()
                resp = self.engine.query(q)
                srcs = "\n".join(f"[{i}] {n.metadata.get('file_name')}"
                                 for i, n in enumerate(resp.source_nodes, 1))
                text = f"{resp.response}\n\nŹródła:\n{srcs}"
            else:
                c = ollama.Client(host=OLLAMA)
                self.history.append({"role": "user", "content": q})
                r = c.chat(model=MODEL, messages=self.history, think=False)
                text = r.message.content
                self.history.append({"role": "assistant", "content": text})
        except Exception as e:
            text = f"Błąd: {e}"
        self.after(0, lambda: (self.append("LabAI", text),
                               self.send_btn.configure(state="normal", text="Wyślij")))


if __name__ == "__main__":
    LabAI().mainloop()
