#!/usr/bin/env python3
"""Markdown -> chunks -> vectors (qwen3-embedding via Ollama) + BM25 -> Qdrant."""
from pathlib import Path
from qdrant_client import QdrantClient
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

PARSED = Path.home() / "labai" / "data" / "parsed"
COLLECTION = "labai_docs"

Settings.embed_model = OllamaEmbedding(model_name="qwen3-embedding:0.6b", base_url="http://localhost:11434")
Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=120)

client = QdrantClient(host="localhost", port=6333)

# The library creates the collection itself, with the right vector names for hybrid search
vector_store = QdrantVectorStore(
    client=client, collection_name=COLLECTION,
    enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25",
)
storage = StorageContext.from_defaults(vector_store=vector_store)

docs = [
    Document(text=md.read_text(encoding="utf-8"), metadata={"file_name": md.name})
    for md in sorted(PARSED.glob("*.md"))
]
print(f"Loaded {len(docs)} documents, computing embeddings...")

index = VectorStoreIndex.from_documents(docs, storage_context=storage, show_progress=True)

info = client.get_collection(COLLECTION)
print(f"Done. Qdrant holds {info.points_count} chunks.")
