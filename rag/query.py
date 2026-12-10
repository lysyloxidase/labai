#!/usr/bin/env python3
"""Ask your own documents: hybrid search (BM25 + qwen3-embedding) -> qwen35-rag."""
import sys
from qdrant_client import QdrantClient
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.query_engine import CitationQueryEngine
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

OLLAMA = "http://localhost:11434"
SYSTEM = (
    "You are a scientific assistant. You answer in Polish, based only on the "
    "provided sources. After every claim you give the source number in square "
    "brackets, e.g. [1]. If the sources do not contain the answer, you say so plainly."
)

Settings.embed_model = OllamaEmbedding(model_name="qwen3-embedding:0.6b", base_url=OLLAMA)
Settings.llm = Ollama(
    model="qwen35-rag", base_url=OLLAMA, request_timeout=300.0,
    context_window=32768, thinking=False, system_prompt=SYSTEM,
)

client = QdrantClient(host="localhost", port=6333)
vs = QdrantVectorStore(client=client, collection_name="labai_docs",
                       enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25")
index = VectorStoreIndex.from_vector_store(vs)

qe = CitationQueryEngine.from_args(
    index, similarity_top_k=5, sparse_top_k=10,
    vector_store_query_mode="hybrid", citation_chunk_size=512,
)

question = " ".join(sys.argv[1:]) or "Summarize the main conclusions of these documents."
print(f"\nQUESTION: {question}\n")
resp = qe.query(question)
print("=== ANSWER ===\n")
print(resp.response)
print("\n=== SOURCES ===")
for i, n in enumerate(resp.source_nodes, 1):
    snippet = n.node.get_content()[:120].replace("\n", " ")
    print(f"[{i}] {n.metadata.get('file_name')}  |  {snippet}...")
