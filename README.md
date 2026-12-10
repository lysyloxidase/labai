# LabAI

A local biomedical research assistant. Runs entirely on one machine — no
document and no query leaves it.

## What it does

Ask a research question. LabAI plans sub-questions, links entities into a
knowledge graph built from your own library, retrieves passages, writes an
answer with numbered citations, then **verifies every cited sentence against
the passage it cites** and flags the ones that are not fully supported.

- `/kag <question>` — answer from the existing library
- `/research! <topic>` — search PubMed, Europe PMC, Semantic Scholar and
  bioRxiv, ingest the results, then answer

## Why the verifier matters

The knowledge graph is often wrong. It has produced paths like
`NAD+ --[decreases]--> longevity` (backwards) out of category-level entities
such as "small molecules". The sentence-level verifier catches answers leaning
on those paths and marks them with a warning. An answer you can check beats an
answer that merely sounds confident.

## Components

| Part | Role |
|---|---|
| Ollama | local LLM and embeddings (`bge-m3`) |
| Qdrant | vector store for document chunks |
| `app/kag.py` | planner, graph reasoning, retrieval, answer, verification |
| `app/research.py` | literature search and ingestion |
| `app/review_ideas.py` | proposes review-article topics from disputes and graph bridges |
| `app/router.py` | decides between library answer and new research |
| `tools/check.py` | regression suite, run before every commit |
| `tools/start.sh` | brings up Ollama, Qdrant and the service |

## Requirements

NVIDIA GPU with 12 GB VRAM (developed on an RTX 3060), 16 GB RAM, Docker,
Ollama. Tested on WSL2 Ubuntu under Windows 11.

## Not included

The document library, the vector index and the research reports are not in
this repository: they contain copyrighted paper text. Build your own with
`/research!`.

## Status

Working, actively developed, single user. `LABAI.md` is the working log, in
Polish: environment pitfalls, design decisions, open problems.
