# LabAI

A local biomedical research assistant. The models, the library, the vector
index and the conversation memory all stay on one machine. What does leave it:
`/research` and `app/review_ideas.py` send search queries (the topic) to the
literature and database APIs listed below; `/kag` and chat answer from the local library only, except
the calculator/chemistry tool, which can look a compound up in PubChem.

## What it does

Ask a research question. LabAI plans sub-questions, links entities into a
knowledge graph built from your own library, retrieves passages, writes an
answer with numbered citations, then **checks cited sentences against the
passages they cite** and flags the ones that are not fully supported. Sentences
the verifier could not judge are marked `(unverified)`; sentences that mix a
citation with a "graph only" claim are not checked yet.

- `/kag <question>` — answer from the existing library
- `/research! <topic>` — search Europe PMC (including preprints), Semantic
  Scholar, Crossref, arXiv and PubMed, plus Open Targets, ChEMBL and
  ClinicalTrials.gov for targets and drugs; ingest the results, then answer

## Why the verifier matters

The knowledge graph is often wrong. It has produced paths like
`NAD+ --[decreases]--> longevity` (backwards) out of category-level entities
such as "small molecules". The sentence-level verifier catches answers leaning
on those paths and marks them with a warning. An answer you can check beats an
answer that merely sounds confident.

## Components

| Part | Role |
|---|---|
| Ollama | local LLM (`qwen35-rag`, see `Modelfile`) and embeddings (`qwen3-embedding:0.6b`) |
| Qdrant | vector store for document chunks |
| `app/kag.py` | planner, graph reasoning, retrieval, answer, verification |
| `app/research.py` | literature search and ingestion |
| `app/review_ideas.py` | proposes review-article topics from disputes and graph bridges |
| `app/router.py` | decides between library answer and new research |
| `tools/check.py` | regression suite, run before every commit; also fails on Polish text in code (`tools/lang_check.py`) |
| `tools/start.sh` | brings up Ollama, Qdrant and the service |

## Requirements

NVIDIA GPU with 12 GB VRAM (developed on an RTX 3060), 16 GB RAM, Docker,
Ollama. Tested on WSL2 Ubuntu under Windows 11.

## Not included

The document library, the vector index and the research reports are not in
this repository: they contain copyrighted paper text. Build your own with
`/research!`. The regression cases (`data/cases/`, saved with `kagsave`) stay
local for the same reason: they contain the passages the verifier is tested
against.

## Status

Working, actively developed, single user. All code — comments, messages,
prompts, docs and commit messages — is in English; `tools/check.py` enforces it.
`LABAI.md` is the working log: environment pitfalls, design decisions, open problems.
