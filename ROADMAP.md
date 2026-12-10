# Roadmap

Governing rule: every new feature must show a **measurable advantage over a simpler
alternative**, while LabAI still runs locally on an RTX 3060 12 GB. No architecture is added
without empirical justification. Every item below names the simpler baseline it must beat and
the measurement that decides it. Thresholds are set from data, written down before the test.

## Done (P0: correctness of evidence)

| Item | Change | Evidence so far |
|---|---|---|
| AI reports out of the graph | `graph_sources` no longer feeds `vault/research`; `process_file` refuses `kind=report`; `load_graph` ignores report notes as sources | deterministic test |
| Contradictory relations | opposite signs for one pair are kept as a *contested* edge (`g["conflict"]`, label shows both), never overwritten | deterministic test |
| Relation provenance + context | extraction returns a verbatim quote (validated as a normalised substring of the paper) and species / tissue / model / dose / time; written under each relation in the source note | 4 papers: 12 vs 12 relations (old prompt), 12/12 quoted, ~2x extraction time |
| Verify against originals | research verification sees excerpts of the paper text, the LLM summary is only a guide | deterministic test |
| Uncited sentences | factual sentences without a citation are checked against the nearest cited passages in the same LLM call | 2 regression runs, 0 failures |
| Facts vs interpretation | the answer prompt requires `(interpretation)` / `(hypothesis)` markers | prompt only; not yet measured |
| Abstention | banner "Insufficient evidence" when nothing is confirmed or the unsupported+unverified share > `LABAI_ABSTAIN` (0.6) | **provisional**: only 6 logged answers; recalibrate in P1 |

## P1 — Benchmark and validation (prerequisite for everything below)

1. **Annotated test set**: ≥ 50 questions from the user's field, each with expert-marked
   supporting passages and sentence-level labels (supported / unsupported / partial).
   Stored locally (copyright), format compatible with `data/cases/expect.json`.
2. **Systems compared on the same set**: plain LLM, dense RAG, hybrid RAG (BM25 + dense), KAG.
   KAG stays only if it beats hybrid RAG on citation correctness or answer completeness by a
   margin larger than run-to-run noise (≥ 2 runs each).
3. **Verifier quality**: precision / recall of ⚠ against the sentence labels; compare the
   current LLM verifier with a local NLI model (e.g. a DeBERTa-class MNLI checkpoint).
   Switch only if NLI matches recall at lower latency or VRAM.
4. **Metrics**: citation correctness, hallucinated entities/numbers, relation precision
   (sample of 100 extracted relations with quotes), latency, peak RAM and VRAM per query.
5. **Thresholds from data**: `LABAI_ABSTAIN` and the verifier limits are recalibrated on this set
   (choose the threshold maximising F1 of "should abstain" labels).

## P2 — Architecture and data (only where P1 shows a need)

- **Evidence store in SQLite** (relation, quote, context, source id, extraction version) with
  Obsidian as a presentation layer. Baseline: the current Markdown parsing. Adopt if it removes
  measured problems (graph load time, lost provenance, merge errors), not by default.
- Stable identifiers (DOI / PMID, HGNC / ChEBI ids) and ontology mapping: measure duplicate
  entity rate before and after on a sample.
- Versioning of extractions (prompt + model hash per relation).
- One shared configuration module (ports, models, context sizes) — low risk, do opportunistically.

## P3 — Retrieval and research

- Hybrid retrieval + local reranker vs dense only: measured on P1 recall@k.
- Section-aware chunking (methods / results / tables) vs fixed chunks.
- Publication status (preprint / peer-reviewed / retracted) shown and used in ranking.
- Deduplication and citation snowballing; contradiction vs context-difference detection
  (uses the context fields from P0).
- New external databases only after showing added relevant papers on P1 topics.

## P4 — Engineering

- Split `kag.py` and `labai_service.py` along existing seams once tests cover them.
- Persistent queue is atomic already; add a stress test for concurrent writers.
- Measure and cap RAM/VRAM; reduce LLM calls per query (verification is already batched).
- Reproducible environment (pinned requirements, documented Ollama models), CI running
  `tools/check.py` without the model.
- API: local bind is default; add a token if it is ever exposed; restrict document download
  hosts and size.

## P5 — Knowledge discovery (only after P1 validation)

Contextual mechanistic reasoning, link compatibility along paths (species/tissue from P0),
real research gaps, competing hypotheses, searching for refuting evidence, scoring novelty /
plausibility / testability, experiment proposals. Success criterion: blinded expert rating
against the plain-RAG baseline and measured time saved for the scientist.
