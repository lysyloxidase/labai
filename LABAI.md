# LabAI — project rules (as of 2026-12-10)

## What it is
A local biomedical research assistant. WSL2 Ubuntu, i5-12400F, 16 GB RAM, RTX 3060 12 GB.
- Ollama runs on the Windows side (scheduled task "Ollama LabAI"), models on D:\ollama.
  Chat, graph extraction and verification: qwen35-rag (9B, context 16k). Embeddings: qwen3-embedding:0.6b.
- Qdrant :6333 (collections labai_docs, labai_memory). FastAPI service on 127.0.0.1:9000 (app/labai_service.py).
- Window: C:\Users\<user>\labai\labai_win.py (from WSL: /mnt/c/Users/<user>/labai/labai_win.py), CRLF file.
  Commands: /kag, /research, /queue, /code, /remember, /memory.
- Obsidian vault: ~/labai/vault -> /mnt/c/Users/<user>/LabAI/vault (research/, graf/, zrodla/). <!-- pl-ok: folder names on disk -->

## Modules (app/)
- research.py + sci_search.py: 5 sources (Europe PMC, Semantic Scholar with a key, Crossref, arXiv, PubMed),
  reviewer.py, verify.py, contradictions.py. Papers are stored in data/research/.
- graph.py: extracts entities and relations into vault/graf; state in vault/graf/.przetworzone.json;
  relation signs (+)/(−) after correction by kag.fix_sign. communities.py: mechanism axes.
- kag.py: planner → entity linking → graph reasoning → graph-guided retrieval
  + evidence for graph links → answer → verification of cited sentences (without the meta layer)
  → gap guard → gene-citation guard → saving the case and metrics.
- queue_runner.py: queue; graph update after every topic; retries when Ollama does not respond.

## Commands
- labai-check [--cases]   syntax, language, deterministic tests, regression on saved cases
- labai-commit "message"  commit to git history, only when the check passes
- labai-restart           restart the service, only when the check passes (in the service terminal)
- labai-history           recent changes; revert a file: git -C ~/labai checkout -- app/file.py
- kagsave name            save the last /kag answer as a test case
- labai-expect [name]     mark wrong and right sentences → data/cases/expect.json
- labai-metrics [--last N]  KAG quality trends from data/kag_metrics.jsonl
- tail -8 ~/labai/data/queue.log   queue progress

## Workflow on an error (ratchet)
kagsave name → labai-expect → labai-check --cases → labai-commit "case: name".
A rule the system does not meet yet goes to known problems (todo) and later shows FIXED.
data/cases stays local (it contains verbatim passages of papers) - back it up yourself.

## Rules for code changes (from mistakes that happened)
1. Never cut or edit files by character offsets. Only patch scripts:
   full literal old→new replacements, an assert on the anchor, protection against applying twice.
2. Test every patch on a copy or a fake first; then labai-check, labai-commit, labai-restart.
3. Set thresholds and criteria BEFORE the test. Evaluate on fresh samples, not on the data
   the fix was designed on. Confirm a model-dependent result with at least 2 runs
   before a rule becomes hard.
4. Single before/after answer comparisons are dominated by model variance.
   Use saved cases (identical prompt) or trends from labai-metrics.
5. Python output through a pipe is buffered — for live output use python -u.
6. The vault is a link to a Windows folder: find needs -L; ls -t was unreliable there — use find -newermt.
7. Copy artefacts: bare URLs turn into markdown links when pasted into a chat,
   and spaces get lost when a terminal wraps lines. grep and numbers decide what a file contains,
   not pasted text. Build URLs in commands from pieces.
8. Secrets only in ~/.labai_secrets (chmod 600), never in the repository or backups; keys from environment
   variables (S2_API_KEY). Start the service from a terminal that has loaded them.
9. The computer does not sleep on mains power (overnight queues). When Ollama does not respond, from WSL:
   powershell.exe -NoProfile -Command 'Start-ScheduledTask -TaskName "Ollama LabAI"'
   Never install a second Ollama in Ubuntu.
10. Everything in the repository is in English: code, comments, docstrings, messages, prompts, test names,
   identifiers, documentation, config comments and commit messages. tools/lang_check.py enforces it in
   labai-check (so also in labai-commit/labai-restart) and in the commit-msg hook. Polish stays only on a
   line marked `pl-ok` with a reason: words matched against what the user types, existing folder/file
   names on disk (graf, zrodla, rozmowy...), reading data written by older versions. <!-- pl-ok: folder names on disk -->

## Data-driven decisions (do not reopen without new data)
- Reasoning over relation signs (reverse engineering, loops): rejected. Sign accuracy 67–80%
  against an 80% threshold; two-step paths correct in about 58–68%. Return only with a better extraction model
  (LABAI_GRAPH_MODEL + the tools/arm.py protocol).
- qwen3:14b for extraction: no demonstrated advantage. Thinking mode: empty answers within a 4000-token
  budget — rejected.
- ABC model: postponed; rerun tools/diag.py at about 6000 entities (threshold: ≥5 candidates with ≥3
  independent connections).
- Verifier: ⚠ visible in answers (rule: >1/3 false alarms → on-demand mode).

## Known problems
- Overstatements such as "central/primary mechanism" are not caught (todo_flag in expect.json).
- Conclusion sentences without a citation are not verified.
- Repeated community names.
- /code mode: app/code_mode.py is outside the repository and untested (the service runs without it).

## Research/KAG router (2026-11-16)
- /research topic: a similar and recent report (similarity >= 0.81, age <= 180 days) -> answer from the library (KAG),
  otherwise research. /research! topic: always new research.
- Decisions in data/route_log.jsonl; threshold: LABAI_ROUTE_SIM, age: LABAI_ROUTE_MAX_DAYS.
- Graph entities do NOT decide: generic concepts (T cells, metabolic reprogramming) faked coverage of topics never researched.
- Calibration topics in expect.json (_router): after researching a topic from the "research" list, move it to "kag".

## Environment pitfalls (2026-12-09, after an hour of diagnosis)
- `qwen35-rag` (qwen3.5:9b, multimodal) does NOT fit on an RTX 3060 with num_ctx 65536.
  It works with 16384. Symptom: `cudaMalloc failed` despite ~10 GB of free VRAM, the message mentions "projector".
- `OLLAMA_MAX_LOADED_MODELS` must be 2, not 1: chat and embeddings alternate,
  and with a limit of 1 Ollama reloads models and library search fails with ResponseError.
  The embedding model is 0.6 GB, so both fit easily.
- The scheduled task "Ollama LabAI" can start in a session where the process
  cannot be killed ("Access denied") and blocks the GPU. To change: "Run only when user is logged on".
- Docker Desktop does not start after a Windows restart. Without it there is no Qdrant, so there is
  no chat, no KAG and no research. Candidate for replacement by a native Qdrant in Ubuntu (saves 2-3 GB RAM).
- With 16 GB RAM, Firefox can take 5 GB and starve Ollama ("failed to allocate buffer" = out of RAM, not VRAM).
- Telling errors apart: `cudaMalloc failed` = VRAM; `cpu_buffer_type_alloc_buffer` = RAM.
- Starting from scratch: `labai-start` (tools/start.sh) checks Ollama, Qdrant and the service in order.
- In VS Code: "WSL: Connect to WSL", folder ~/labai. Never via \\wsl$ or from OneDrive.
- The window connects to 127.0.0.1:9000, not localhost: on Windows "localhost" tries IPv6 (::1) first,
  and the service listens on IPv4 loopback only.

## Review-topic proposals (app/review_ideas.py)
Topic selection is computed; the model only phrases the thesis. Signals: dispute (>=2 pairs of contradictory
findings from reports), bridge between graph communities, mass of papers in the library, saturation
(existing reviews from Europe PMC/PubMed). Every proposal MUST have a dispute - proposals
built from a bridge alone produced nonsense ("ROS" matched Robot Operating System).
Run: cd ~/labai/app && python3 -u review_ideas.py 5
