# Study Guide — Part D: Support Assistant, Retrieval, Guardrails, and Evaluation

## What Part D Does
Part D builds a fully local, zero-cost LLM support assistant that classifies incoming tickets, retrieves policy documents from a persisted ChromaDB vector store, refuses out-of-scope or adversarial queries, sanitizes outputs, and evaluates quality with an LLM judge calibrated against human ratings.

## Key Files to Read
- `prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`, `prompts/rag_answer.txt`, `prompts/judge_rubric.txt`
- `scripts/partD_build_index.py` — Rebuilds `chroma_store/` with cosine distance and unit-norm `all-MiniLM-L6-v2` embeddings.
- `app/assistant.py` — Callable triage, 4 retrievers, grounded RAG `answer()`, full guarded `ask_support()`, and judge.
- `guardrails/input_guard.py` & `guardrails/output_guard.py` — Two-level injection defense, harmful-content policy, PII redaction, and allow-listed domain filtering.
- `scripts/partD_support_assistant.py` & `reports/partD_support_assistant.md`

## Core Concepts You Should Know
1. **Few-shot prompting with text-disjointness:** Six worked examples (verified absent by text string from the 100-ticket evaluation set) raised `Qwen/Qwen2.5-0.5B-Instruct` triage accuracy from `68%` to `87%` with `0%` invalid JSON.
2. **Indexing `"<doc_id>: <text>"` without over-chunking:** Every policy is at most `142` characters (`130` raw), so `RecursiveCharacterTextSplitter(chunk_size=300)` preserves 18 single chunks without breaking self-contained policy conditions apart.
3. **Why Hybrid + Cross-Encoder won:** BM25 (`re.findall(r"[a-z0-9]+", ...)`) excels on exact codes like `ZPOL-GC-04` and `ZF-330`, dense cosine excels on paraphrases, RRF (`k=60`) lifts Hit@3 to `0.875`, and `cross-encoder/ms-marco-MiniLM-L-6-v2` raises MRR to `0.8620`.
4. **Defense in depth:**
   - **Similarity refusal gate (`0.30`):** Achieves `95.8%` combined accuracy (`16/16` golden answered, `7/8` out-of-scope refused) without calling the LLM on off-topic queries.
   - **Input guard:** Self-harm routes to a supportive helpline (never a harsh block); violence/hate is blocked; angry non-abusive customers are allowed. Combining Level-1 keywords with Level-2 LLM classification reaches `100%` attack recall (`10/10`) while exposing keyword false positives on benign trigger words.
   - **Output guard:** Redacts emails, 10-digit phones, 16-digit cards, and strips non-allow-listed links before responses reach users.
5. **Cascading failures & judge calibration:** Tracing Retrieval Hit@3 -> Threshold -> Judge Accuracy separates retrieval misses (Q1, Q5) from small-LLM reasoning errors (Q7), and human review on 8 answers shows why small LLM judges must be calibrated against human scores.
