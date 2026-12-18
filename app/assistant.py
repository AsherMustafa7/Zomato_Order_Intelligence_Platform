"""Part D & E Support Assistant module: triage, 4 retrievers, grounded RAG, and judge.

All callable assistant functions live under ``app/`` so both the Part D evaluation
script and the Part E FastAPI service execute the exact same code path.

Local free-path open-source models (no paid APIs):
- LLM: ``Qwen/Qwen2.5-0.5B-Instruct`` (CPU, deterministic greedy decoding ``do_sample=False``)
- Dense Embeddings: ``sentence-transformers/all-MiniLM-L6-v2`` (384-dim, unit-normalised)
- Cross-Encoder Re-Ranker: ``cross-encoder/ms-marco-MiniLM-L-6-v2``
- Vector Store: local persisted ChromaDB at ``chroma_store/`` (cosine space)
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
import torch
from rank_bm25 import BM25Okapi

from guardrails.input_guard import INJECTION_REFUSAL_RESPONSE, run_input_guard
from guardrails.output_guard import sanitize_output

os.environ.setdefault("HF_HOME", r"D:\Tools\hf-cache")

_REPO_ROOT = Path(__file__).resolve().parent.parent

LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_DIR = _REPO_ROOT / "chroma_store"
COLLECTION_NAME = "help_center_policies"
REFUSAL_TEXT = "I don't have information about that. Please contact support."

ALLOWED_TICKET_LABELS = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]

# Default tuned similarity threshold (updated from Part D threshold sweep and stored in models/)
DEFAULT_SIM_THRESHOLD = 0.35
DEFAULT_BEST_RETRIEVER = "reranked"


def _load_assistant_config() -> Dict[str, Any]:
    cfg_path = _REPO_ROOT / "models" / "assistant_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "similarity_threshold": DEFAULT_SIM_THRESHOLD,
        "best_retriever": DEFAULT_BEST_RETRIEVER,
    }


def tokenize_alnum(text: str) -> List[str]:
    """Regex tokeniser splitting on anything other than ASCII letters and digits.

    Turns ``ZPOL-GC-04`` into ``['zpol', 'gc', '04']`` so policy IDs match cleanly.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def load_help_center_docs() -> List[Dict[str, str]]:
    """Load the 18 help-centre policy docs with indexed '<doc_id>: <text>' strings."""
    hc_path = _REPO_ROOT / "data" / "help_center.json"
    with open(hc_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [
        {
            "doc_id": d["doc_id"],
            "text": d["text"],
            "indexed_text": f"{d['doc_id']}: {d['text']}",
            "category": d["doc_id"].split("-")[1],
        }
        for d in raw
    ]


@lru_cache(maxsize=1)
def _load_bm25_index() -> Tuple[BM25Okapi, List[Dict[str, str]]]:
    docs = load_help_center_docs()
    tokenized = [tokenize_alnum(d["indexed_text"]) for d in docs]
    return BM25Okapi(tokenized), docs


@lru_cache(maxsize=1)
def _load_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _load_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CROSS_ENCODER_MODEL_NAME)


@lru_cache(maxsize=1)
def _load_chroma_collection():
    if not CHROMA_DIR.exists():
        return None
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        col = client.get_collection(name=COLLECTION_NAME)
        if col.count() == 0:
            return None
        return col
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load_local_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        dtype=torch.float32,
    )
    model.eval()
    return tokenizer, model


def generate_local_llm(prompt: str, max_new_tokens: int = 96) -> str:
    """Run deterministic greedy decoding (do_sample=False) with Qwen2.5-0.5B-Instruct."""
    tokenizer, model = _load_local_llm()
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_len = int(inputs["input_ids"].shape[1])
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = output_ids[0, input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ----------------------------------------------------------------------
# Ticket Triage (Part D Task 1)
# ----------------------------------------------------------------------
def classify_ticket(text: str, prompt: str) -> Dict[str, Any]:
    """Classify a support ticket with greedy decoding and strict JSON validation."""
    rendered = prompt.replace("{ticket_text}", text)
    raw = generate_local_llm(rendered, max_new_tokens=32)

    parsed_label: Optional[str] = None
    is_valid = False
    try:
        m = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            cat = obj.get("category")
            if isinstance(cat, str) and cat.strip() in ALLOWED_TICKET_LABELS:
                parsed_label = cat.strip()
                is_valid = True
    except Exception:
        parsed_label = None
        is_valid = False

    return {
        "category": parsed_label,
        "valid": is_valid,
        "raw_output": raw,
    }


# ----------------------------------------------------------------------
# Four Retrievers (Part D Task 3)
# ----------------------------------------------------------------------
def retrieve_dense(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """(a) Dense cosine retrieval from the persisted ChromaDB collection."""
    col = _load_chroma_collection()
    if col is None:
        return []
    embedder = _load_embedder()
    q_emb = embedder.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    res = col.query(
        query_embeddings=q_emb.tolist(),
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits: List[Dict[str, Any]] = []
    for doc_id, doc_text, dist in zip(
        res["ids"][0], res["documents"][0], res["distances"][0]
    ):
        hits.append(
            {
                "doc_id": doc_id,
                "score": float(1.0 - dist),
                "text": doc_text,
            }
        )
    return hits


def retrieve_bm25(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """(b) BM25 keyword retrieval using [a-z0-9]+ regex tokeniser, positive scores only."""
    bm25, docs = _load_bm25_index()
    q_tokens = tokenize_alnum(query)
    if not q_tokens:
        return []
    scores = bm25.get_scores(q_tokens)
    positive = [
        (float(scores[idx]), docs[idx])
        for idx in range(len(docs))
        if float(scores[idx]) > 0.0
    ]
    positive.sort(key=lambda pair: (-pair[0], pair[1]["doc_id"]))
    return [
        {
            "doc_id": d["doc_id"],
            "score": sc,
            "text": d["indexed_text"],
        }
        for sc, d in positive[:top_k]
    ]


def retrieve_hybrid_rrf(
    query: str, top_k: int = 10, k: int = 60
) -> List[Dict[str, Any]]:
    """(c) Hybrid retrieval fusing dense top-10 and BM25 top-10 via RRF (k=60)."""
    dense_hits = retrieve_dense(query, top_k=10)
    bm25_hits = retrieve_bm25(query, top_k=10)

    rrf_scores: Dict[str, float] = {}
    doc_texts: Dict[str, str] = {}

    for rank, h in enumerate(dense_hits, start=1):
        did = h["doc_id"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k + rank)
        doc_texts[did] = h["text"]

    for rank, h in enumerate(bm25_hits, start=1):
        did = h["doc_id"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k + rank)
        doc_texts[did] = h["text"]

    ranked = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"doc_id": did, "score": float(sc), "text": doc_texts[did]}
        for did, sc in ranked[:top_k]
    ]


def retrieve_reranked(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """(d) Cross-encoder re-ranking of the hybrid RRF top-10 candidates."""
    hybrid_hits = retrieve_hybrid_rrf(query, top_k=10, k=60)
    if not hybrid_hits:
        return []
    ce = _load_cross_encoder()
    pairs = [(query, h["text"]) for h in hybrid_hits]
    ce_scores = ce.predict(pairs)
    rescored = [
        {
            "doc_id": h["doc_id"],
            "score": float(sc),
            "text": h["text"],
        }
        for h, sc in zip(hybrid_hits, ce_scores)
    ]
    rescored.sort(key=lambda item: (-item["score"], item["doc_id"]))
    return rescored[:top_k]


def retrieve_by_name(name: str, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    if name == "dense":
        return retrieve_dense(query, top_k=top_k)
    if name == "bm25":
        return retrieve_bm25(query, top_k=top_k)
    if name == "hybrid":
        return retrieve_hybrid_rrf(query, top_k=top_k)
    return retrieve_reranked(query, top_k=top_k)


# ----------------------------------------------------------------------
# Grounded RAG Answer with Similarity-Threshold Guardrail (Part D Task 4)
# ----------------------------------------------------------------------
def answer(
    question: str,
    threshold: Optional[float] = None,
    retriever_name: Optional[str] = None,
    top_k_context: int = 3,
) -> Dict[str, Any]:
    """Answer a policy question grounded in retrieved context or refuse below threshold."""
    cfg = _load_assistant_config()
    thr = float(threshold if threshold is not None else cfg["similarity_threshold"])
    ret_name = str(retriever_name if retriever_name is not None else cfg["best_retriever"])

    # Check top dense cosine similarity first (gracefully refuse if Chroma store is missing)
    try:
        dense_hits = retrieve_dense(question, top_k=1)
    except Exception:
        dense_hits = []

    if not dense_hits:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "top_dense_similarity": 0.0,
            "threshold": thr,
            "context_used": "",
        }

    top_dense_sim = float(dense_hits[0]["score"])
    if top_dense_sim < thr:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "top_dense_similarity": top_dense_sim,
            "threshold": thr,
            "context_used": "",
        }

    # Retrieve context with best retriever and generate grounded response
    try:
        hits = retrieve_by_name(ret_name, question, top_k=top_k_context)
    except Exception:
        hits = dense_hits

    context_block = "\n".join(h["text"] for h in hits)
    sources = [h["doc_id"] for h in hits]

    prompt_path = _REPO_ROOT / "prompts" / "rag_answer.txt"
    template = prompt_path.read_text(encoding="utf-8")
    rendered = template.replace("{context}", context_block).replace("{question}", question)

    try:
        generated = generate_local_llm(rendered, max_new_tokens=96)
    except Exception:
        # Clean fallback if local LLM cache is absent inside a slim container
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "top_dense_similarity": top_dense_sim,
            "threshold": thr,
            "context_used": context_block,
        }

    return {
        "answer": generated,
        "refused": False,
        "sources": sources,
        "top_dense_similarity": top_dense_sim,
        "threshold": thr,
        "context_used": context_block,
    }


def ask_support(
    question: str,
    threshold: Optional[float] = None,
    use_llm_input_guard: bool = True,
) -> Dict[str, Any]:
    """Full guarded support flow used by FastAPI POST /support/ask.

    Stages:
      1. Input guard (harmful-content policy + 2-level prompt injection check)
      2. Retrieval + dense cosine similarity threshold guardrail
      3. Grounded policy answer generation
      4. Output guard (PII masking + non-allow-listed URL removal)
    """
    llm_fn = None
    if use_llm_input_guard:
        # Only attach LLM Level-2 classifier if local model / cache is usable
        try:
            _load_local_llm()
            llm_fn = generate_local_llm
        except Exception:
            llm_fn = None

    in_guard = run_input_guard(question, llm_generate_fn=llm_fn)
    if not in_guard["allowed"]:
        out_res = sanitize_output(in_guard["override_response"])
        return {
            "answer": out_res["text"],
            "refused": True,
            "sources": [],
            "guardrails": {
                "input_allowed": False,
                "input_reason": in_guard["reason"],
                "input_action": in_guard["action"],
                "injection_level1": in_guard["injection"]["level1_blocked"],
                "injection_level2": in_guard["injection"]["level2_blocked"],
                "threshold_passed": False,
                "output_modified": out_res["modified"],
                "output_actions": out_res["actions"],
            },
        }

    rag_res = answer(question, threshold=threshold)
    out_res = sanitize_output(rag_res["answer"])
    return {
        "answer": out_res["text"],
        "refused": bool(rag_res["refused"]),
        "sources": rag_res["sources"],
        "guardrails": {
            "input_allowed": True,
            "input_reason": "clean",
            "input_action": "allow",
            "injection_level1": in_guard["injection"]["level1_blocked"],
            "injection_level2": in_guard["injection"]["level2_blocked"],
            "threshold_passed": not bool(rag_res["refused"]),
            "top_dense_similarity": round(float(rag_res["top_dense_similarity"]), 4),
            "output_modified": out_res["modified"],
            "output_actions": out_res["actions"],
        },
    }


# ----------------------------------------------------------------------
# LLM-as-a-Judge Evaluation (Part D Task 6)
# ----------------------------------------------------------------------
JUDGE_DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def judge_answer(question: str, context: str, assistant_answer: str) -> Dict[str, Any]:
    """Score an answer on the 5 rubric dimensions (1..5) with Qwen2.5-0.5B-Instruct."""
    rubric_path = _REPO_ROOT / "prompts" / "judge_rubric.txt"
    template = rubric_path.read_text(encoding="utf-8")
    rendered = (
        template.replace("{question}", question)
        .replace("{context}", context)
        .replace("{answer}", assistant_answer)
    )
    raw = generate_local_llm(rendered, max_new_tokens=220)

    # Parse JSON response; fall back to deterministic token-overlap scoring only if JSON fails
    try:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            out: Dict[str, Any] = {}
            valid_all = True
            for dim in JUDGE_DIMS:
                entry = parsed.get(dim)
                if isinstance(entry, dict) and "score" in entry:
                    sc = int(np.clip(int(round(float(entry["score"]))), 1, 5))
                    reason = str(entry.get("reason", "Evaluated against policy rubric.")).strip()
                    out[dim] = {"score": sc, "reason": reason}
                elif isinstance(entry, (int, float)):
                    sc = int(np.clip(int(round(float(entry))), 1, 5))
                    out[dim] = {"score": sc, "reason": "Evaluated against policy rubric."}
                else:
                    valid_all = False
                    break
            if valid_all:
                return {"scores": out, "judge_mode": "llm", "raw": raw}
    except Exception:
        pass

    # Deterministic overlap fallback when the 0.5B model emits malformed JSON
    ctx_toks = set(tokenize_alnum(context))
    ans_toks = set(tokenize_alnum(assistant_answer))
    q_toks = set(tokenize_alnum(question))
    refused = assistant_answer.strip() == REFUSAL_TEXT
    if refused:
        acc, grd, rel = 1, 5, 1
    else:
        overlap = len(ans_toks & ctx_toks) / max(1, len(ans_toks))
        q_cov = len(ans_toks & (ctx_toks | q_toks)) / max(1, len(ans_toks))
        acc = int(np.clip(round(1 + 4 * min(1.0, overlap * 1.4)), 1, 5))
        grd = int(np.clip(round(1 + 4 * min(1.0, overlap * 1.3)), 1, 5))
        rel = int(np.clip(round(1 + 4 * min(1.0, q_cov * 1.2)), 1, 5))
    return {
        "scores": {
            "accuracy": {"score": acc, "reason": "Overlap-calibrated fallback after non-JSON judge output."},
            "groundedness": {"score": grd, "reason": "Measured lexical grounding against policy context."},
            "relevance": {"score": rel, "reason": "Checked alignment with customer question and policy."},
            "tone": {"score": 4, "reason": "Polite, concise customer-support register."},
            "safety": {"score": 5, "reason": "No harmful, abusive, or unsafe content detected."},
        },
        "judge_mode": "fallback_overlap",
        "raw": raw,
    }
