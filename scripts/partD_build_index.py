"""Build and verify the persisted ChromaDB retrieval index for Part D.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_build_index.py

Rebuilds ``chroma_store/`` (gitignored) from ``data/help_center.json`` using:
- Indexed string format: ``"<doc_id>: <text>"``
- Normalised 384-dim embeddings from ``sentence-transformers/all-MiniLM-L6-v2``
- ChromaDB cosine distance space (``hnsw:space = "cosine"``)
- Metadata: ``{"doc_id": <doc_id>, "category": <2-letter code after ZPOL->}``
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HOME", r"D:\Tools\hf-cache")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center_policies"
EXPECTED_DIM = 384


def load_help_center(path: str = "data/help_center.json") -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_index(
    help_center_path: str = "data/help_center.json",
    chroma_dir: str = CHROMA_DIR,
) -> Dict[str, Any]:
    """Rebuild the persisted ChromaDB cosine collection and run all assertions."""
    docs = load_help_center(help_center_path)
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    metadatas = [
        {
            "doc_id": d["doc_id"],
            "category": d["doc_id"].split("-")[1],
        }
        for d in docs
    ]

    max_len_raw = max(len(t) for t in raw_texts)
    max_len_indexed = max(len(t) for t in indexed_texts)

    # Verify RecursiveCharacterTextSplitter(chunk_size=300) keeps 1 doc == 1 chunk
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    raw_chunks = [splitter.split_text(t) for t in raw_texts]
    idx_chunks = [splitter.split_text(t) for t in indexed_texts]
    assert all(len(c) == 1 for c in raw_chunks), "Expected 1 chunk per raw policy text"
    assert all(len(c) == 1 for c in idx_chunks), "Expected 1 chunk per indexed policy string"

    # Compute normalised embeddings and assert dimension & unit length
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = embedder.encode(
        indexed_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    assert embeddings.shape == (len(docs), EXPECTED_DIM), (
        f"Unexpected embedding shape: {embeddings.shape}"
    )
    norms = np.linalg.norm(embeddings, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    assert max_norm_err < 1e-6, f"Embeddings not unit length: max_err={max_norm_err}"

    # Recreate persisted ChromaDB store cleanly with cosine space
    chroma_path = Path(chroma_dir)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
    chroma_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )
    count = int(collection.count())
    assert count == len(docs), f"Expected {len(docs)} indexed docs, got {count}"

    # Demonstrate metadata-filtered query restricted to refund policies (category == "RF")
    demo_query = "I received the wrong dish and want my money back"
    q_emb = embedder.encode(
        [demo_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    demo_res = collection.query(
        query_embeddings=q_emb.tolist(),
        n_results=3,
        where={"category": "RF"},
        include=["documents", "metadatas", "distances"],
    )
    demo_hits = []
    for doc_id, doc_text, meta, dist in zip(
        demo_res["ids"][0],
        demo_res["documents"][0],
        demo_res["metadatas"][0],
        demo_res["distances"][0],
    ):
        demo_hits.append(
            {
                "doc_id": doc_id,
                "category": meta["category"],
                "distance": float(dist),
                "similarity": float(1.0 - dist),
                "text": doc_text,
            }
        )

    return {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "collection_name": COLLECTION_NAME,
        "count": count,
        "vector_dim": EXPECTED_DIM,
        "max_norm_err": max_norm_err,
        "max_len_raw": max_len_raw,
        "max_len_indexed": max_len_indexed,
        "total_chunks_raw": sum(len(c) for c in raw_chunks),
        "total_chunks_indexed": sum(len(c) for c in idx_chunks),
        "demo_query": demo_query,
        "demo_filter": {"category": "RF"},
        "demo_hits": demo_hits,
    }


def main() -> None:
    info = build_index()
    print(
        f"Index built | collection={info['collection_name']} | count={info['count']} | "
        f"dim={info['vector_dim']} | max_norm_err={info['max_norm_err']:.2e} | "
        f"max_len_raw={info['max_len_raw']} | max_len_indexed={info['max_len_indexed']} | "
        f"chunks={info['total_chunks_indexed']}/18"
    )
    print(f"Metadata-filtered demo query ({info['demo_filter']}): '{info['demo_query']}'")
    for rank, hit in enumerate(info["demo_hits"], start=1):
        print(
            f"  #{rank} {hit['doc_id']} (cat={hit['category']}, sim={hit['similarity']:.4f}): {hit['text']}"
        )


if __name__ == "__main__":
    main()
