import json
import sys
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

CHUNKS_PATH = Path("data/chunks.json")
INDEX_PATH = Path("data/embeddings.npz")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
BATCH_SIZE = 50


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def load_searchable_chunks() -> list[dict]:
    if not CHUNKS_PATH.is_file():
        raise FileNotFoundError(f"Run chunk_markdown.py first: missing {CHUNKS_PATH}")
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    # Exclude Table of Contents so index rows don't masquerade as answers
    return [c for c in chunks if c["chunk_type"] != "toc"]


def build_or_load_index(
    chunks: list[dict], client: genai.Client
) -> tuple[list[str], np.ndarray]:
    expected_ids = [c["id"] for c in chunks]

    if INDEX_PATH.is_file():
        cached = np.load(INDEX_PATH, allow_pickle=False)
        cached_ids = cached["ids"].tolist()
        if cached_ids == expected_ids:
            return cached_ids, cached["vectors"]
        print("[index stale: chunk IDs changed, rebuilding...]", file=sys.stderr)

    print(f"[embedding {len(chunks)} chunks with {EMBED_MODEL} ({EMBED_DIM}d)]", file=sys.stderr)
    all_vecs: list[list[float]] = []
    texts = [c["text"] for c in chunks]

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBED_DIM,
            ),
        )
        all_vecs.extend(emb.values for emb in resp.embeddings)

    vectors = l2_normalize(np.asarray(all_vecs, dtype=np.float32))
    np.savez(INDEX_PATH, ids=np.asarray(expected_ids), vectors=vectors)
    print(f"[saved {INDEX_PATH}]", file=sys.stderr)
    return expected_ids, vectors


def search(
    query: str,
    chunks_by_id: dict[str, dict],
    ids: list[str],
    vectors: np.ndarray,
    client: genai.Client,
    top_k: int = 3,
) -> list[tuple[float, dict]]:
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    q_vec = l2_normalize(np.asarray(resp.embeddings[0].values, dtype=np.float32))
    scores = vectors @ q_vec
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks_by_id[ids[i]]) for i in top_idx]


def print_results(query: str, hits: list[tuple[float, dict]]) -> None:
    print(f"\nQ: {query}")
    print("-" * 72)
    for rank, (score, chunk) in enumerate(hits, start=1):
        lines = chunk["text"].splitlines()
        preview = lines[1][:75] if len(lines) > 1 else ""
        img = f" | img={Path(chunk['image_path']).name}" if chunk["image_path"] else ""
        print(
            f"  #{rank} score={score:.4f} | {chunk['id']} ({chunk['chunk_type']}, "
            f"p.{chunk['report_page']}){img}"
        )
        print(f"     {preview}")


def main() -> None:
    chunks = load_searchable_chunks()
    chunks_by_id = {c["id"]: c for c in chunks}

    # Default smoke suite: chart-only number, timeline deal, prose stat, and out-of-scope
    queries = (
        [" ".join(sys.argv[1:])]
        if len(sys.argv) > 1
        else [
            "How many newly funded generative AI companies were there in 2025?",
            "How much did OpenAI pay to acquire Jony Ive's startup IO?",
            "What happened to employment for software developers ages 22 to 25?",
            "What was Anthropic's annual compute spend in 2025?",  # Not in pp. 1–10!
        ]
    )

    with genai.Client() as client:
        ids, vectors = build_or_load_index(chunks, client)
        for q in queries:
            print_results(q, search(q, chunks_by_id, ids, vectors, client, top_k=3))


if __name__ == "__main__":
    main()

# Run the script with a specific query :
# uv run --env-file .env search_baseline.py "How much did OpenAI pay to acquire Jony Ive's startup IO?" 
# read here : https://en.wikipedia.org/wiki/Io_(company)