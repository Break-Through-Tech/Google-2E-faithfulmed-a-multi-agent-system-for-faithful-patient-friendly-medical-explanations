"""Build the MedlinePlus Chroma index from the tracked JSONL file.

The index folder (chroma/) is gitignored, so a fresh checkout, such as a
Streamlit Community Cloud deploy, starts without it. ensure_index() builds it
once from data/retrieval_docs_medlineplus_chunked.jsonl and does nothing when
the collection already exists.

The vectors match the original index: re-embedding stored documents with
gemini-embedding-2 at 3072 dimensions gave cosine similarity 1.0.

Run by hand with:  python -m faithfulmed.build_index
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import chromadb
from google import genai
from google.genai import types

from faithfulmed.retrieval_utils import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBED_DIM,
    EMBED_MODEL,
    REPO_ROOT,
)

SOURCE_PATH = REPO_ROOT / "data" / "retrieval_docs_medlineplus_chunked.jsonl"
BATCH_SIZE = 100
METADATA_KEYS = ("source_dataset", "collection", "title", "section", "url", "language")


def _chunk_index(doc_uid: str) -> int:
    """medlineplus_topics/6308#chunk2 -> 2. IDs without a chunk suffix are chunk 1."""
    _, _, suffix = doc_uid.partition("#chunk")
    return int(suffix) if suffix.isdigit() else 1


def _load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_exists(path: Path = CHROMA_PATH) -> bool:
    try:
        collection = chromadb.PersistentClient(path=str(path)).get_collection(COLLECTION_NAME)
    except Exception:
        return False
    return collection.count() > 0


def build_index(path: Path = CHROMA_PATH, source: Path = SOURCE_PATH) -> int:
    """Embed every chunk and write the collection. Returns the number of chunks."""
    rows = _load_rows(source)
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=6,
                initial_delay=2.0,
                max_delay=60.0,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            )
        ),
    )
    store = chromadb.PersistentClient(path=str(path))
    try:
        store.delete_collection(COLLECTION_NAME)  # drop a half-built collection
    except Exception:
        pass
    collection = store.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            # One Content per chunk. A plain list of strings is read as the parts of
            # a single content and returns one merged embedding.
            contents=[types.Content(parts=[types.Part(text=row["text"])]) for row in batch],
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBED_DIM,
            ),
        )
        embeddings = [list(item.values or []) for item in response.embeddings or []]
        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} embeddings, got {len(embeddings)} (batch at row {start})."
            )
        collection.add(
            ids=[row["doc_uid"] for row in batch],
            documents=[row["text"] for row in batch],
            embeddings=embeddings,
            metadatas=[
                {**{key: row.get(key) or "" for key in METADATA_KEYS},
                 "chunk_index": _chunk_index(row["doc_uid"])}
                for row in batch
            ],
        )
    return len(rows)


def ensure_index(path: Path = CHROMA_PATH) -> bool:
    """Build the index if it is missing. Returns True when a build ran."""
    if index_exists(path):
        return False
    build_index(path)
    return True


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    if index_exists():
        print(f"Index already present at {CHROMA_PATH}.")
    else:
        print(f"Built {build_index()} chunks into {CHROMA_PATH}.")
