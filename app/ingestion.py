"""
app/ingestion.py

Loads and indexes the synthetic counselling documents.

Pipeline:
1. Read data/counselling_docs/documents.json.
2. Build a BM25 index (rank-bm25) over document content.
3. Encode document content with a sentence-transformers model and store
   the resulting numpy matrix for cosine-similarity retrieval.

No vector database is used — the corpus is small (25 docs) so an
in-memory numpy matrix is sufficient and avoids heavyweight dependencies.
"""

from __future__ import annotations

import json
import os
import re
import logging
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DOCS_PATH = Path(__file__).parent.parent / "data" / "counselling_docs" / "documents.json"
# Using paraphrase-multilingual-MiniLM-L12-v2 to support Hindi Roman-script queries
DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ---------------------------------------------------------------------------
# Text pre-processing helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> list[str]:
    """
    Simple whitespace + punctuation tokeniser for BM25.
    Lower-cases and strips common punctuation.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def _doc_to_text(doc: dict[str, Any]) -> str:
    """
    Concatenate the most informative fields of a counselling document
    into a single string for indexing.
    """
    parts = [
        str(doc.get("title", "") or ""),
        str(doc.get("content", "") or ""),
        str(doc.get("college_name", "") or ""),
        str(doc.get("state", "") or ""),
        str(doc.get("session_year", "") or ""),   # None -> '' (not 'None')
    ]
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# CounsellingIndex — the main artifact produced by this module
# ---------------------------------------------------------------------------

class CounsellingIndex:
    """
    In-memory index for the counselling corpus.

    Attributes
    ----------
    docs : list[dict]
        Original document dicts loaded from JSON.
    bm25 : BM25Okapi
        Sparse BM25 index.
    embeddings : np.ndarray  shape=(n_docs, embedding_dim)
        Dense sentence embeddings (float32).
    model : SentenceTransformer
        Loaded model — kept so callers can encode queries with it.
    """

    def __init__(
        self,
        docs: list[dict[str, Any]],
        bm25: BM25Okapi,
        embeddings: np.ndarray,
        model: SentenceTransformer,
    ) -> None:
        self.docs = docs
        self.bm25 = bm25
        self.embeddings = embeddings
        self.model = model

    def __len__(self) -> int:
        return len(self.docs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_index(
    docs_path: str | Path = DEFAULT_DOCS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
) -> CounsellingIndex:
    """
    Load counselling documents and build BM25 + dense embedding indexes.

    Parameters
    ----------
    docs_path : path to documents.json
    model_name : sentence-transformers model identifier

    Returns
    -------
    CounsellingIndex
    """
    docs_path = Path(docs_path)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents file not found: {docs_path}")

    logger.info("Loading counselling documents from %s", docs_path)
    with open(docs_path, encoding="utf-8") as fh:
        docs: list[dict[str, Any]] = json.load(fh)

    if not docs:
        raise ValueError("documents.json is empty.")

    logger.info("Loaded %d documents. Building BM25 index …", len(docs))
    texts = [_doc_to_text(doc) for doc in docs]
    tokenised = [_tokenise(t) for t in texts]
    bm25 = BM25Okapi(tokenised)

    logger.info("Loading sentence-transformer model: %s …", model_name)
    model = SentenceTransformer(model_name, device="cpu")

    logger.info("Encoding %d documents …", len(docs))
    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # pre-normalise for cosine via dot-product
    ).astype(np.float32)

    logger.info("Index ready. Embedding matrix shape: %s", embeddings.shape)
    return CounsellingIndex(docs=docs, bm25=bm25, embeddings=embeddings, model=model)
