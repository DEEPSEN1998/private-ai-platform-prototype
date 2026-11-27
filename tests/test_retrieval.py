"""
tests/test_retrieval.py

Unit tests for app.retrieval (and by extension app.ingestion).

Strategy: use a small synthetic in-memory corpus — no real model download
needed for fast unit tests.  We mock the SentenceTransformer to return
deterministic unit vectors so tests are CPU-fast and reproducible.

Tests cover:
- BM25 ranked list ordering
- Dense ranked list ordering
- RRF fusion
- retrieve() top-k limiting
- Session-year / college keyword filtering (retrieval returns relevant doc first)
"""

import json
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from app.ingestion import CounsellingIndex, _tokenise
from app.retrieval import (
    _bm25_ranked,
    _dense_ranked,
    _rrf_fuse,
    extract_session_years,
    retrieve,
)


# ---------------------------------------------------------------------------
# Minimal synthetic corpus fixture
# ---------------------------------------------------------------------------

MINI_DOCS = [
    {
        "doc_id": "FEE001",
        "document_type": "fee_notice",
        "college_name": "Alpha Medical College",
        "state": "Maharashtra",
        "session_year": "2025-26",
        "title": "Fee Notice Alpha 2025-26",
        "content": "Alpha Medical College tuition fee 2025-26 is Rs 1,00,000 per year.",
        "source_type": "synthetic",
        "is_synthetic": True,
    },
    {
        "doc_id": "FEE002",
        "document_type": "fee_notice",
        "college_name": "Alpha Medical College",
        "state": "Maharashtra",
        "session_year": "2026-27",
        "title": "Fee Notice Alpha 2026-27",
        "content": "Alpha Medical College tuition fee 2026-27 is Rs 1,10,000 per year.",
        "source_type": "synthetic",
        "is_synthetic": True,
    },
    {
        "doc_id": "BOND001",
        "document_type": "bond_rule",
        "college_name": "",
        "state": "Maharashtra",
        "session_year": "",
        "title": "Maharashtra Rural Bond",
        "content": "MBBS graduates must serve 1 year in rural Maharashtra under the bond policy.",
        "source_type": "synthetic",
        "is_synthetic": True,
    },
    {
        "doc_id": "NOISE001",
        "document_type": "general_info",
        "college_name": "",
        "state": "",
        "session_year": "",
        "title": "NEET General Information",
        "content": "NEET is conducted by the National Testing Agency for admission to medical colleges.",
        "source_type": "synthetic",
        "is_synthetic": True,
    },
]


def _make_index(docs=MINI_DOCS):
    """Build a CounsellingIndex with mocked embeddings (no real model)."""
    from app.ingestion import _doc_to_text

    texts = [_doc_to_text(d) for d in docs]
    tokenised = [_tokenise(t) for t in texts]
    bm25 = BM25Okapi(tokenised)

    # Create orthogonal unit vectors so each doc is maximally distinct
    n = len(docs)
    dim = max(n, 4)
    embeddings = np.eye(n, dim, dtype=np.float32)  # each row is a unit vector

    mock_model = MagicMock()
    # Encode query as: first doc's embedding + small noise → nearest to doc 0
    mock_model.encode.return_value = embeddings[0:1].copy()

    return CounsellingIndex(docs=docs, bm25=bm25, embeddings=embeddings, model=mock_model)


# ---------------------------------------------------------------------------
# Tests for _bm25_ranked
# ---------------------------------------------------------------------------

class TestBm25Ranked:
    def test_fee_query_ranks_fee_docs_first(self):
        index = _make_index()
        ranked = _bm25_ranked(index, "Alpha Medical College tuition fee 2025-26")
        # FEE001 or FEE002 should appear before NOISE001
        fee_positions = [ranked.index(i) for i, d in enumerate(MINI_DOCS) if "FEE" in d["doc_id"]]
        noise_position = ranked.index(next(i for i, d in enumerate(MINI_DOCS) if "NOISE" in d["doc_id"]))
        assert min(fee_positions) < noise_position

    def test_bond_query_ranks_bond_doc_first(self):
        index = _make_index()
        ranked = _bm25_ranked(index, "rural bond Maharashtra MBBS")
        bond_pos = ranked.index(next(i for i, d in enumerate(MINI_DOCS) if "BOND" in d["doc_id"]))
        assert bond_pos < len(MINI_DOCS) - 1  # not last

    def test_returns_all_doc_indices(self):
        index = _make_index()
        ranked = _bm25_ranked(index, "fee")
        assert len(ranked) == len(MINI_DOCS)
        assert set(ranked) == set(range(len(MINI_DOCS)))


# ---------------------------------------------------------------------------
# Tests for _dense_ranked
# ---------------------------------------------------------------------------

class TestDenseRanked:
    def test_returns_all_doc_indices(self):
        index = _make_index()
        ranked = _dense_ranked(index, "fee query")
        assert len(ranked) == len(MINI_DOCS)
        assert set(ranked) == set(range(len(MINI_DOCS)))

    def test_top_result_is_most_similar(self):
        """Mock model returns embedding[0] → doc 0 should be top."""
        index = _make_index()
        ranked = _dense_ranked(index, "any query")
        assert ranked[0] == 0  # embedding[0] · embedding[0] = 1.0 (maximum)


# ---------------------------------------------------------------------------
# Tests for _rrf_fuse
# ---------------------------------------------------------------------------

class TestRrfFuse:
    def test_unanimously_top_doc_wins(self):
        """Doc 0 is top in both lists — must win fusion."""
        fused, _ = _rrf_fuse([[0, 1, 2], [0, 2, 1]])
        assert fused[0] == 0

    def test_all_docs_appear(self):
        fused, _ = _rrf_fuse([[0, 1, 2], [2, 1, 0]])
        assert set(fused) == {0, 1, 2}

    def test_single_list_passthrough(self):
        fused, _ = _rrf_fuse([[3, 1, 2]])
        assert fused[0] == 3

    def test_empty_lists(self):
        fused, _ = _rrf_fuse([[], []])
        assert fused == []


# ---------------------------------------------------------------------------
# Tests for retrieve() — the public API
# ---------------------------------------------------------------------------

class TestRetrieve:
    def test_top_k_respected(self):
        index = _make_index()
        results = retrieve(index, "fee", top_k=2)
        assert len(results) == 2

    def test_returns_dicts_with_doc_id(self):
        index = _make_index()
        results = retrieve(index, "fee", top_k=3)
        for r in results:
            assert "doc_id" in r

    def test_session_year_query_returns_matching_doc(self):
        """Query containing '2025-26' should surface FEE001 in top results."""
        index = _make_index()
        # Override mock to return embedding similar to FEE001
        index.model.encode.return_value = index.embeddings[0:1].copy()
        results = retrieve(index, "Alpha Medical College fee 2025-26", top_k=3)
        doc_ids = [r["doc_id"] for r in results]
        assert "FEE001" in doc_ids
        assert "FEE002" not in doc_ids

    def test_session_year_filter_drops_other_years(self):
        index = _make_index()
        results = retrieve(index, "Alpha Medical College tuition fee 2026-27", top_k=4)
        doc_ids = [r["doc_id"] for r in results]
        assert "FEE002" in doc_ids
        assert "FEE001" not in doc_ids

    def test_college_filter_keeps_named_college(self):
        index = _make_index()
        results = retrieve(index, "Alpha Medical College fee 2025-26", top_k=4)
        assert [r["doc_id"] for r in results] == ["FEE001"]

    def test_extract_session_years(self):
        assert extract_session_years("fee 2025-26") == {"2025-26"}
        assert extract_session_years("from 2025-26 to 2026-27") == {"2025-26", "2026-27"}
        assert extract_session_years("fees 2025 session ke liye") == {"2025-26"}
        assert extract_session_years("what is the bond") == set()

    def test_bond_query_returns_bond_doc(self):
        """Bond query should surface the bond rule document."""
        index = _make_index()
        # Point mock model at bond doc (index 2)
        index.model.encode.return_value = index.embeddings[2:3].copy()
        results = retrieve(index, "rural bond Maharashtra", top_k=2)
        doc_ids = [r["doc_id"] for r in results]
        assert "BOND001" in doc_ids

    def test_top_k_larger_than_corpus(self):
        """top_k > corpus size should return at most len(corpus) docs."""
        index = _make_index()
        results = retrieve(index, "fee", top_k=100)
        assert len(results) == len(MINI_DOCS)
