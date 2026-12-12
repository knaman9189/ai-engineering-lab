"""Hybrid semantic search: BM25 + vectors, fused with RRF, filtered and reranked."""

from .models import Document, SearchRequest, SearchHit, ValidationError
from .engine import SearchEngine

__all__ = ["Document", "SearchRequest", "SearchHit", "ValidationError", "SearchEngine"]
__version__ = "0.1.0"
