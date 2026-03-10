#!/usr/bin/env python3
"""
RAG Query Engine - Step 9 of SEC RAG Pipeline
==============================================

Production-ready query engine combining semantic search with cross-encoder reranking
for accurate retrieval from both narrative text and structured financial facts.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S9QEngine.py --query "What was Microsoft's revenue in FY2025?"
    python S9QEngine.py --interactive
    python S9QEngine.py --query "Apple risk factors" --show-citations
    python S9QEngine.py --help

Features:
    - Hybrid search (narrative chunks + financial facts)
    - Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
    - Query classification (financial/narrative/comparative)
    - Company and form detection (auto-filtering)
    - Specialized answer generation
    - Interactive REPL mode
    - Citation formatting with source attribution
    - Comprehensive error handling and statistics

Architecture:
    1. Query Classification: Detects query type and extracts filters
    2. Hybrid Search: Searches both narrative and facts indexes
    3. Cross-Encoder Reranking: Refines results for relevance
    4. Context Assembly: Combines results with facts-first priority
    5. Answer Generation: Specialized strategies per query type
    6. Source Attribution: Includes citations with page numbers

Why This Approach:
    - Semantic search finds relevant content by meaning
    - Cross-encoder reranking improves precision
    - Hybrid search leverages both qualitative and quantitative data
    - Specialized answer generation tailors responses to query type
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"

DEFAULT_INDEX_DIR = Path("index")
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval/display controls
NARRATIVE_RETURN_K = 8          # return top 8 narrative chunks for evaluation/debug
NARRATIVE_CHUNK_CHARS = 2000    # chars of text to show per narrative chunk in output


FINANCIAL_KEYWORDS = {
    'revenue', 'income', 'profit', 'loss', 'earnings', 'eps', 'assets', 'liabilities',
    'equity', 'cash', 'margin', 'sales', 'operating', 'net', 'gross', 'debt',
    'dividend', 'share', 'shares', 'outstanding', 'diluted', 'basic', 'fy', 'q1', 'q2', 'q3', 'q4',
    'fiscal', 'quarter', 'annual', 'yearly', 'million', 'billion', 'trillion', '$'
}
TEMPORAL_KEYWORDS = {
    'change', 'growth', 'increase', 'decrease', 'compare', 'comparison', 'vs', 'versus',
    'trend', 'over time', 'yoy', 'year over year', 'qoq', 'quarter over quarter'
}

# Company aliases → canonical ticker
COMPANY_ALIASES: Dict[str, List[str]] = {
    "AAPL": ["AAPL", "APPLE", "APPLE INC", "APPLE INC."],
    "MSFT": ["MSFT", "MICROSOFT", "MICROSOFT CORPORATION"],
    "NVDA": ["NVDA", "NVIDIA", "NVIDIA CORPORATION"],
    "AMZN": ["AMZN", "AMAZON", "AMAZON.COM", "AMAZON COM"],
    "META": ["META", "META PLATFORMS", "FACEBOOK", "META PLATFORMS, INC."],
    "AVGO": ["AVGO", "BROADCOM", "BROADCOM INC"],
    "GOOG": ["GOOG", "ALPHABET", "GOOGLE", "ALPHABET INC"],
    "GOOGL": ["GOOGL"],
    "TSLA": ["TSLA", "TESLA", "TESLA, INC."],
    "ORCL": ["ORCL", "ORACLE", "ORACLE CORPORATION"],
    "PEP":  ["PEP", "PEPSICO"],
    "BAC":  ["BAC", "BANK OF AMERICA"],
    "BRK-B": ["BRK-B", "BRK.B", "BERKSHIRE", "BERKSHIRE HATHAWAY"],
    "JNJ":  ["JNJ", "JOHNSON & JOHNSON"],
    "LLY":  ["LLY", "ELI LILLY", "ELI LILLY AND COMPANY"],
    "PGR":  ["PGR", "PROGRESSIVE"],
    "XOM":  ["XOM", "EXXON", "EXXON MOBIL", "EXXONMOBIL", "EXXON MOBIL CORPORATION"],
    "HWM":  ["HWM", "HOWMET", "HOWMET AEROSPACE"],
    "LOW":  ["LOW", "LOWE'S", "LOWES"],
    "V":    ["V", "VISA"],
    "ABBV": ["ABBV", "ABBVIE"],
}

# Units → metric compatibility guards
UNITS_ALLOW: Dict[str, List[str]] = {
    "Revenue": ["USD"],
    "Net Income": ["USD"],
    "Operating Income": ["USD"],
    "Gross Profit": ["USD"],
    "Total Assets": ["USD"],
    "Total Liabilities": ["USD"],
    "Stockholders' Equity": ["USD"],
    "Cash And Equivalents": ["USD"],
    "Earnings Per Share Basic": ["USD/shares", "USD / shares", "USD per share", "USD/share", "USD per Shares"],
    "Earnings Per Share Diluted": ["USD/shares", "USD / shares", "USD per share", "USD/share", "USD per Shares"],
    "Diluted Shares Outstanding": ["shares", "SHARES"],
    "Common Shares Outstanding": ["shares", "SHARES"],
}


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class SearchResult:
    """Single search result with metadata."""
    id: str
    score: float  # cosine similarity (−1..1)
    text: str
    source_type: str  # 'narrative' or 'facts'
    metadata: Dict
    rerank_score: Optional[float] = None  # cross-encoder logit
    rerank_prob: Optional[float] = None  # sigmoid(logit)


@dataclass
class QueryResponse:
    """Complete query response with answer and sources."""
    query: str
    query_type: str
    answer: str
    sources: List[SearchResult]
    context_used: str
    processing_time: float


@dataclass
class QueryStats:
    """Statistics for query operations."""
    total_queries: int = 0
    queries_by_type: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    avg_processing_time: float = 0.0
    total_sources_retrieved: int = 0
    narrative_sources: int = 0
    facts_sources: int = 0
    reranking_enabled: bool = True
    errors: List[str] = field(default_factory=list)


# =============================================================================
# LOGGING SETUP
# =============================================================================

def setup_logging(verbose: bool):
    """
    Configure logging for console output.
    
    Args:
        verbose: If True, set DEBUG level; otherwise INFO
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)]
    )


# =============================================================================
# UTILITIES
# =============================================================================

def _norm_unit(u: Optional[str]) -> str:
    """Normalize unit string for comparison."""
    return (u or "").strip().lower().replace(" ", "")


def logistic(x: np.ndarray) -> np.ndarray:
    """Apply logistic sigmoid function."""
    return 1.0 / (1.0 + np.exp(-x))


def detect_companies(query: str) -> List[str]:
    """
    Detect company tickers from the user query.

    Handles:
    - apostrophes (Lowe's -> LOWES)
    - possessives (Amazon's -> AMAZON)

    Important guard:
    - Do NOT let 'vs' trigger ticker 'V'
    """

    q = query.upper().replace("’", "'")
    q = q.replace("'", "")
    q = " " + re.sub(r"[^A-Z0-9\.\-& ]", " ", q) + " "

    found: List[str] = []

    for ticker, aliases in COMPANY_ALIASES.items():
        for alias in aliases:
            a = alias.upper().replace("’", "'").replace("'", "")
            a = re.sub(r"[^A-Z0-9\.\-& ]", " ", a).strip()

            patterns = [f" {a} "]

            # Only allow possessive matching for aliases longer than 1 char.
            # This prevents "vs" from matching ticker "V".
            if len(a) > 1:
                patterns.append(f" {a}S ")

            for p in patterns:
                if p in q:
                    found.append(ticker)
                    break

            if ticker in found:
                break

    # Deduplicate while preserving order
    out: List[str] = []
    for t in found:
        if t not in out:
            out.append(t)

    return out


def detect_form(query: str) -> Optional[str]:
    """
    Detect SEC form type referenced in query.
    
    Args:
        query: User query string
        
    Returns:
        "10-K", "10-Q", or None
    """
    q = query.lower()
    if "10-k" in q or "annual" in q or "form 10-k" in q:
        return "10-K"
    if "10-q" in q or "quarter" in q or "q1" in q or "q2" in q or "q3" in q or "q4" in q or "form 10-q" in q:
        return "10-Q"
    return None

def detect_forms(query: str) -> List[str]:
    """
    Detect *all* SEC form types referenced in query (ordered, unique).

    Args:
        query: User query string

    Returns:
        List like ["10-K", "10-Q"] or [] if none detected.
    """
    q = query.lower()
    forms: List[str] = []
    # Preserve order as it appears in the query text
    candidates = [("10-k", "10-K"), ("10-q", "10-Q")]
    for token, label in candidates:
        if token in q:
            forms.append(label)
    # If user didn't explicitly type "10-k"/"10-q", infer from words
    if not forms:
        if "annual" in q or "form 10-k" in q:
            forms.append("10-K")
        if "quarter" in q or "form 10-q" in q or any(f"q{i}" in q for i in range(1,5)):
            forms.append("10-Q")
    # Unique while preserving order
    out: List[str] = []
    for f in forms:
        if f not in out:
            out.append(f)
    return out


# =============================================================================
# SECTION FILTER UTILITIES
# =============================================================================

def normalize_section_input(raw: Optional[str]) -> Optional[str]:
    """Normalize user-provided section input.

    Examples:
        "item 1a" -> "ITEM1A"
        "ITEM1A (RISK FACTORS)" -> "ITEM1A"
        "risk factors" -> "RISKFACTORS"

    Note: We keep this intentionally simple; for matching we generally use
    substring/contains filtering so exact normalization isn't required.
    """
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s:
        return None
    # Collapse whitespace and punctuation
    s = re.sub(r"[^A-Z0-9]+", "", s)
    return s or None


def infer_default_section_filter(query_text: str, form: Optional[str]) -> Optional[str]:
    ql = (query_text or "").lower()
    
    # Cybersecurity + 10-K → Item 1C
    if "cybersecurity" in ql and form == "10-K":
        return "ITEM1C"
    
    # Market risk → form-specific routing
    if "market risk" in ql:
        return "ITEM7A" if form == "10-K" else "ITEM3"
    
    # Controls → Item 9A
    if "controls" in ql or "internal control" in ql:
        return "ITEM9A"
    
    # Business/operations + 10-K → Item 1
    if ("business" in ql or "operations" in ql) and form == "10-K":
        return "ITEM1"
    
    # General risk → Item 1A (existing logic)
    if "risk" in ql:
        return "ITEM1A"
    
    return None


# =============================================================================
# INDEX LOADERS
# =============================================================================

def load_npz_index(npz_path: Path) -> Tuple[np.ndarray, List[str]]:
    """
    Load embeddings and IDs from NPZ file.
    
    Args:
        npz_path: Path to NPZ file
        
    Returns:
        Tuple of (embeddings, ids)
    """
    data = np.load(npz_path, allow_pickle=True)
    embeddings = data["embeddings"].astype(np.float32)
    ids = data["ids"].tolist()
    return embeddings, ids


def load_metadata(meta_path: Path) -> List[Dict]:
    """
    Load metadata from JSONL file.
    
    Args:
        meta_path: Path to JSONL file
        
    Returns:
        List of metadata dicts
    """
    metadata = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                metadata.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return metadata


# =============================================================================
# QUERY CLASSIFICATION
# =============================================================================

def classify_query(query: str) -> Dict[str, Union[str, float, List[str]]]:
    """
    Classify query to determine search strategy.
    
    Args:
        query: User query string
        
    Returns:
        Dict with type, scores, companies, time refs, form
    """
    ql = query.lower()
    
    financial_score = sum(1 for w in FINANCIAL_KEYWORDS if w in ql)
    temporal_score = sum(1 for w in TEMPORAL_KEYWORDS if w in ql)
    companies = detect_companies(query)
    form = detect_form(query)
    forms = detect_forms(query)
    
    # Determine query type
# Determine query type
    # NOTE: 'comparative' is reserved for *financial* comparisons.
    # Narrative comparisons (e.g., risk/regulatory/strategy) should be routed as 'narrative'.
    NARRATIVE_HINTS = {
        "risk", "risks", "risk factors", "strategy", "operations", "management", "cybersecurity",
        "regulatory", "regulation", "environmental", "climate", "supply chain", "litigation",
    }
    has_narrative_intent = any(w in ql for w in NARRATIVE_HINTS)
    has_financial_intent = financial_score >= 1
    has_compare_intent = temporal_score >= 1  # includes compare/vs/versus/etc.

    # Priority: narrative comparisons (e.g., risk/cyber/supply chain) should not be routed
    # into the facts-only comparative pipeline.
    if has_compare_intent and has_narrative_intent and not has_financial_intent:
        qtype = "narrative"
    # Priority: if user is comparing AND there's financial intent, treat as comparative
    elif has_compare_intent and has_financial_intent:
        qtype = "comparative"
    elif financial_score >= 2:
        qtype = "financial"
    elif has_narrative_intent:
        qtype = "narrative"
    else:
        qtype = "general"
    # Extract time references
    time_refs = re.findall(r"\b(Q[1-4]|FY|fiscal year|20\d{2}|202[0-9])\b", query, flags=re.IGNORECASE)
    
    return {
        "type": qtype,
        "financial_score": financial_score,
        "temporal_score": temporal_score,
        "companies": companies,
        "time_refs": list(sorted(set(time_refs), key=lambda x: time_refs.index(x))),
        "forms": forms,
        "form": (forms[0] if len(forms)==1 else None),
        "is_multi_company": len(companies) > 1,
    }


# =============================================================================
# INDEX SEARCHER
# =============================================================================

class IndexSearcher:
    """Search engine for a single index (narrative or facts)."""
    
    def __init__(self, npz_path: Path, meta_path: Path, embedding_model: str, *, debug_search: bool = False):
        """
        Initialize index searcher.
        
        Args:
            npz_path: Path to embeddings NPZ
            meta_path: Path to metadata JSONL
            embedding_model: SentenceTransformer model name
            debug_search: Enable debug logging
        """
        self.embeddings, self.ids = load_npz_index(npz_path)
        self.metadata = load_metadata(meta_path)
        self.model = SentenceTransformer(embedding_model, device="cpu")
        self.debug_search = debug_search
        
        # Verify L2 normalization
        norms = np.linalg.norm(self.embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            max_dev = float(np.max(np.abs(norms - 1.0)))
            logging.warning(f"Renormalizing index embeddings (max dev={max_dev:.3e})")
            self.embeddings = self.embeddings / np.clip(norms[:, None], 1e-12, None)
        
        # Validate lengths match
        assert len(self.embeddings) == len(self.ids) == len(self.metadata), \
            f"Mismatched lengths: emb={len(self.embeddings)}, ids={len(self.ids)}, meta={len(self.metadata)}"
    
    def _matches_filters(self, meta: Dict, filters: Dict) -> bool:
        """Check if metadata matches filters.

        Supports:
          - Exact match: filters={"ticker": ["AAPL"], "form": "10-K"}
          - Contains match: filters={"section_contains": "ITEM1A"}
        """
        for key, value in (filters or {}).items():
            # Contains / substring operator (case-insensitive, normalized for section-like fields)
            if key.endswith("_contains"):
                base_key = key[:-len("_contains")]
                mv = meta.get(base_key)
                mv_norm = normalize_section_input(mv) or ""
                if isinstance(value, list):
                    if not any((normalize_section_input(v) or "") in mv_norm for v in value):
                        return False
                else:
                    v_norm = normalize_section_input(value) or ""
                    if v_norm and v_norm not in mv_norm:
                        return False
                continue

            mv = meta.get(key)
            if isinstance(value, list):
                # For exact match lists, normalize to uppercase strings
                mv_u = str(mv).upper() if mv is not None else ""
                vals_u = {str(v).upper() for v in value}
                if mv_u not in vals_u:
                    return False
            else:
                if str(mv).upper() != str(value).upper():
                    return False
        return True
    
    def _apply_filters(self, filters: Optional[Dict]) -> List[int]:
        """Apply filters and return valid indices."""
        if not filters:
            return list(range(len(self.metadata)))
        
        out = []
        for i, m in enumerate(self.metadata):
            if self._matches_filters(m, filters):
                out.append(i)
        return out
    
    def search(self, query: str, k: int = 10, filters: Optional[Dict] = None) -> List[SearchResult]:
        """
        Search index for query.
        
        Args:
            query: Query string
            k: Number of results
            filters: Optional filters dict
            
        Returns:
            List of SearchResults
        """
        # Embed query
        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        
        # Compute similarities
        sims = self.embeddings @ q_emb
        
        # Apply filters
        valid = self._apply_filters(filters)
        if not valid:
            return []
        
        # Get top-k
        pairs = [(i, sims[i]) for i in valid]
        pairs.sort(key=lambda x: x[1], reverse=True)
        top_idx = [i for i, _ in pairs[:k]]
        
        # Build results
        out: List[SearchResult] = []
        for idx in top_idx:
            m = self.metadata[idx]
            
            # Debug logging for narrative
            if self.debug_search and m.get("source_type") == "narrative":
                try:
                    t = m.get("ticker")
                    ps = m.get("page_start")
                    pe = m.get("page_end")
                    logging.debug(f"Narrative match: {t} pages {ps}-{pe}")
                except Exception:
                    pass
            
            out.append(SearchResult(
                id=self.ids[idx],
                score=float(sims[idx]),
                text=m.get("text", ""),
                source_type=m.get("source_type", "unknown"),
                metadata=m,
            ))
        
        return out


# =============================================================================
# HYBRID SEARCH ENGINE
# =============================================================================

class HybridSearchEngine:
    """Hybrid search engine combining narrative and facts indexes."""
    
    def __init__(self,
                 index_dir: Path = DEFAULT_INDEX_DIR,
                 embedding_model: str = DEFAULT_EMBEDDING_MODEL,
                 reranker_model: str = DEFAULT_RERANKER_MODEL,
                 use_reranker: bool = True,
                 *,
                 debug_search: bool = False):
        """
        Initialize hybrid search engine.
        
        Args:
            index_dir: Directory containing index files
            embedding_model: SentenceTransformer model name
            reranker_model: Cross-encoder model name
            use_reranker: Enable cross-encoder reranking
            debug_search: Enable debug logging
        """
        self.index_dir = index_dir
        
        # Load indexes
        narr_npz = index_dir / "narrative_embeddings.npz"
        narr_meta = index_dir / "narrative_meta.jsonl"
        facts_npz = index_dir / "facts_embeddings.npz"
        facts_meta = index_dir / "facts_meta.jsonl"
        
        self.narrative_searcher: Optional[IndexSearcher] = None
        self.facts_searcher: Optional[IndexSearcher] = None
        
        if narr_npz.exists() and narr_meta.exists():
            self.narrative_searcher = IndexSearcher(narr_npz, narr_meta, embedding_model, debug_search=debug_search)
            logging.info(f"Loaded narrative index: {len(self.narrative_searcher.embeddings)} chunks")
        else:
            logging.warning("Narrative index not found")
        
        if facts_npz.exists() and facts_meta.exists():
            self.facts_searcher = IndexSearcher(facts_npz, facts_meta, embedding_model, debug_search=debug_search)
            logging.info(f"Loaded facts index: {len(self.facts_searcher.embeddings)} facts")
        else:
            logging.warning("Facts index not found")
        
        # Load reranker
        self.reranker: Optional[CrossEncoder] = None
        if use_reranker:
            try:
                self.reranker = CrossEncoder(reranker_model, device="cpu")
                logging.info(f"Loaded reranker: {reranker_model}")
            except Exception as e:
                logging.warning(f"Failed to load reranker: {e}")
                self.reranker = None
    
    def _rerank(self, query: str, results: List[SearchResult]) -> List[SearchResult]:
        """
        Rerank results using cross-encoder.
        
        Args:
            query: Query string
            results: Initial results
            
        Returns:
            Reranked results
        """
        if not self.reranker or not results:
            return results
        
        try:
            pairs = [(query, r.text) for r in results]
            logits = self.reranker.predict(pairs, show_progress_bar=False).astype(float)
            probs = logistic(logits)
            
            for r, lo, pr in zip(results, logits, probs):
                r.rerank_score = float(lo)
                r.rerank_prob = float(pr)
        except Exception as e:
            logging.warning(f"Reranking failed: {e}")
        
        return results
    
    def _apply_recency_boost(self, query: str, results: List[SearchResult]) -> List[SearchResult]:
        """
        Apply recency boost when query contains temporal keywords.
        Form-aware: uses different thresholds for 10-K (annual) vs 10-Q (quarterly).
        
        Args:
            query: Query string
            results: Search results
            
        Returns:
            Results with adjusted scores
        """
        # Detect temporal keywords
        query_lower = query.lower()
        temporal_keywords = ["most recent", "latest", "current", "newest", "recent", "last"]
        has_temporal = any(keyword in query_lower for keyword in temporal_keywords)
        
        if not has_temporal:
            return results
        
        # Filter to facts only (narrative chunks don't have filing dates in same format)
        facts = [r for r in results if r.source_type == "facts"]
        
        if not facts:
            return results
        
        # Extract dates and find most recent
        dates_valid = []
        for r in facts:
            # Try filed_date first, then period_end
            date_str = r.metadata.get("filed_date") or r.metadata.get("period_end") or r.metadata.get("end")
            if date_str:
                try:
                    # Parse date (format: YYYY-MM-DD)
                    from datetime import datetime
                    dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
                    dates_valid.append((r, dt))
                except:
                    pass
        
        if not dates_valid:
            return results
        
        # Find the most recent date
        max_date = max(dt for _, dt in dates_valid)
        
        # Determine if we're dealing with 10-Ks or 10-Qs
        forms = {r.metadata.get("form") for r in facts if r.metadata.get("form")}
        is_annual = "10-K" in forms and "10-Q" not in forms
        
        # Apply boost to recent facts
        for r, dt in dates_valid:
            days_old = (max_date - dt).days
            
            if is_annual:
                # Annual filings (10-K)
                if days_old <= 7:
                    boost = 2.0
                elif days_old <= 365:
                    boost = 1.5
                elif days_old <= 730:
                    boost = 0.5
                else:
                    boost = 0.0
            else:
                # Quarterly filings (10-Q) or mixed
                if days_old <= 7:
                    boost = 2.0
                elif days_old <= 90:
                    boost = 1.5
                elif days_old <= 180:
                    boost = 0.5
                else:
                    boost = 0.0
            
            # Apply boost to rerank_score
            if r.rerank_score is not None:
                r.rerank_score += boost
        
        return results
    
    def search(self, query: str, mode: str = "hybrid", k: int = 10, rerank_top: int = 50, filters: Optional[Dict] = None) -> List[SearchResult]:
        """
        Search both indexes with optional reranking.
        
        Args:
            query: Query string
            mode: "hybrid", "narrative", or "facts"
            k: Final number of results
            rerank_top: Number to retrieve before reranking
            filters: Optional filters dict
            
        Returns:
            List of SearchResults
        """
        results: List[SearchResult] = []

        # Search narrative
        if mode in ("hybrid", "narrative") and self.narrative_searcher:
            n_results = rerank_top // 2 if mode == "hybrid" else k
            results += self.narrative_searcher.search(query, k=n_results, filters=filters)

        # Search facts
        if mode in ("hybrid", "facts") and self.facts_searcher:
            f_results = rerank_top // 2 if mode == "hybrid" else k
            results += self.facts_searcher.search(query, k=f_results, filters=filters)
        
        if not results:
            return []
        
        # Rerank
        results = self._rerank(query, results)
        
        # Apply recency boost if query asks for recent/latest
        results = self._apply_recency_boost(query, results)
        
        # Sort by rerank score (or cosine if no reranking)
        results.sort(key=lambda r: r.rerank_score if r.rerank_score is not None else r.score, reverse=True)
        
        return results[:k]


# =============================================================================
# VALIDATION & CONTEXT ASSEMBLY
# =============================================================================

def _unit_allowed_for_canonical(canonical: str, unit: Optional[str]) -> bool:
    """Check if unit is valid for canonical concept."""
    if not canonical:
        return True
    
    allow = UNITS_ALLOW.get(canonical)
    if not allow:
        return True
    
    u = _norm_unit(unit)
    for a in allow:
        if _norm_unit(a) == u:
            return True
    
    # Special case for EPS
    if canonical.startswith("Earnings Per Share"):
        return u in {"usd/share", "usd/shares", "usdpershare"}
    
    return False


def validate_fact_meta(meta: Dict) -> bool:
    """
    Validate fact metadata for correctness.
    
    Args:
        meta: Metadata dict
        
    Returns:
        True if valid
    """
    canon = (meta.get("canonical") or "").strip()
    unit = meta.get("unit")
    
    # Check unit compatibility
    if not _unit_allowed_for_canonical(canon, unit):
        return False
    
    # Sanity check for EPS values
    if canon.startswith("Earnings Per Share"):
        v = meta.get("value_period") if meta.get("value_period") is not None else meta.get("value")
        try:
            if v is not None and abs(float(v)) > 1_000:
                return False  # EPS should be < $1000
        except Exception:
            pass
    
    return True


def assemble_context(results: List[SearchResult], max_tokens: int = 2000, facts_first_ratio: float = 0.7) -> Tuple[str, List[SearchResult]]:
    """
    Assemble context from search results.
    
    Args:
        results: Search results
        max_tokens: Maximum context tokens
        facts_first_ratio: Ratio of budget for facts
        
    Returns:
        Tuple of (context_string, used_results)
    """
    def est_tokens(s: str) -> int:
        return max(1, len(s) // 4)
    
    # Split into facts and narrative
    facts = [r for r in results if r.source_type == "facts" and validate_fact_meta(r.metadata)]
    narrative = [r for r in results if r.source_type == "narrative"]
    
    # Allocate budget
    budget = max_tokens
    facts_budget = int(budget * facts_first_ratio)
    narr_budget = int(budget * 0.9)
    
    used: List[SearchResult] = []
    parts: List[str] = []
    used_tokens = 0
    
    # Add facts first
    if facts:
        parts.append("=== FACTS ===")
        for f in facts:
            line = f"• {f.text}"
            t = est_tokens(line)
            if used_tokens + t > facts_budget and used:
                break
            parts.append(line)
            used.append(f)
            used_tokens += t
    
    # Add supporting narrative
    if narrative and used_tokens < narr_budget:
        parts.append("\n=== SUPPORTING CONTEXT ===")
        for n in narrative[:2]:
            head = f"{n.metadata.get('ticker','')} {n.metadata.get('form','')} - {n.metadata.get('section','')[:60]}"
            block = f"{head}\n{n.text}"
            t = est_tokens(block)
            if used_tokens + t > narr_budget:
                break
            parts.append(block)
            used.append(n)
            used_tokens += t
    
    # Fallback if empty
    if not parts and results:
        r0 = results[0]
        parts = [r0.text[: max_tokens * 4]]
        used = [r0]
    
    return "\n".join(parts), used


def assemble_narrative_context(narrative_results: List[SearchResult], max_tokens: int = 2000) -> Tuple[str, List[SearchResult]]:
    """Assemble narrative-only context from top results.

    Uses up to NARRATIVE_RETURN_K chunks, concatenated until max_tokens (roughly
    estimated) is hit.
    """
    def est_tokens(s: str) -> int:
        return max(1, len(s) // 4)

    used: List[SearchResult] = []
    parts: List[str] = []
    used_tokens = 0

    for i, r in enumerate(narrative_results[:NARRATIVE_RETURN_K], 1):
        head = f"[{i}] {r.metadata.get('ticker','')} {r.metadata.get('form','')} — {str(r.metadata.get('section',''))[:80]}"
        block = head + "\n" + (r.text or "")
        t = est_tokens(block)
        if used and (used_tokens + t > max_tokens):
            break
        parts.append(block)
        used.append(r)
        used_tokens += t

    return "\n\n".join(parts), used


# =============================================================================
# ANSWER GENERATION
# =============================================================================

def group_facts(sources: Iterable[SearchResult]) -> Dict[Tuple[str, str], List[SearchResult]]:
    """Group facts by (ticker, canonical)."""
    groups: Dict[Tuple[str, str], List[SearchResult]] = {}
    for s in sources:
        if s.source_type != "facts":
            continue
        m = s.metadata
        key = (m.get("ticker",""), m.get("canonical",""))
        groups.setdefault(key, []).append(s)
    return groups


def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
    """Parse common date formats found in fact metadata (YYYY-MM-DD...)."""
    if not date_str:
        return None
    s = str(date_str).strip()
    if not s:
        return None
    # Keep only date part if timestamp is present
    s10 = s[:10]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s10, fmt)
        except Exception:
            continue
    return None


def _fact_recency_key(s: SearchResult) -> Tuple[int, int]:
    """Return a sortable key for 'most recent' facts.

    Primary: filed_date
    Secondary: period_end/end (for cases where filed_date missing)
    """
    m = s.metadata or {}
    filed = _parse_date(m.get("filed_date"))
    pend = _parse_date(m.get("period_end") or m.get("end"))
    # Use ordinal days; missing -> 0
    fd_ord = filed.toordinal() if filed else 0
    pe_ord = pend.toordinal() if pend else 0
    return (fd_ord, pe_ord)


def pick_latest_fact(facts: List[SearchResult], *, form: Optional[str] = None) -> Optional[SearchResult]:
    """Pick the most recent fact from a list, optionally filtering by form."""
    if not facts:
        return None
    pool = facts
    if form:
        form_u = str(form).upper()
        pool = [f for f in facts if str((f.metadata or {}).get("form", "")).upper() == form_u]
        if not pool:
            return None
    return max(pool, key=_fact_recency_key)


# Lightweight metric extraction for comparative queries
_CANONICAL_SYNONYMS: Dict[str, List[str]] = {
    "Total Liabilities": ["total liabilities", "liabilities", "company liabilities", "firm liabilities", "overall liabilities", "liability total"],
    "Cash Flow From Operations": ["cash flow from operations", "cash flow from operating activities", "operating cash flow", "cash from operations", "net cash from operations", "net cash provided by operating activities", "cash provided by operating activities", "operating activities cash flow", "cfo"],
    "Research And Development": ["research and development", "research & development", "r&d", "r and d", "research and development expense", "r&d expense", "rd expense"],
    "Cost Of Revenue": ["cost of revenue", "cost of sales", "costs of products sold"],
    "Revenue": ["revenue", "total revenue", "net sales", "sales"],
    "Net Income": ["net income", "net earnings", "profit", "net profit"],
    "Operating Income": ["operating income", "operating profit", "operating earnings"],
    "Gross Profit": ["gross profit"],
    "Total Assets": ["total assets", "assets"],
    "Total Liabilities": ["total liabilities", "liabilities"],
    "Cash And Equivalents": ["cash", "cash and equivalents", "cash equivalents"],
    "Earnings Per Share Basic": ["eps basic", "basic eps", "earnings per share basic", "earnings per share (basic)"],
    "Earnings Per Share Diluted": ["eps diluted", "diluted eps", "earnings per share diluted", "earnings per share (diluted)"],
}


def extract_canonicals_from_query(query: str) -> List[str]:
    """Extract canonical metric names implied by the query."""
    ql = (query or "").lower()
    out: List[str] = []
    for canon, syns in _CANONICAL_SYNONYMS.items():
        for s in syns:
            if s in ql:
                out.append(canon)
                break
    # Default for 'compare' questions if no metric keyword: try revenue
    if not out and any(w in ql for w in ["compare", "versus", "vs", "difference", "change", "growth"]):
        out = ["Revenue"]
    # Dedupe preserve order
    uniq: List[str] = []
    for c in out:
        if c not in uniq:
            uniq.append(c)
    return uniq

def extract_requested_periods(query: str) -> List[str]:
    """Extract explicit fiscal period references from the query."""
    q = (query or "").upper().replace("’", "'")
    periods: List[str] = []

    for m in re.finditer(r"\bQ([1-4])\s*(?:FY\s*)?(20\d{2})\b", q):
        periods.append(f"Q{m.group(1)} FY{m.group(2)}")

    for m in re.finditer(r"\b(?:FY\s*|FISCAL\s+YEAR\s+)(20\d{2})\b", q):
        periods.append(f"FY{m.group(1)}")

    out: List[str] = []
    for p in periods:
        if p not in out:
            out.append(p)
    return out

def _result_rank_key(s: SearchResult) -> Tuple[float, float, int, int]:
    """Stable ranking key for answer-side fact selection."""
    rerank = float(s.rerank_score) if s.rerank_score is not None else float("-inf")
    cosine = float(s.score)
    filed_ord, period_ord = _fact_recency_key(s)
    return (rerank, cosine, filed_ord, period_ord)

def _fact_matches_requested_period(s: SearchResult, requested_periods: List[str]) -> bool:
    """Return True when a fact's period label exactly matches one requested."""
    if not requested_periods:
        return True
    label = str((s.metadata or {}).get("period_label", "")).strip().upper()
    requested = {p.upper() for p in requested_periods}
    return label in requested

def select_best_financial_fact(query: str, facts: List[SearchResult]) -> Optional[SearchResult]:
    """Select the single best fact for a direct financial query."""
    if not facts:
        return None

    requested_tickers = detect_companies(query)
    requested_canonicals = extract_canonicals_from_query(query)
    requested_periods = extract_requested_periods(query)

    pool = list(facts)

    if requested_tickers:
        ticker_set = {t.upper() for t in requested_tickers}
        ticker_pool = [f for f in pool if str((f.metadata or {}).get("ticker", "")).upper() in ticker_set]
        if ticker_pool:
            pool = ticker_pool

    if requested_canonicals:
        canon_set = {c.upper() for c in requested_canonicals}
        canon_pool = [f for f in pool if str((f.metadata or {}).get("canonical", "")).upper() in canon_set]
        if canon_pool:
            pool = canon_pool

    if requested_periods:
        period_pool = [f for f in pool if _fact_matches_requested_period(f, requested_periods)]
        if period_pool:
            pool = period_pool
        else:
            return None

    return max(pool, key=_result_rank_key) if pool else None

def generate_comparative_answer(query: str, sources: List[SearchResult]) -> str:
    """Generate answer for comparative financial queries.

    Supports:
      - Same company, same metric, explicit period-vs-period comparisons
        (e.g., "Compare NVIDIA's revenue in Q2 2026 vs Q3 2026")
      - Cross-form comparisons when the user explicitly asks for 10-K vs 10-Q
      - Single-form comparisons across companies as a fallback
    """
    facts = [s for s in sources if s.source_type == "facts" and validate_fact_meta(s.metadata)]

    # Clear usage flags so Sources only shows facts actually used in the answer
    for f in facts:
        try:
            f.metadata.pop("_used_in_answer", None)
        except Exception:
            pass

    if not facts:
        return "No comparable financial facts were retrieved for this comparison."

    requested_tickers = detect_companies(query)
    requested_canonicals = extract_canonicals_from_query(query)
    requested_periods = extract_requested_periods(query)

    if not requested_canonicals:
        return "Comparative query detected, but no clear metric (e.g., revenue, net income) was identified."

    # -------------------------------------------------------------------------
    # PRIORITY 1: explicit period-vs-period comparison
    # Example: "Compare NVIDIA's revenue in Q2 2026 vs Q3 2026"
    # -------------------------------------------------------------------------
    if len(requested_periods) >= 2:
        pool = list(facts)

        if requested_tickers:
            ticker_set = {t.upper() for t in requested_tickers}
            ticker_pool = [
                f for f in pool
                if str((f.metadata or {}).get("ticker", "")).upper() in ticker_set
            ]
            if ticker_pool:
                pool = ticker_pool

        canon_set = {c.upper() for c in requested_canonicals}
        canon_pool = [
            f for f in pool
            if str((f.metadata or {}).get("canonical", "")).upper() in canon_set
        ]
        if canon_pool:
            pool = canon_pool
        else:
            return "Comparative query detected, but no matching metrics were found in the retrieved facts."

        # Preserve ticker order from query when possible; otherwise from retrieved facts
        tickers: List[str] = []
        if requested_tickers:
            for t in requested_tickers:
                if t not in tickers:
                    tickers.append(t)
        for f in pool:
            t = (f.metadata or {}).get("ticker")
            if t and t not in tickers:
                tickers.append(t)

        parts = ["Based on the financial facts retrieved (requested periods):"]

        for canon in requested_canonicals[:3]:
            canon_lines: List[str] = []

            for tkr in tickers:
                tkr_pool = [
                    f for f in pool
                    if str((f.metadata or {}).get("ticker", "")).upper() == str(tkr).upper()
                    and str((f.metadata or {}).get("canonical", "")).upper() == canon.upper()
                ]
                if not tkr_pool:
                    continue

                period_lines: List[str] = []
                found_any = False

                for rp in requested_periods:
                    matches = [
                        f for f in tkr_pool
                        if str((f.metadata or {}).get("period_label", "")).strip().upper() == rp.upper()
                    ]
                    if not matches:
                        period_lines.append(f"  - {rp}: not found in retrieved facts")
                        continue

                    best = max(matches, key=_result_rank_key)
                    try:
                        best.metadata["_used_in_answer"] = True
                    except Exception:
                        pass

                    period_lines.append(f"  - {rp}: {best.text}")
                    found_any = True

                if found_any:
                    canon_lines.append(f"• {tkr} — {canon}:")
                    canon_lines.extend(period_lines)

            if canon_lines:
                parts.extend(canon_lines)

        if len(parts) > 1:
            return "\n".join(parts)

        return (
            "Comparative query detected, but I did not find exact matches for the requested "
            f"periods ({' vs '.join(requested_periods)}) in the retrieved facts."
        )

    # -------------------------------------------------------------------------
    # PRIORITY 2: cross-form comparison (10-K vs 10-Q)
    # -------------------------------------------------------------------------
    ql = (query or "").lower()
    wants_10k = "10-k" in ql
    wants_10q = "10-q" in ql

    forms_in_pool = {str((f.metadata or {}).get("form", "")).upper() for f in facts}
    if not wants_10k and "10-K" in forms_in_pool:
        wants_10k = True
    if not wants_10q and "10-Q" in forms_in_pool:
        wants_10q = True

    compare_mode = None
    if wants_10k and wants_10q:
        compare_mode = "CROSS_FORM"
    elif wants_10k:
        compare_mode = "10-K"
    elif wants_10q:
        compare_mode = "10-Q"
    else:
        return (
            "Comparative query detected, but no 10-K or 10-Q facts were found in the "
            "retrieved sources. Try adding '10-K' or '10-Q' explicitly or increase --k."
        )

    tickers: List[str] = []
    if requested_tickers:
        for t in requested_tickers:
            if t not in tickers:
                tickers.append(t)
    for f in facts:
        t = (f.metadata or {}).get("ticker")
        if t and t not in tickers:
            tickers.append(t)

    if compare_mode == "CROSS_FORM":
        parts = ["Based on the financial facts retrieved (most recent 10-K vs most recent 10-Q):"]
    else:
        parts = [f"Based on the financial facts retrieved (most recent {compare_mode}):"]

    for canon in requested_canonicals[:3]:
        if compare_mode == "CROSS_FORM":
            ticker = tickers[0] if tickers else ""
            pool = [
                f for f in facts
                if (f.metadata or {}).get("canonical") == canon
                and ((not ticker) or (f.metadata or {}).get("ticker") == ticker)
            ]
            if not pool:
                continue

            f10k = pick_latest_fact(pool, form="10-K")
            f10q = pick_latest_fact(pool, form="10-Q")

            if f10k:
                try:
                    f10k.metadata["_used_in_answer"] = True
                except Exception:
                    pass
            if f10q:
                try:
                    f10q.metadata["_used_in_answer"] = True
                except Exception:
                    pass

            if not f10k or not f10q:
                if f10k and not f10q:
                    parts.append(f"• {ticker} — {canon}: Found latest 10-K fact, but no 10-Q fact in sources.")
                    parts.append(f"  - 10-K: {f10k.text}")
                elif f10q and not f10k:
                    parts.append(f"• {ticker} — {canon}: Found latest 10-Q fact, but no 10-K fact in sources.")
                    parts.append(f"  - 10-Q: {f10q.text}")
                continue

            parts.append(f"• {ticker} — {canon}:")
            parts.append(f"  - 10-K: {f10k.text}")
            parts.append(f"  - 10-Q: {f10q.text}")

        else:
            form = compare_mode
            found_lines = []

            for tkr in tickers:
                pool = [
                    f for f in facts
                    if (f.metadata or {}).get("canonical") == canon
                    and (f.metadata or {}).get("ticker") == tkr
                ]
                if not pool:
                    continue

                ff = pick_latest_fact(pool, form=form)
                if not ff:
                    continue

                try:
                    ff.metadata["_used_in_answer"] = True
                except Exception:
                    pass

                found_lines.append(f"  - {tkr} ({form}): {ff.text}")

            if found_lines:
                parts.append(f"• {canon}:")
                parts.extend(found_lines)

    if len(parts) == 1:
        if compare_mode == "CROSS_FORM":
            return "Comparative query detected, but no matching metrics were found in the retrieved facts."
        return f"Comparative query detected, but no matching {compare_mode} metrics were found in the retrieved facts."

    return "\n".join(parts)

def generate_financial_answer(query: str, sources: List[SearchResult]) -> str:
    """Generate answer for direct financial queries."""
    facts = [s for s in sources if s.source_type == "facts" and validate_fact_meta(s.metadata)]

    for f in facts:
        try:
            f.metadata.pop("_used_in_answer", None)
        except Exception:
            pass

    if not facts:
        return "No specific financial data found matching your query."

    best = select_best_financial_fact(query, facts)
    requested_periods = extract_requested_periods(query)
    requested_canonicals = extract_canonicals_from_query(query)
    requested_tickers = detect_companies(query)

    # EXACT MATCH FOUND
    if best is not None:
        try:
            best.metadata["_used_in_answer"] = True
        except Exception:
            pass
        period = (best.metadata or {}).get("period_label", "") or ""
        ticker = (best.metadata or {}).get("ticker", "") or ""
        canon = (best.metadata or {}).get("canonical", "") or ""
        return "\n".join([
            "Based on the financial facts retrieved:",
            f"• {ticker} — {canon} ({period}): {best.text}",
        ])

    # REQUESTED BUT NOT FOUND
    if requested_periods and requested_canonicals and requested_tickers:
        return (
            "I retrieved related financial facts, but I did not find an exact match for "
            f"{requested_tickers[0]} {requested_canonicals[0]} in {' / '.join(requested_periods)}."
        )

    # FALLBACK: BROAD QUERY
    parts = ["Based on the financial facts retrieved:"]
    groups = group_facts(facts)
    shown = 0

    def group_best_score(items: List[SearchResult]) -> float:
        return max((it.rerank_score if it.rerank_score is not None else it.score) for it in items)

    ticker_set = {t.upper() for t in requested_tickers}
    canon_set = {c.upper() for c in requested_canonicals}

    for (ticker, canon), lst in sorted(groups.items(), key=lambda kv: group_best_score(kv[1]), reverse=True):
        if requested_tickers and ticker.upper() not in ticker_set:
            continue
        if requested_canonicals and canon.upper() not in canon_set:
            continue

        top = max(lst, key=_result_rank_key)
        try:
            top.metadata["_used_in_answer"] = True
        except Exception:
            pass
        period = (top.metadata or {}).get("period_label", "") or ""
        parts.append(f"• {ticker} — {canon} ({period}): {top.text}")
        shown += 1
        if shown >= 4:
            break

    return "\n".join(parts)


def _extract_key_sentences(text: str, keywords: List[str], max_sentences: int = 2) -> str:
    """Extract sentences containing keywords."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    hits = [s for s in sents if any(k in s.lower() for k in keywords)]
    
    if not hits:
        return " ".join(sents[:max_sentences])
    
    return " ".join(hits[:max_sentences])


def infer_focus_keywords(query: str) -> List[str]:
    """Infer domain-focused keywords from the query to guide narrative snippet extraction.

    This is intentionally lightweight (MVP-friendly): it boosts extraction quality without
    requiring additional models or heavy rule engines.
    """
    ql = (query or "").lower()

    focus: List[str] = []

    # Supply chain / manufacturing
    if any(w in ql for w in ["supply chain", "supplier", "suppliers", "manufacturing", "assembly", "logistics", "components", "component", "tariff", "trade restriction"]):
        focus += [
            "supply chain", "supplier", "suppliers", "manufacturing", "assembly", "final assembly",
            "outsourcing", "single-source", "single source", "component", "components", "logistics",
            "transportation", "tariff", "tariffs", "trade restrictions", "shortage", "shortages",
            "capacity", "lead time", "geopolitical", "china", "taiwan", "vietnam", "india"
        ]

    # Cybersecurity
    if any(w in ql for w in ["cyber", "cybersecurity", "security", "breach", "ransomware"]):
        focus += ["cybersecurity", "security", "breach", "ransomware", "incident", "data", "attack"]

    # Regulatory / legal
    if any(w in ql for w in ["regulation", "regulatory", "law", "legal", "compliance", "antitrust", "privacy"]):
        focus += ["regulatory", "regulation", "law", "legal", "compliance", "antitrust", "privacy", "gdpr"]

    # If no specific focus inferred, fall back to generic risk cue words.
    if not focus:
        focus = ["risk", "risks", "could", "may", "material", "adverse", "uncertain"]

    # Deduplicate, preserve order
    out: List[str] = []
    for k in focus:
        if k not in out:
            out.append(k)
    return out


def _boilerplate_penalty(text: str) -> float:
    """Penalty score for common SEC boilerplate that often ranks highly but answers poorly."""
    tl = (text or "").lower()
    penalties = [
        ("the following summarizes", 1.5),
        ("not exhaustive", 1.0),
        ("should be read in conjunction", 1.0),
        ("forward-looking statements", 1.0),
        ("beliefs and opinions", 0.8),
        ("not incorporated by reference", 0.8),
    ]
    p = 0.0
    for phrase, w in penalties:
        if phrase in tl:
            p += w
    return p


def _narrative_priority_score(query: str, s: SearchResult) -> float:
    """Compute a priority score for narrative sources to drive answer generation.

    We want the answer to use the *most relevant* chunks (not just the first N),
    and we want to prefer chunks that match the query focus (e.g., supply chain).
    """
    base = s.rerank_score if s.rerank_score is not None else s.score

    tl = (s.text or "").lower()
    focus = infer_focus_keywords(query)

    # Boost for focus keyword matches
    hit_count = 0
    for k in focus:
        if k in tl:
            hit_count += 1

    boost = min(3.0, 0.35 * hit_count)  # capped, keeps things stable

    # Strong boost for exact phrase matches
    if "supply chain" in (query or "").lower() and "supply chain" in tl:
        boost += 0.75

    # Penalize boilerplate
    penalty = _boilerplate_penalty(s.text)

    return float(base) + boost - penalty


def generate_risk_answer(query: str, sources: List[SearchResult]) -> str:
    """
    Generate answer for risk queries.

    Improvement:
      - Select top chunks by a relevance-driven priority score (rerank/cos + query-focus boosts),
        instead of blindly taking the first 3 narrative chunks.
      - Extract sentences that contain query-focus terms when possible (e.g., supply chain),
        to avoid generic risk-factor boilerplate in the answer.
    """
    narr = [s for s in sources if s.source_type == "narrative"]

    if not narr:
        return "No risk-related narrative context was retrieved."

    # Prioritize chunks for this query (not just list order)
    narr_sorted = sorted(narr, key=lambda s: _narrative_priority_score(query, s), reverse=True)

    focus = infer_focus_keywords(query)
    # Always include classic risk cue words to keep snippets grounded in risk language
    cue_words = ["risk", "risks", "could", "may", "material", "adverse", "uncertain"]
    kw = list(dict.fromkeys(focus + cue_words))  # stable dedupe

    parts = ["Key risk factors from the filings:"]

    # Use top 5 chunks for the answer (was 3) - show more comprehensive coverage
    for s in narr_sorted[:5]:
        cmpt = s.metadata.get("ticker", "")
        sect = (s.metadata.get("section", "") or "")[:60]
        
        # Try to extract relevant sentences, but ensure we show enough content
        # to capture important details that might be deeper in the chunk
        snippet = _extract_key_sentences(s.text, kw, max_sentences=4)
        
        # If the snippet is too short, it might have missed important content
        # Show up to 1500 characters to ensure we capture full context
        if len(snippet) < 800:
            snippet = s.text[:1500]
            # Break at sentence boundary if possible
            if len(s.text) > 1500:
                last_period = snippet.rfind('.')
                if last_period > 800:
                    snippet = snippet[:last_period + 1]
                else:
                    snippet = snippet + "..."
        
        parts.append(f"• {cmpt} — {sect}: {snippet}")

    return "\n".join(parts)

def generate_strategy_answer(query: str, sources: List[SearchResult]) -> str:
    """
    Generate answer for strategy queries.
    
    Args:
        query: Query string
        sources: Search results
        
    Returns:
        Answer string
    """
    narr = [s for s in sources if s.source_type == "narrative"]
    
    if not narr:
        return "No strategy-related narrative context was retrieved."
    
    parts = ["Strategy highlights from the filings:"]
    # Show top 5 chunks (was 3) - increased for better coverage
    for s in narr[:5]:
        cmpt = s.metadata.get("ticker","")
        sect = s.metadata.get("section","")[:60]
        
        # Extract relevant sentences, but ensure enough content is shown
        snippet = _extract_key_sentences(s.text, ["strategy", "focus", "priority", "investment", "ai", "technology", "customers", "growth"], max_sentences=4)
        
        # If snippet is too short, show more context
        if len(snippet) < 800:
            snippet = s.text[:1500]
            if len(s.text) > 1500:
                last_period = snippet.rfind('.')
                if last_period > 800:
                    snippet = snippet[:last_period + 1]
                else:
                    snippet = snippet + "..."
        
        parts.append(f"• {cmpt} — {sect}: {snippet}")
    
    return "\n".join(parts)


def generate_answer(query: str, context: str, sources: List[SearchResult], qinfo: Optional[Dict[str, Union[str, float, List[str]]]] = None) -> str:
    """
    Generate answer using specialized strategies.

    Improvements:
      - Respect query classification (especially 'comparative') instead of re-inferencing solely from keywords.
      - Comparative queries now get their own answer strategy.
    """
    ql = (query or "").lower()
    qtype = (qinfo or {}).get("type") if isinstance(qinfo, dict) else None

    # Comparative query
    if qtype == "comparative":
        return generate_comparative_answer(query, sources)

    # Financial query
    if qtype == "financial" or any(w in ql for w in ['revenue', 'income', 'earnings', 'eps', 'assets', 'shares', 'liabilities', 'cash']):
        return generate_financial_answer(query, sources)

    # Risk query
    if 'risk' in ql or 'risks' in ql:
        return generate_risk_answer(query, sources)

    # Strategy query
    if any(w in ql for w in ['strategy', 'ai', 'business', 'focus', 'priority', 'operations']):
        return generate_strategy_answer(query, sources)

    # General query
    head = "Based on the available information in the SEC filings:"
    body = context[:1000] + ("..." if len(context) > 1000 else "")
    return f"{head}\n{body}"


# =============================================================================
# CITATION FORMATTING
# =============================================================================

def format_citation(s: SearchResult) -> str:
    """
    Format search result as citation.
    
    Args:
        s: SearchResult
        
    Returns:
        Citation string
    """
    m = getattr(s, "metadata", {}) or {}
    
    if s.source_type == "facts":
        ticker = m.get("ticker", "")
        form = m.get("form", "")
        period = m.get("period_label", "")
        canonical = m.get("canonical", "")
        return f"[{ticker}|{form}|{period}|{canonical}]"
    else:
        ticker = m.get("ticker", "")
        form = m.get("form", "")
        accession = m.get("accession", "")
        p_start = m.get("page_start", "?")
        p_end = m.get("page_end", "?")
        pages = f"p.{p_start}" if p_start == p_end else f"p.{p_start}-{p_end}"
        return f"[{ticker}|{form}|{accession}|{pages}]"


# =============================================================================
# QUERY ENGINE
# =============================================================================

class QueryEngine:
    """Main RAG query engine."""
    
    def __init__(self,
                 index_dir: Path = DEFAULT_INDEX_DIR,
                 embedding_model: str = DEFAULT_EMBEDDING_MODEL,
                 reranker_model: str = DEFAULT_RERANKER_MODEL,
                 use_reranker: bool = True,
                 *,
                 debug_search: bool = False):
        """
        Initialize query engine.
        
        Args:
            index_dir: Directory containing index files
            embedding_model: SentenceTransformer model name
            reranker_model: Cross-encoder model name
            use_reranker: Enable cross-encoder reranking
            debug_search: Enable debug logging
        """
        self.search_engine = HybridSearchEngine(
            index_dir,
            embedding_model,
            reranker_model,
            use_reranker=use_reranker,
            debug_search=debug_search
        )
        self.stats = QueryStats(reranking_enabled=use_reranker)
        logging.info("QueryEngine initialized")
    
    def query(self,
              query_text: str,
              mode: str = "auto",
              k: int = 10,
              context_tokens: int = 2000,
              filters: Optional[Dict] = None) -> QueryResponse:
        """
        Execute query.
        
        Args:
            query_text: Query string
            mode: Search mode ("auto", "hybrid", "narrative", "facts")
            k: Number of results
            context_tokens: Max context tokens
            filters: Optional filters dict
            
        Returns:
            QueryResponse
        """
        start = datetime.now()
        
        # Classify query
        qinfo = classify_query(query_text)
        
        # Determine search mode
        if mode == "auto":
            if qinfo["type"] == "financial":
                search_mode = "hybrid"
            elif qinfo["type"] == "narrative":
                search_mode = "narrative"
            else:
                search_mode = "hybrid"
        else:
            search_mode = mode
        
        # Apply auto-detected filters
        filt: Dict[str, Union[str, List[str]]] = dict(filters or {})
        if not filt.get("ticker") and qinfo["companies"]:
            filt["ticker"] = qinfo["companies"]
        if not filt.get("form"):
            # For comparative queries, allow multiple forms if mentioned (e.g., "10-K and 10-Q").
            forms = qinfo.get("forms") or ([] if not qinfo.get("form") else [qinfo["form"]])
            if forms:
                filt["form"] = list(forms)
        

        # Optional: infer a sensible default section filter for certain narrative intents
        # (e.g., risk-factor queries -> ITEM1A), unless the user explicitly provided one.
        if not any(k in filt for k in ("section", "section_contains")):
            inferred = infer_default_section_filter(query_text, qinfo.get("form"))
            if inferred and search_mode == "narrative":
                filt["section_contains"] = [inferred]

        # Search
        # For narrative queries we always retrieve at least NARRATIVE_RETURN_K results so we can
        # display enough text to validate retrieval quality.
        k_search = max(k, NARRATIVE_RETURN_K) if search_mode == "narrative" else k
        # Comparative queries: force retrieval of both 10-K and 10-Q facts (when possible).
        if qinfo.get("type") == "comparative" and float(qinfo.get("financial_score", 0)) >= 1:
            results = []
            # Prefer facts for comparisons; do targeted per-form retrieval so one form can't crowd out the other.
            forms = qinfo.get("forms") or []
            # If no explicit forms were detected, fall back to a single facts search.
            if self.search_engine.facts_searcher:
                if forms:
                    for frm in forms:
                        f_local = dict(filt)
                        f_local["form"] = frm  # use scalar form to avoid any downstream list-handling surprises
                        results += self.search_engine.search(query_text, mode="facts", k=max(k_search, 25), filters=f_local)
                else:
                    results += self.search_engine.search(query_text, mode="facts", k=max(k_search, 50), filters=filt)

            # If we still have too few facts (or none), fall back to hybrid to at least show narrative context.
            if len([r for r in results if r.source_type == "facts"]) == 0:
                results = self.search_engine.search(query_text, mode="hybrid", k=k_search, filters=filt)

            # De-duplicate by (source_type, stable meta key, text)
            dedup = []
            seen = set()
            for r in results:
                key = (r.source_type, r.metadata.get("accession"), r.metadata.get("canonical"), r.metadata.get("page_start"), r.metadata.get("page_end"), r.text[:120])
                if key in seen:
                    continue
                seen.add(key)
                dedup.append(r)
            results = dedup
        else:
            # Narrative comparison queries (2+ tickers) can suffer from "crowding", where one ticker
            # dominates the top-k results. To prevent this, retrieve per-ticker top results, then
            # merge and rerank the combined set.
            if search_mode == "narrative" and len(qinfo.get("companies") or []) >= 2 and float(qinfo.get("temporal_score", 0)) >= 1:
                tickers = list(qinfo.get("companies") or [])
                # Allocate an even per-company budget (minimum 3) so each company contributes results.
                k_per_company = max(3, (k_search + len(tickers) - 1) // len(tickers))

                merged: List[SearchResult] = []
                for tkr in tickers:
                    f_local = dict(filt)
                    f_local["ticker"] = [tkr]
                    merged += self.search_engine.search(query_text, mode="narrative", k=k_per_company, filters=f_local)

                # De-duplicate merged narrative results
                dedup: List[SearchResult] = []
                seen = set()
                for r in merged:
                    key = (r.source_type, (r.metadata or {}).get("accession"), (r.metadata or {}).get("ticker"), (r.metadata or {}).get("section"), (r.metadata or {}).get("page_start"), (r.metadata or {}).get("page_end"), r.text[:200])
                    if key in seen:
                        continue
                    seen.add(key)
                    dedup.append(r)

                # Global rerank across companies, then select top-k_search *with per-ticker coverage*.
                # Even after per-ticker retrieval, a global top-k slice can still crowd out one company.
                ranked = self.search_engine._rerank(query_text, dedup)

                selected: List[SearchResult] = []
                selected_ids = set()

                # 1) Reserve one best result per ticker (if present)
                for tkr in tickers:
                    for r in ranked:
                        if (r.metadata or {}).get("ticker") == tkr:
                            rid = id(r)
                            if rid not in selected_ids:
                                selected.append(r)
                                selected_ids.add(rid)
                            break

                # 2) Fill remaining slots by overall rank
                for r in ranked:
                    if len(selected) >= k_search:
                        break
                    rid = id(r)
                    if rid in selected_ids:
                        continue
                    selected.append(r)
                    selected_ids.add(rid)

                results = selected[:k_search]
            else:
                results = self.search_engine.search(query_text, mode=search_mode, k=k_search, filters=filt)
        
        # Assemble context + choose sources to return
        if search_mode == "narrative":
            narr_only = [r for r in results if r.source_type == "narrative"]
            context, used = assemble_narrative_context(narr_only, max_tokens=context_tokens)
        else:
            context, used = assemble_context(results, max_tokens=context_tokens, facts_first_ratio=0.7)
        
        # Generate answer
        answer = generate_answer(query_text, context, used, qinfo)
        
        # For comparative queries, keep the sources list tight: only facts actually used in the answer.
        if qinfo.get("type") == "comparative" and float(qinfo.get("financial_score", 0)) >= 1:
            used = [s for s in used if (s.source_type == "facts" and (s.metadata or {}).get("_used_in_answer"))]

        # Update stats
        elapsed = (datetime.now() - start).total_seconds()
        self.stats.total_queries += 1
        self.stats.queries_by_type[qinfo["type"]] += 1
        self.stats.total_sources_retrieved += len(used)
        self.stats.narrative_sources += sum(1 for s in used if s.source_type == "narrative")
        self.stats.facts_sources += sum(1 for s in used if s.source_type == "facts")
        
        # Update average processing time
        n = self.stats.total_queries
        self.stats.avg_processing_time = (self.stats.avg_processing_time * (n-1) + elapsed) / n
        
        return QueryResponse(
            query=query_text,
            query_type=str(qinfo["type"]),
            answer=answer,
            sources=used,
            context_used=context,
            processing_time=elapsed,
        )


# =============================================================================
# CLI HELPERS
# =============================================================================

def format_response(resp: QueryResponse, *, show_context: bool = False, show_citations: bool = False) -> str:
    """
    Format query response for display.
    
    Args:
        resp: QueryResponse
        show_context: Include context in output
        show_citations: Include citations in output
        
    Returns:
        Formatted string
    """
    out = []
    out.append(f"Query: {resp.query}")
    out.append(f"Type: {resp.query_type}")
    out.append(f"Time: {resp.processing_time:.2f}s")
    out.append("")
    out.append("Answer:")
    out.append(resp.answer)
    out.append("")
    out.append(f"Sources ({len(resp.sources)}):")
    
    for i, s in enumerate(resp.sources, 1):
        m = s.metadata
        tick = m.get("ticker", "")
        form = m.get("form", "")

        if s.source_type == "facts":
            canon = m.get("canonical", "")
            period = m.get("period_label", "")
            line = f"  {i}. [FACT] {tick} {form} — {canon} ({period})"
        else:
            sect = m.get("section", "")
            sect_short = (sect[:80] + "...") if len(sect) > 80 else sect
            pages = f"{m.get('page_start','?')}-{m.get('page_end','?')}"
            line = f"  {i}. [NARR] {tick} {form} — {sect_short} (pages {pages})"

        cos = s.score
        if s.rerank_score is not None:
            line += f" [cos: {cos:+.3f} | rerank: {s.rerank_score:+.3f} ({(s.rerank_prob or 0):.2f})]"
        else:
            line += f" [cos: {cos:+.3f}]"

        out.append(line)

        # For narrative chunks, print a longer excerpt so you can validate retrieval.
        if s.source_type == "narrative":
            chunk = (s.text or "").strip()
            if chunk:
                excerpt = chunk[:NARRATIVE_CHUNK_CHARS]
                if len(chunk) > NARRATIVE_CHUNK_CHARS:
                    excerpt += "…"
                out.append("      " + excerpt.replace("\n", "\n      "))

    if show_context:
        out.append("\nContext Used:\n" + (resp.context_used[:1200] + ("..." if len(resp.context_used) > 1200 else "")))
    
    if show_citations and resp.sources:
        out.append("\nCitations:")
        for s in resp.sources:
            try:
                out.append(f"  {format_citation(s)}")
            except Exception:
                m = getattr(s, "metadata", {}) or {}
                out.append(f"  [unparsed|{m.get('ticker','')}|{m.get('form','')}]")
    
    return "\n".join(out)


def print_summary(stats: QueryStats):
    """
    Print query statistics summary.
    
    Args:
        stats: QueryStats object
    """
    print("\n" + "=" * 70)
    print("QUERY ENGINE STATISTICS")
    print("=" * 70)
    print(f"Total queries:     {stats.total_queries}")
    print(f"Avg time:          {stats.avg_processing_time:.2f}s")
    print(f"Reranking:         {'Enabled' if stats.reranking_enabled else 'Disabled'}")
    print()
    
    if stats.queries_by_type:
        print("Queries by type:")
        for qtype, count in sorted(stats.queries_by_type.items()):
            print(f"   {qtype}: {count}")
        print()
    
    print(f"Total sources:     {stats.total_sources_retrieved}")
    print(f"   Narrative:      {stats.narrative_sources}")
    print(f"   Facts:          {stats.facts_sources}")
    
    if stats.errors:
        print(f"\nErrors ({len(stats.errors)}):")
        for err in stats.errors[:5]:
            print(f"   • {err}")
        if len(stats.errors) > 5:
            print(f"   ... and {len(stats.errors) - 5} more")
    
    print("=" * 70)


def interactive_mode(engine: QueryEngine, *, show_citations: bool = False):
    """
    Run interactive REPL mode.
    
    Args:
        engine: QueryEngine instance
        show_citations: Include citations in output
    """
    print("\n🤖 Interactive RAG Query Engine")
    print("Commands: 'quit' to exit • 'help' for options • 'stats' for statistics")
    print("Search modes: auto, hybrid, narrative, facts")
    print("Examples:\n  mode:facts ticker:MSFT EPS Q3 2024\n  What are Apple's main risk factors?")
    print("-" * 50)
    
    while True:
        try:
            q = input("\n> ").strip()
            
            if not q:
                continue
            
            if q.lower() in {"quit", "exit", "q"}:
                print("\n👋 Goodbye!")
                print_summary(engine.stats)
                break
            
            if q.lower() == "stats":
                print_summary(engine.stats)
                continue
            
            if q.lower() in {"help", "h"}:
                print("Available commands:")
                print("  <query>                 - Search with auto mode")
                print("  mode:<m> <query>        - Force mode (hybrid/narrative/facts)")
                print("  ticker:<TCKR> <query>   - Filter by ticker (e.g., AAPL)")
                print("  form:<10-K|10-Q> <qry>  - Filter by form type")
                print("  section:<ITEM1A|...> <q> - Filter by SEC section (contains match)")
                print("  stats                   - Show query statistics")
                print("  help                    - Show this help")
                print("  quit                    - Exit")
                continue
            
            # Parse command modifiers
            mode = "auto"
            filt: Dict[str, List[str]] = {}
            
            m = re.match(r"^mode:(\w+)\s+(.*)$", q, flags=re.I)
            if m:
                mode = m.group(1).lower()
                q = m.group(2)
            
            m = re.match(r"^ticker:([A-Za-z\.\-]+)\s+(.*)$", q)
            if m:
                filt["ticker"] = [m.group(1).upper()]
                q = m.group(2)
            
            m = re.match(r"^form:(10-K|10-Q)\s+(.*)$", q, flags=re.I)
            if m:
                filt["form"] = [m.group(1).upper()]
                q = m.group(2)

            m = re.match(r"^section:(.+?)\s+(.*)$", q, flags=re.I)
            if m:
                # Use contains matching so users can type 'ITEM1A' even if stored section strings are longer.
                filt["section_contains"] = [m.group(1).strip()]
                q = m.group(2)
            
            # Execute query
            resp = engine.query(q, mode=mode, filters=filt or None)
            print("\n" + format_response(resp, show_context=False, show_citations=show_citations))
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            print_summary(engine.stats)
            break
        except Exception as e:
            logging.error(f"Query failed: {e}")
            engine.stats.errors.append(str(e))


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(
        description="RAG Query Engine for SEC Filings (facts+narrative)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single query
  python S9QEngine.py --query "What was Microsoft's revenue in FY2025?"
  
  # With filters
  python S9QEngine.py --query "revenue Q3" --ticker MSFT --form 10-Q
  
  # Show citations
  python S9QEngine.py --query "Apple risk factors" --show-citations
  
  # Interactive mode
  python S9QEngine.py --interactive
  
  # Verbose logging
  python S9QEngine.py --query "NVIDIA earnings" --verbose
  
  # Force search mode
  python S9QEngine.py --query "AI strategy" --mode narrative

Query Types:
  - Financial: Revenue, income, EPS, assets, etc.
  - Narrative: Risk factors, strategy, operations
  - Comparative: Growth, trends, comparisons

Search Modes:
  - auto: Automatically choose based on query
  - hybrid: Search both narrative and facts
  - narrative: Search narrative chunks only
  - facts: Search financial facts only
        """
    )
    
    # Query options
    p.add_argument("--query", type=str, help="Query to execute")
    p.add_argument("--mode", choices=["auto", "hybrid", "narrative", "facts"], default="auto", help="Search mode (default: auto)")
    p.add_argument("--k", type=int, default=10, help="Number of results to return (default: 10)")
    
    # Filters
    p.add_argument("--ticker", type=str, help="Filter by ticker (e.g., AAPL)")
    p.add_argument("--form", type=str, help="Filter by form type (10-K, 10-Q)")
    p.add_argument("--section", type=str, help="Filter by section (e.g., ITEM1A). Uses contains-matching for flexibility.")
    
    # Modes
    p.add_argument("--interactive", action="store_true", help="Start interactive REPL")
    
    # Output options
    p.add_argument("--show-context", action="store_true", help="Print assembled context")
    p.add_argument("--show-citations", action="store_true", help="Print copy-pastable citations")
    
    # Configuration
    p.add_argument("--index-dir", type=str, default="index", help="Index directory (default: index)")
    p.add_argument("--no-reranker", action="store_true", help="Disable cross-encoder reranking")
    p.add_argument("--debug-search", action="store_true", help="Log page ranges for narrative matches")
    
    # Debugging
    p.add_argument("--verbose", action="store_true", help="Enable verbose (DEBUG) logging")
    
    # Utility
    p.add_argument("--version", action="version", version=f"RAG Query Engine v{VERSION}")
    
    return p.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    logging.info(f"RAG Query Engine v{VERSION}")
    logging.info("=" * 70)
    
    # Initialize engine
    try:
        engine = QueryEngine(
            index_dir=Path(args.index_dir),
            use_reranker=(not args.no_reranker),
            debug_search=args.debug_search
        )
    except Exception as e:
        logging.error(f"Failed to initialize QueryEngine: {e}")
        logging.error("Make sure you've run Step 8 (S8Embeddings.py) to build indexes")
        sys.exit(1)
    
    # Interactive mode
    if args.interactive:
        interactive_mode(engine, show_citations=args.show_citations)
        return
    
    # Single query mode
    if not args.query:
        logging.error("Please provide --query or use --interactive mode")
        sys.exit(1)
    
    # Build filters
    filters: Dict[str, List[str]] = {}
    if args.ticker:
        filters["ticker"] = [args.ticker.upper()]
    if args.form:
        filters["form"] = [args.form.upper()]
    if args.section:
        # Contains-matching for flexibility (e.g., ITEM1A works even if stored section is longer)
        filters["section_contains"] = [args.section.strip()]
    
    # Execute query
    try:
        resp = engine.query(args.query, mode=args.mode, k=args.k, filters=filters or None)
        print(format_response(resp, show_context=args.show_context, show_citations=args.show_citations))
        
        # Show stats if verbose
        if args.verbose:
            print_summary(engine.stats)
    
    except Exception as e:
        logging.error(f"Query failed: {e}")
        engine.stats.errors.append(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()