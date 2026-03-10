#!/usr/bin/env python3
"""
Document Chunker - Step 5 of SEC RAG Pipeline
==============================================

Chunks cleaned SEC filings into token-budgeted segments for embedding and semantic search.
Uses paragraph-first chunking with sentence-aware overlap and section boundary detection.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S5Chunker.py
    python S5Chunker.py --max-tokens 400 --overlap-tokens 64
    python S5Chunker.py --verbose --preview 3
    python S5Chunker.py --help

Features:
    - Paragraph-first chunking (preserves semantic boundaries)
    - Token-based budgeting using BGE tokenizer
    - Sentence-aware overlap between chunks
    - Section boundary detection (force new chunk on section change)
    - Page range tracking for source attribution
    - Stable chunk IDs for database/deduplication
    - Comprehensive error handling and statistics

Chunking Strategy:
    1. Parse cleaned.txt into paragraphs (delimited by blank lines)
    2. Track section and page metadata from markers
    3. Build chunks up to max_tokens, preserving paragraph boundaries
    4. Add sentence-based overlap between consecutive chunks
    5. Force new chunk on section boundaries (optional)
    
Page Tracking Note:
    Chunks before the first page marker will have page_start="unknown". This is
    correct behavior - front matter and pre-page-1 content don't have page numbers.
    Typically 3-4% of chunks (~3-5 per filing) will have unknown page_start.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, List, Optional, Tuple

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"

# Default tokenizer for token counting
DEFAULT_TOKENIZER = "BAAI/bge-base-en-v1.5"


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class ChunkingStats:
    """Statistics for the chunking operation."""
    total_filings_found: int = 0
    filings_processed: int = 0
    filings_skipped: int = 0
    filings_failed: int = 0
    total_chunks: int = 0
    chunks_by_ticker: Dict[str, int] = field(default_factory=dict)
    chunks_by_form: Dict[str, int] = field(default_factory=dict)
    chunks_with_unknown_pages: int = 0
    total_tokens: int = 0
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
# TOKENIZER
# =============================================================================

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None

_TOKENIZER = None


def get_tokenizer(model_name: str = DEFAULT_TOKENIZER):
    """
    Load tokenizer for token counting.
    
    Sets model_max_length to avoid warnings when counting tokens
    for chunks longer than default 400 tokens.
    
    Args:
        model_name: HuggingFace model name for tokenizer
        
    Returns:
        Loaded tokenizer instance
        
    Raises:
        RuntimeError: If transformers library not available
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        if AutoTokenizer is None:
            raise RuntimeError(
                "transformers not available; "
                "install with: pip install transformers"
            )
        _TOKENIZER = AutoTokenizer.from_pretrained(
            model_name,
            model_max_length=1_000_000  # Silence warnings
        )
        try:
            # Ensure no max_length warnings
            _TOKENIZER.model_max_length = 1_000_000
        except Exception:
            pass
        logging.debug(f"Loaded tokenizer: {model_name}")
    return _TOKENIZER


def count_tokens(text: str, tokenizer=None) -> int:
    """
    Count tokens in text using tokenizer.
    
    Args:
        text: Text to tokenize
        tokenizer: Optional tokenizer instance
        
    Returns:
        Token count
    """
    tok = tokenizer or get_tokenizer()
    return len(tok.encode(text, add_special_tokens=False))


# =============================================================================
# TEXT PROCESSING
# =============================================================================

# Sentence splitting regex (lightweight, no spaCy dependency)
SENT_SPLIT_RX = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9'\"(])")


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex.
    
    Args:
        text: Text to split
        
    Returns:
        List of sentence strings
    """
    sents = [s.strip() for s in SENT_SPLIT_RX.split(text) if s.strip()]
    return sents if sents else ([text.strip()] if text.strip() else [])


# =============================================================================
# MARKER PATTERNS
# =============================================================================

PAGE_MARKER_RE = re.compile(r"^#####\s+PAGE NUMBER\s+(\S+)")
SECTION_MARKER_RE = re.compile(r"^#####\s+(?!PAGE NUMBER)(.+?)\s*$")
ITEM_HEADER_RE = re.compile(r"^(?:ITEM\s*\d+[A-Z]?|Item\s*\d+[A-Z]?)", re.IGNORECASE)
SEC_ITEM_SHORT_RX = re.compile(r"^(ITEM\s*\d+[A-Z]?)", re.IGNORECASE)


# =============================================================================
# PARAGRAPHIZATION
# =============================================================================

def paragraphs_from_cleaned(cleaned_path: str) -> List[Dict]:
    """
    Convert cleaned.txt into paragraph records with metadata.
    
    Paragraphs are delimited by blank lines or marker boundaries.
    Each paragraph tracks section and page range.
    
    Args:
        cleaned_path: Path to cleaned.txt file
        
    Returns:
        List of paragraph dicts with keys:
            - text: Paragraph text
            - section: Section name
            - page_start: Starting page (may be "unknown")
            - page_end: Ending page (may be "unknown")
    """
    with open(cleaned_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    paras: List[Dict] = []
    buf: List[str] = []
    cur_section = "<unknown>"
    cur_page = "unknown"  # Start as unknown until first marker
    para_start_page: Optional[str] = None

    def flush_paragraph():
        nonlocal buf, para_start_page
        if not buf:
            return
        text = " ".join([ln.strip() for ln in buf if ln.strip()])
        if text:
            paras.append({
                "text": text,
                "section": cur_section,
                "page_start": para_start_page or cur_page,
                "page_end": cur_page,
            })
        buf = []
        para_start_page = None

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        
        # Page marker: update current page
        m_page = PAGE_MARKER_RE.match(s)
        if m_page:
            flush_paragraph()
            cur_page = m_page.group(1)
            i += 1
            continue
        
        # Section marker: update section
        m_sec = SECTION_MARKER_RE.match(s)
        if m_sec:
            flush_paragraph()
            title = m_sec.group(1).strip()
            cur_section = title
            i += 1
            # If next non-empty line looks like title, append
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j < n:
                nxt = lines[j].strip()
                if nxt and (len(nxt) <= 140) and (nxt.isupper() or ITEM_HEADER_RE.match(nxt)):
                    cur_section = f"{title} — {nxt}"
            continue
        
        # Blank line: paragraph boundary
        if s == "":
            flush_paragraph()
            i += 1
            continue
        
        # Regular content line
        if para_start_page is None:
            para_start_page = cur_page
        buf.append(raw)
        i += 1

    flush_paragraph()
    return paras


# =============================================================================
# PARAGRAPH SPLITTING
# =============================================================================

def split_paragraph_to_subparas(text: str, max_tokens: int, tokenizer=None) -> List[str]:
    """
    Split long paragraph into sub-paragraphs under max_tokens.
    
    Args:
        text: Paragraph text
        max_tokens: Maximum tokens per sub-paragraph
        tokenizer: Optional tokenizer instance
        
    Returns:
        List of sub-paragraph strings
    """
    tok = tokenizer or get_tokenizer()
    if count_tokens(text, tok) <= max_tokens:
        return [text]
    
    # Split by sentences first
    sents = split_sentences(text)
    out: List[str] = []
    cur: List[str] = []
    cur_tokens = 0
    
    for s in sents:
        t = count_tokens(s, tok)
        if t > max_tokens:
            # Split very long sentence
            for frag in split_long_sentence(s, max_tokens, tok):
                ft = count_tokens(frag, tok)
                if cur_tokens + ft > max_tokens and cur:
                    out.append(" ".join(cur))
                    cur, cur_tokens = [], 0
                cur.append(frag)
                cur_tokens += ft
            continue
        
        if cur_tokens + t > max_tokens and cur:
            out.append(" ".join(cur))
            cur, cur_tokens = [], 0
        cur.append(s)
        cur_tokens += t
    
    if cur:
        out.append(" ".join(cur))
    return out


def split_long_sentence(sentence: str, max_tokens: int, tokenizer=None) -> List[str]:
    """
    Split very long sentence using punctuation and word boundaries.
    
    Args:
        sentence: Long sentence text
        max_tokens: Maximum tokens per fragment
        tokenizer: Optional tokenizer instance
        
    Returns:
        List of sentence fragments
    """
    tok = tokenizer or get_tokenizer()
    
    # Try punctuation boundaries first
    parts = re.split(r"(?<=[,;:])\s+", sentence)
    out: List[str] = []
    cur: List[str] = []
    cur_tokens = 0
    
    for p in parts:
        t = count_tokens(p, tok)
        if t > max_tokens:
            # Final backoff: word chunks
            words = p.split()
            buf: List[str] = []
            buf_toks = 0
            for w in words:
                wt = count_tokens(w, tok)
                if buf_toks + wt > max_tokens and buf:
                    out.append(" ".join(buf))
                    buf, buf_toks = [], 0
                buf.append(w)
                buf_toks += wt
            if buf:
                out.append(" ".join(buf))
            continue
        
        if cur_tokens + t > max_tokens and cur:
            out.append(" ".join(cur))
            cur, cur_tokens = [], 0
        cur.append(p)
        cur_tokens += t
    
    if cur:
        out.append(" ".join(cur))
    return out


def tail_overlap_text(text: str, overlap_tokens: int, tokenizer=None) -> str:
    """
    Extract sentence-based overlap from end of text.
    
    Args:
        text: Source text
        overlap_tokens: Target overlap token count
        tokenizer: Optional tokenizer instance
        
    Returns:
        Overlap text (empty if text too short)
    """
    tok = tokenizer or get_tokenizer()
    if count_tokens(text, tok) <= overlap_tokens:
        return ""
    
    sents = split_sentences(text)
    if not sents:
        return ""
    
    # Build overlap from last sentences
    buf: List[str] = []
    buf_toks = 0
    for s in reversed(sents):
        t = count_tokens(s, tok)
        if buf_toks + t > overlap_tokens and buf:
            break
        buf.insert(0, s)
        buf_toks += t
    
    return " ".join(buf)


# =============================================================================
# CORE CHUNKING
# =============================================================================

def chunk_paragraphs(
    paras: List[Dict],
    max_tokens: int = 400,
    overlap_tokens: int = 64,
    section_boundaries: bool = True,
) -> List[Dict]:
    """
    Chunk paragraphs into token-budgeted segments.
    
    Strategy:
    1. Accumulate paragraphs until max_tokens reached
    2. Force new chunk on section boundaries (if enabled)
    3. Add sentence-based overlap between chunks
    4. Track page ranges and paragraph counts
    
    Args:
        paras: List of paragraph dicts from paragraphs_from_cleaned()
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Overlap tokens between chunks
        section_boundaries: Force new chunk on section change
        
    Returns:
        List of chunk dicts with keys:
            - text: Chunk text
            - section: Section name
            - page_start: Starting page
            - page_end: Ending page
            - token_count: Token count
            - paragraph_count: Number of paragraphs
            - source_type: Always "narrative"
    """
    tok = get_tokenizer()
    chunks: List[Dict] = []
    
    cur_text_parts: List[str] = []
    cur_tokens = 0
    cur_para_count = 0
    cur_section = ""
    cur_page_start = "unknown"
    cur_page_end = "unknown"

    def emit_chunk_text(text_: str):
        """Emit a chunk with given text."""
        chunks.append({
            "text": text_,
            "section": cur_section,
            "page_start": cur_page_start,
            "page_end": cur_page_end,
            "token_count": count_tokens(text_, tok),
            "paragraph_count": cur_para_count,
            "source_type": "narrative",
        })

    def finalize_chunk() -> bool:
        """
        Finalize current chunk and prepare for next.
        
        Returns:
            True if chunk was emitted
        """
        nonlocal cur_text_parts, cur_tokens, cur_para_count
        nonlocal cur_page_start, cur_page_end
        
        if not cur_text_parts:
            return False

        full_text = " ".join(cur_text_parts)
        
        # If single segment fits, emit it
        if count_tokens(full_text, tok) <= max_tokens:
            emit_chunk_text(full_text)
            overlap = tail_overlap_text(full_text, overlap_tokens, tok)
            cur_text_parts = [overlap] if overlap else []
            cur_tokens = count_tokens(overlap, tok) if overlap else 0
            cur_para_count = 0
            cur_page_start = cur_page_end
            return True

        # Otherwise split into multiple chunks
        segs = split_paragraph_to_subparas(full_text, max_tokens, tok)
        last_seg_text = ""
        for seg in segs:
            emit_chunk_text(seg)
            last_seg_text = seg

        overlap = tail_overlap_text(last_seg_text, overlap_tokens, tok)
        cur_text_parts = [overlap] if overlap else []
        cur_tokens = count_tokens(overlap, tok) if overlap else 0
        cur_para_count = 0
        cur_page_start = cur_page_end
        return True

    # Process paragraphs
    for para in paras:
        p_section = para["section"]
        p_text = para["text"].strip()
        if not p_text:
            continue

        # Section boundary: roll chunk if enabled
        if section_boundaries and cur_text_parts and p_section != cur_section:
            finalize_chunk()
            cur_section = p_section
            cur_page_start = para["page_start"]
            cur_page_end = para["page_end"]
        else:
            if not cur_text_parts:
                cur_section = p_section
                cur_page_start = para["page_start"]
                cur_page_end = para["page_end"]

        # Split long paragraphs
        subparas = split_paragraph_to_subparas(p_text, max_tokens, tok)
        for sp in subparas:
            sp_toks = count_tokens(sp, tok)
            if cur_tokens + sp_toks > max_tokens and cur_text_parts:
                finalize_chunk()
                if not cur_text_parts:
                    cur_section = p_section
                    cur_page_start = para["page_start"]
                    cur_page_end = para["page_end"]
            
            cur_text_parts.append(sp)
            cur_tokens += sp_toks
            cur_para_count += 1
            cur_page_end = para["page_end"]

            if cur_tokens >= max_tokens:
                finalize_chunk()

    # Flush remainder
    if cur_text_parts:
        finalize_chunk()

    return chunks


# =============================================================================
# FILE DISCOVERY
# =============================================================================

def find_cleaned_files(
    bases: List[str],
    tickers: Optional[List[str]] = None
) -> List[Tuple[str, str, str, str]]:
    """
    Find all cleaned.txt files in base directories.
    
    Args:
        bases: List of base directories (e.g., ["10-K", "10-Q"])
        tickers: Optional list of tickers to filter (None = all)
        
    Returns:
        List of tuples: (form, ticker, accession, cleaned_path)
    """
    out: List[Tuple[str, str, str, str]] = []
    ticker_set = {t.upper() for t in tickers} if tickers else None
    
    for base in bases:
        if not os.path.isdir(base):
            logging.warning(f"Base directory not found: {base}")
            continue
        
        try:
            ticker_list = sorted(os.listdir(base))
        except Exception as e:
            logging.error(f"Could not list directory {base}: {e}")
            continue
        
        for ticker in ticker_list:
            if ticker_set and ticker.upper() not in ticker_set:
                continue
            
            tpath = os.path.join(base, ticker)
            if not os.path.isdir(tpath):
                continue
            
            try:
                accessions = sorted(os.listdir(tpath))
            except Exception as e:
                logging.warning(f"Could not list ticker directory {tpath}: {e}")
                continue
            
            for accession in accessions:
                fpath = os.path.join(tpath, accession)
                if not os.path.isdir(fpath):
                    continue
                cp = os.path.join(fpath, "cleaned.txt")
                if os.path.isfile(cp):
                    out.append((os.path.basename(base), ticker, accession, cp))
    
    return out


# =============================================================================
# HELPERS
# =============================================================================

def accession_to_date(accession: str) -> str:
    """
    Extract date from accession string.
    
    Args:
        accession: Accession string (e.g., "0000950170-24-087843_2024-07-30")
        
    Returns:
        Date string or "unknown"
    """
    if "_" in accession:
        return accession.split("_")[-1]
    return "unknown"


def section_short_name(section: str) -> str:
    """
    Extract short section name for display.
    
    Args:
        section: Full section name
        
    Returns:
        Short section name (e.g., "ITEM 1")
    """
    m = SEC_ITEM_SHORT_RX.match(section or "")
    if m:
        return m.group(1).upper().replace("  ", " ").strip()
    
    # Fallback: text before em dash or first 24 chars
    if "—" in section:
        return section.split("—", 1)[0].strip().upper()
    return (section or "<UNKNOWN>").upper()[:24]


def make_stable_id(
    ticker: str,
    form: str,
    accession: str,
    local_index: int,
    text: str
) -> str:
    """
    Generate deterministic chunk ID.
    
    Stable as long as (accession, order, text[:160]) stay the same.
    
    Args:
        ticker: Stock ticker
        form: Form type
        accession: Accession number
        local_index: Chunk index within filing
        text: Chunk text
        
    Returns:
        Stable ID string
    """
    base = f"{ticker}|{form}|{accession}|{local_index}|{text[:160]}"
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:12]
    return f"{ticker}:{form}:{accession}:{local_index}:{digest}"


def percentile(values: List[int], p: float) -> int:
    """
    Calculate percentile of values.
    
    Args:
        values: List of integers
        p: Percentile (0-100)
        
    Returns:
        Percentile value
    """
    if not values:
        return 0
    idx = max(0, min(len(values) - 1, int(round((p / 100.0) * (len(values) - 1)))))
    return sorted(values)[idx]


# =============================================================================
# OUTPUT
# =============================================================================

def write_chunks_jsonl(records: List[Dict], out_path: str):
    """
    Write chunks to JSONL file.
    
    Args:
        records: List of chunk dicts
        out_path: Output file path
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")
    logging.debug(f"Wrote {len(records)} chunks to {out_path}")


# =============================================================================
# PROCESSING
# =============================================================================

def process_all_filings(
    cleaned_files: List[Tuple[str, str, str, str]],
    max_tokens: int,
    overlap_tokens: int,
    section_boundaries: bool,
    preview: int = 0,
    limit: int = 0
) -> Tuple[List[Dict], ChunkingStats]:
    """
    Process all cleaned files into chunks.
    
    Args:
        cleaned_files: List of (form, ticker, accession, path) tuples
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Overlap tokens between chunks
        section_boundaries: Force new chunk on section change
        preview: Show first N chunks per filing
        limit: Process at most N filings
        
    Returns:
        Tuple of (all_chunks_list, ChunkingStats)
    """
    stats = ChunkingStats()
    stats.total_filings_found = len(cleaned_files)
    all_records: List[Dict] = []
    
    if limit:
        cleaned_files = cleaned_files[:limit]
    
    for idx, (form, ticker, accession, cleaned_path) in enumerate(cleaned_files, 1):
        try:
            # Parse paragraphs
            paras = paragraphs_from_cleaned(cleaned_path)
            logging.debug(f"Parsed {len(paras)} paragraphs from {os.path.basename(cleaned_path)}")
            
            # Chunk paragraphs
            chunks = chunk_paragraphs(
                paras,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                section_boundaries=section_boundaries,
            )
            
            # Validate chunks
            for ch in chunks:
                assert ch["text"].strip(), "Empty chunk text"
                assert ch["token_count"] <= max_tokens, \
                    f"Chunk exceeds max tokens: {ch['token_count']} > {max_tokens}"
                # Note: paragraph_count can be 0 for overlap-only chunks (this is OK)
                assert str(ch["page_start"]), "Missing page_start"
                assert str(ch["page_end"]), "Missing page_end"
            
            # Enrich chunks with metadata
            date = accession_to_date(accession)
            for i, ch in enumerate(chunks):
                sec_short = section_short_name(ch.get("section", ""))
                rec = {
                    "ticker": ticker,
                    "form": form,
                    "accession": accession,
                    "date": date,
                    **ch,
                    "chunk_id": i,
                    "stable_id": make_stable_id(ticker, form, accession, i, ch["text"]),
                    "section_short": sec_short,
                }
                all_records.append(rec)
                
                # Track stats
                if ch["page_start"] == "unknown":
                    stats.chunks_with_unknown_pages += 1
            
            # Update stats
            stats.filings_processed += 1
            stats.total_chunks += len(chunks)
            
            # Track by ticker
            if ticker not in stats.chunks_by_ticker:
                stats.chunks_by_ticker[ticker] = 0
            stats.chunks_by_ticker[ticker] += len(chunks)
            
            # Track by form
            if form not in stats.chunks_by_form:
                stats.chunks_by_form[form] = 0
            stats.chunks_by_form[form] += len(chunks)
            
            # Track tokens
            stats.total_tokens += sum(c["token_count"] for c in chunks)
            
            # Log per-filing summary
            token_counts = [c["token_count"] for c in chunks]
            spread = ""
            if token_counts:
                spread = (f" | tok[min/median/p95/max]="
                         f"{min(token_counts)}/{int(median(token_counts))}/"
                         f"{percentile(token_counts,95)}/{max(token_counts)}")
            logging.info(f"{form}/{ticker}/{os.path.basename(os.path.dirname(cleaned_path))}: "
                        f"{len(chunks)} chunks{spread}")
            
            # Preview if requested
            if preview:
                for j, ch in enumerate(chunks[:preview], 1):
                    print(f"  [preview {j}] section='{ch['section'][:60]}' "
                          f"tokens={ch['token_count']} paras={ch['paragraph_count']} "
                          f"pages={ch['page_start']}-{ch['page_end']}")
            
        except Exception as e:
            stats.filings_failed += 1
            error_msg = f"{form}/{ticker}/{accession}: {e}"
            stats.errors.append(error_msg)
            logging.error(f"Failed to process {cleaned_path}: {e}")
    
    return all_records, stats


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: ChunkingStats, duration: float, output_path: str):
    """
    Print summary statistics after chunking operation.
    
    Args:
        stats: ChunkingStats with operation results
        duration: Time taken in seconds
        output_path: Output file path
    """
    print("\n" + "=" * 70)
    print("CHUNKING SUMMARY")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Filings found:     {stats.total_filings_found}")
    print(f"")
    print(f"Processed:         {stats.filings_processed}")
    print(f"Failed:            {stats.filings_failed}")
    print(f"")
    print(f"Total chunks:      {stats.total_chunks:,}")
    print(f"Total tokens:      {stats.total_tokens:,}")
    print(f"Avg tokens:        {stats.total_tokens // stats.total_chunks if stats.total_chunks else 0}")
    
    # Page statistics
    if stats.total_chunks > 0:
        unknown_pct = (stats.chunks_with_unknown_pages / stats.total_chunks) * 100
        print(f"")
        print(f"Page tracking:")
        print(f"   Known pages:    {stats.total_chunks - stats.chunks_with_unknown_pages:,} chunks")
        print(f"   Unknown pages:  {stats.chunks_with_unknown_pages:,} chunks ({unknown_pct:.1f}%)")
        print(f"   (Unknown = content before first page marker)")
    
    if stats.chunks_by_ticker:
        print(f"\nChunks by ticker:")
        for ticker in sorted(stats.chunks_by_ticker.keys()):
            count = stats.chunks_by_ticker[ticker]
            print(f"   {ticker}: {count:,}")
    
    if stats.chunks_by_form:
        print(f"\nChunks by form type:")
        for form in sorted(stats.chunks_by_form.keys()):
            count = stats.chunks_by_form[form]
            print(f"   {form}: {count:,}")
    
    if stats.errors:
        print(f"\nErrors ({len(stats.errors)}):")
        for err in stats.errors[:5]:
            print(f"   • {err}")
        if len(stats.errors) > 5:
            print(f"   ... and {len(stats.errors) - 5} more")
    
    print(f"\nOutput: {output_path}")
    print("=" * 70)


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(
        description="Chunk cleaned SEC filings into token-budgeted segments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Chunk all filings with default settings
  python S5Chunker.py
  
  # Custom token limits and overlap
  python S5Chunker.py --max-tokens 400 --overlap-tokens 64
  
  # Preview first 3 chunks per filing
  python S5Chunker.py --preview 3
  
  # Verbose mode with detailed logging
  python S5Chunker.py --verbose
  
  # Process specific tickers only
  python S5Chunker.py --tickers AAPL,MSFT
  
  # Disable section boundary forcing
  python S5Chunker.py --no-section-boundaries
  
  # Limit to first 5 filings (for testing)
  python S5Chunker.py --limit 5

Output:
  chunks.jsonl - JSONL file with one chunk per line
  
  Each chunk includes:
    - text: Chunk text
    - ticker, form, accession, date: Filing metadata
    - section, section_short: Section information
    - page_start, page_end: Page range
    - token_count, paragraph_count: Chunk statistics
    - chunk_id, stable_id: Identifiers
        """
    )
    
    # Input options
    p.add_argument(
        "--bases",
        type=str,
        default="10-K,10-Q",
        help="Comma-separated base directories to scan (default: 10-K,10-Q)"
    )
    p.add_argument(
        "--tickers",
        type=str,
        default="",
        help="Comma-separated tickers to include (default: all)"
    )
    
    # Chunking parameters
    p.add_argument(
        "--max-tokens",
        type=int,
        default=400,
        help="Maximum tokens per chunk (default: 400)"
    )
    p.add_argument(
        "--overlap-tokens",
        type=int,
        default=64,
        help="Overlap tokens between chunks (default: 64)"
    )
    p.add_argument(
        "--no-section-boundaries",
        action="store_true",
        help="Do not force new chunks on section change"
    )
    
    # Output options
    p.add_argument(
        "--output",
        type=str,
        default="chunked-filings/chunks.jsonl",
        help="Output JSONL path (default: chunked-filings/chunks.jsonl)"
    )
    
    # Processing options
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N filings (default: 0 = no limit)"
    )
    p.add_argument(
        "--preview",
        type=int,
        default=0,
        help="Print first N chunks per filing to stdout (default: 0)"
    )
    
    # Tokenizer
    p.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"HuggingFace tokenizer name (default: {DEFAULT_TOKENIZER})"
    )
    
    # Logging options
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG level) logging"
    )
    
    # Utility
    p.add_argument(
        "--version",
        action="version",
        version=f"Document Chunker v{VERSION}"
    )
    
    return p.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    args = parse_args()
    start_time = time.time()
    
    # Setup logging
    setup_logging(args.verbose)
    
    logging.info(f"Document Chunker v{VERSION}")
    logging.info("=" * 70)
    
    # Initialize tokenizer early (silences HF warnings)
    try:
        get_tokenizer(args.tokenizer)
        logging.info(f"Tokenizer: {args.tokenizer}")
    except RuntimeError as e:
        logging.error(str(e))
        sys.exit(1)
    
    # Parse arguments
    bases = [b.strip() for b in args.bases.split(",") if b.strip()]
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or None
    
    if not bases:
        logging.error("No base directories specified")
        sys.exit(1)
    
    logging.info(f"Base directories: {', '.join(bases)}")
    if tickers:
        logging.info(f"Filtering tickers: {', '.join(tickers)}")
    logging.info(f"Max tokens per chunk: {args.max_tokens}")
    logging.info(f"Overlap tokens: {args.overlap_tokens}")
    logging.info(f"Section boundaries: {'enabled' if not args.no_section_boundaries else 'disabled'}")
    
    # Find cleaned files
    cleaned_files = find_cleaned_files(bases, tickers)
    logging.info(f"Found {len(cleaned_files)} cleaned.txt files")
    
    if not cleaned_files:
        logging.warning("No cleaned.txt files found")
        sys.exit(0)
    
    # Process all filings
    all_records, stats = process_all_filings(
        cleaned_files,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        section_boundaries=not args.no_section_boundaries,
        preview=args.preview,
        limit=args.limit
    )
    
    # Write output
    if all_records:
        write_chunks_jsonl(all_records, args.output)
    
    # Print summary
    duration = time.time() - start_time
    print_summary(stats, duration, args.output)
    
    # Exit with error code if any failures
    if stats.filings_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()