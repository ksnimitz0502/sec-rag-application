#!/usr/bin/env python3
"""
Table Remover / Text Cleaner - Step 4 of SEC RAG Pipeline
==========================================================

Removes financial tables from merged SEC filings while preserving narrative content.
Creates cleaned.txt files optimized for semantic search and RAG applications.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S4Cleaner.py
    python S4Cleaner.py --dry-run --preview 3
    python S4Cleaner.py --overwrite --verbose
    python S4Cleaner.py --help

Features:
    - Intelligent table detection using numeric density and keywords
    - Preserves document structure (headers, markers, sections)
    - Protects YAML front matter and injected markers
    - State machine for block boundary detection
    - Diagnostic scoring for validation
    - Detailed logging of removed content
    - Comprehensive error handling

Why Remove Tables:
    - Tables don't embed well semantically (dense numbers)
    - Narrative text is better for RAG search (MD&A, Risk Factors, Business)
    - Structured financial data handled separately via XBRL (Step 6)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Optional, Tuple

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "2.1.0"

# Table detection keywords
TABLE_KEYWORDS = [
    "year ended year ended",
    "(in millions",
    "following table",
    "the table below",
    "summarized in the table",
    "reconciliation of",
    "tabular summary of",
    "as shown in the table",
]

# Diagnostic scoring parameters
MIN_LINES_FOR_TABLE = 4
MIN_AVG_NUMBERS_PER_LINE = 1.6
MIN_LINES_WITH_PCT = 2
ROW_LABEL_REPETITION_BONUS = 1.0

# Common financial statement row labels
COMMON_ROW_TOKENS = {
    "revenue", "cost of revenue", "gross margin", "operating expenses", "operating income",
    "operating loss", "net income", "net loss", "diluted", "basic", "eps",
    "reportable segments", "total",
}

# Narrative detection cues (used in scoring)
NARRATIVE_CUES_SCORE = {
    " we ", " our ", " us ", " customers ", " employees ", " manage ", " strategy ",
    " compete ", " competition ", " growth ", " regulatory ", " cybersecurity ",
    " risk ", " risks ", " could ", " would ", " may ",
}


# =============================================================================
# REGEX PATTERNS
# =============================================================================

# Markers and protected headers
PAGE_MARKER_RE = re.compile(r"^#####\s+PAGE NUMBER\b")
SECTION_MARKER_RE = re.compile(r"^#####\s+[A-Z0-9._\- ()/'&.,–—]+\s*$")
GENERIC_MARKER_RE = re.compile(r"^#####\s+.*$")
SECTION_DELIM_LINE_RE = re.compile(r"^=+\s+.+?=+\s*$")
FRONT_MATTER_DELIM_RE = re.compile(r"^---\s*$")

# ITEM header protection (e.g., "Item 1. Business")
PROTECTED_ITEM_HEADER_RE = re.compile(
    r"""
    ^\s*
    (?:ITEM\s*\d+[A-Z]?|Item\s*\d+[A-Z]?)       # Item number
    (?:\s*[\.:\-–—]?\s*[A-Za-z][A-Za-z0-9&/''().,\- ]{0,120})?  # optional title
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Diagnostic scoring patterns
TABLE_HEADER_CUES = [
    r"\(in\s+(thousands|millions|billions)[^)]*\)",
    r"\bunaudited\b",
    r"\bconsolidated\b",
    r"\bbalance\s+sheets?\b",
    r"\bincome\s+statements?\b",
    r"\bstatements?\s+of\b",
    r"\bsegment\s+results\b",
    r"\bresults\s+of\s+operations\b",
    r"\b(in\s+percent|percentages)\b",
]
HEADER_RE = re.compile("|".join(TABLE_HEADER_CUES), re.I)
PERCENT_RE = re.compile(r"(?<![A-Za-z])\-?\d+(?:\.\d+)?\s*%")
NUMBER_RE = re.compile(r"(?<![A-Za-z])\-?\d{1,3}(?:[,\s]\d{3})*(?:\.\d+)?(?![A-Za-z%])")
BULLET_PREFIX = re.compile(r"^\s*(?:[\-\u2022\*\u25CF]|[a-z]\)|\(\w\)|\d+\.)\s+")

# Context detection
CTX_FINANCIAL = re.compile(
    r"\b(ITEM\s*8\b|FINANCIAL STATEMENTS|CONSOLIDATED (STATEMENTS|BALANCE SHEETS|CASH FLOWS))\b",
    re.I
)
CTX_NARRATIVE = re.compile(
    r"\b(ITEM\s*1A?\b|ITEM\s*7A?\b|MANAGEMENT['']S DISCUSSION|RISK FACTORS|MD&A)\b",
    re.I
)


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class RemovedBlock:
    """Represents a table block that was removed."""
    idx: int
    start_line: int
    end_line: int
    context: str
    reason: str
    debug: Dict
    text: List[str]


@dataclass
class CleaningStats:
    """Statistics for the cleaning operation."""
    total_filings_found: int = 0
    filings_processed: int = 0
    filings_skipped: int = 0
    filings_failed: int = 0
    total_blocks_removed: int = 0
    total_lines_removed: int = 0
    blocks_by_ticker: Dict[str, int] = field(default_factory=dict)
    blocks_by_form: Dict[str, int] = field(default_factory=dict)
    lines_by_ticker: Dict[str, int] = field(default_factory=dict)
    lines_by_form: Dict[str, int] = field(default_factory=dict)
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
# TABLE DETECTION CORE LOGIC
# =============================================================================

def is_table_line(line: str) -> bool:
    """
    Determine if a line is part of a financial table.
    
    Uses two detection rules:
    1. Numeric density: 30%+ characters are digits/commas/periods AND 12+ number chars
    2. Table keywords: Contains phrases like "in millions", "year ended"
    
    Args:
        line: Text line to evaluate
        
    Returns:
        True if line appears to be part of a table
    """
    line = line.strip()
    
    # Ignore markers and very short lines
    if line.startswith("#####") or len(line) < 5:
        return False

    # Rule 1: Character-based numeric density
    number_chars = sum(1 for c in line if c.isdigit() or c in ",.")
    total_chars = len(line)
    if total_chars > 0:
        ratio = number_chars / total_chars
        if number_chars >= 12 and ratio >= 0.3:
            return True

    # Rule 2: Table introduction keywords
    lower_line = line.lower()
    if any(keyword in lower_line for keyword in TABLE_KEYWORDS):
        return True

    return False


def is_narrative_line(line: str) -> bool:
    """
    Determine if a line is narrative prose.
    
    Args:
        line: Text line to evaluate
        
    Returns:
        True if line ends with sentence-ending punctuation
    """
    line = line.strip()
    return bool(line) and line[-1] in {'.', '!', '?'}


def is_protected_header(line: str) -> bool:
    """
    Check if line should be protected from table detection.
    
    Protected lines include:
    - Injected markers (##### PAGE NUMBER X, ##### ITEM1, etc.)
    - ITEM headers (Item 1. Business, ITEM 1A. Risk Factors)
    
    Args:
        line: Text line to evaluate
        
    Returns:
        True if line should be preserved
    """
    s = line.strip()
    
    # Treat any injected marker as protected
    if GENERIC_MARKER_RE.match(s) or PAGE_MARKER_RE.match(s) or SECTION_MARKER_RE.match(s):
        return True
    
    # Protect ITEM headers
    return bool(PROTECTED_ITEM_HEADER_RE.match(s))


# =============================================================================
# DIAGNOSTIC SCORING (LOGGING ONLY)
# =============================================================================

def _line_features_for_score(line: str) -> Dict:
    """Extract features from a line for diagnostic scoring."""
    line_stripped = line.strip()
    nums = NUMBER_RE.findall(line_stripped)
    pct = PERCENT_RE.findall(line_stripped)
    tabley = (
        len(nums) >= 2
        or bool(pct)
        or bool(re.search(r"^\s*\d+\s*$", line_stripped))
        or bool(re.search(r"\s\d+\s*$", line_stripped))
    )
    is_bullet = bool(BULLET_PREFIX.match(line_stripped))
    return {
        "nums": len(nums),
        "pct": len(pct),
        "tabley": tabley,
        "is_bullet": is_bullet,
        "len": len(line_stripped)
    }


def _row_label_hits(lines: List[str]) -> int:
    """Count lines matching common financial statement row labels."""
    hits = 0
    for ln in lines:
        low = " " + ln.lower() + " "
        for token in COMMON_ROW_TOKENS:
            if f" {token} " in low:
                hits += 1
                break
    return hits


def _narrative_ratio(text: str) -> float:
    """Calculate narrative cue density (higher = more prose-like)."""
    low = " " + text.lower() + " "
    hits = sum(low.count(cue) for cue in NARRATIVE_CUES_SCORE)
    words = max(1, len(text.split()))
    return hits / (words / 200.0)


def score_table_likelihood(block_text: str) -> Tuple[float, Dict]:
    """
    Calculate diagnostic score for a block (LOGGING ONLY).
    
    This score is NOT used for removal decisions - it's purely for
    validation and debugging in table_log.txt.
    
    Args:
        block_text: Combined text of block lines
        
    Returns:
        Tuple of (score, debug_info_dict)
    """
    lines = [ln for ln in block_text.splitlines() if ln.strip()]
    if len(lines) < MIN_LINES_FOR_TABLE:
        return 0.0, {"reason": "too_few_lines", "lines": len(lines)}

    feats = [_line_features_for_score(ln) for ln in lines]
    nums_per_line = [f["nums"] for f in feats]
    pct_lines = sum(1 for f in feats if f["pct"] > 0)
    tabley_lines = sum(1 for f in feats if f["tabley"])
    bullets = sum(1 for f in feats if f["is_bullet"])
    avg_nums = mean(nums_per_line) if nums_per_line else 0.0

    header_hit = bool(HEADER_RE.search(block_text))
    row_label_hits = _row_label_hits(lines)
    narrative = _narrative_ratio(block_text)

    # Scoring heuristic
    score = 0.0
    score += 2.5 if header_hit else 0.0
    score += 2.0 * (tabley_lines / max(1, len(lines)))
    score += 1.5 if avg_nums >= MIN_AVG_NUMBERS_PER_LINE else 0.0
    score += 1.0 if pct_lines >= MIN_LINES_WITH_PCT else 0.0
    score += ROW_LABEL_REPETITION_BONUS * min(3, row_label_hits / 4)
    score -= 1.0 * min(1.0, narrative)
    score -= 0.5 * min(2.0, bullets / 5)
    score -= 0.5 if avg_nums < 1.0 else 0.0

    dbg = dict(
        header_hit=header_hit,
        tabley_ratio=round(tabley_lines / max(1, len(lines)), 2),
        avg_nums=round(avg_nums, 2),
        pct_lines=pct_lines,
        row_label_hits=row_label_hits,
        bullets=bullets,
        narrative_ratio=round(narrative, 2),
        lines=len(lines),
        score=round(score, 2),
    )
    return score, dbg


# =============================================================================
# CONTEXT DETECTION
# =============================================================================

def local_context(raw_lines: List[str], start_idx: int, window: int = 40) -> str:
    """
    Determine if block is in financial or narrative section.
    
    Args:
        raw_lines: All lines in document
        start_idx: Starting index of block
        window: Lines to scan before/after
        
    Returns:
        "financial", "narrative", or "neutral"
    """
    lo = max(0, start_idx - window)
    hi = min(len(raw_lines), start_idx + window)
    text = " ".join([raw_lines[k].strip() for k in range(lo, hi)])
    
    if CTX_FINANCIAL.search(text):
        return "financial"
    if CTX_NARRATIVE.search(text):
        return "narrative"
    return "neutral"


# =============================================================================
# CORE CLEANING LOGIC
# =============================================================================

def clean_one(
    merged_path: str,
    overwrite: bool = False,
    dry_run: bool = False,
    preview: int = 0
) -> Tuple[bool, Dict[str, int]]:
    """
    Clean a single merged.txt file by removing table blocks.
    
    Args:
        merged_path: Path to merged.txt file
        overwrite: Whether to overwrite existing cleaned.txt
        dry_run: If True, analyze but don't write files
        preview: In dry-run, show first N removed blocks
        
    Returns:
        Tuple of (was_processed, stats_dict)
        
    Raises:
        IOError: If file cannot be read or written
    """
    filing_dir = os.path.dirname(merged_path)
    cleaned_txt = os.path.join(filing_dir, "cleaned.txt")
    log_txt = os.path.join(filing_dir, "table_log.txt")
    stats_jsonl = os.path.join(filing_dir, "clean_stats.jsonl")

    # Skip if cleaned.txt exists and not overwriting
    if os.path.isfile(cleaned_txt) and not overwrite and not dry_run:
        logging.debug(f"Skipping {os.path.basename(filing_dir)} (cleaned.txt exists)")
        return False, {"skipped_existing": 1}

    # Read merged.txt
    try:
        with open(merged_path, "r", encoding="utf-8", errors="replace") as f:
            raw_lines = f.readlines()
        logging.debug(f"Read {len(raw_lines)} lines from {os.path.basename(merged_path)}")
    except Exception as e:
        raise IOError(f"Failed to read {merged_path}: {e}")

    # Initialize state machine
    cleaned_lines: List[str] = []
    table_blocks: List[RemovedBlock] = []
    inside_table = False
    current_block: List[str] = []
    current_start = 0
    block_index = 1
    i = 0
    in_front_matter = False

    def end_current_block(end_idx: int):
        """End current table block and save it."""
        nonlocal block_index, current_block
        if not current_block:
            return
        
        ctx = local_context(raw_lines, current_start)
        text_str = "".join(current_block)
        score, dbg = score_table_likelihood(text_str)
        
        table_blocks.append(
            RemovedBlock(
                idx=block_index,
                start_line=current_start + 1,
                end_line=end_idx + 1,
                context=ctx,
                reason="new_strategy_table_block",
                debug={"diag_score": score, **dbg},
                text=current_block[:],
            )
        )
        
        logging.debug(
            f"Block {block_index}: lines {current_start + 1}-{end_idx + 1}, "
            f"context={ctx}, score={score:.2f}, {len(current_block)} lines"
        )
        
        block_index += 1
        current_block = []

    # State machine: process line by line
    while i < len(raw_lines):
        line = raw_lines[i]
        next_line = raw_lines[i + 1] if i + 1 < len(raw_lines) else ""
        stripped = line.strip()

        # 0) Front matter guard (between --- delimiters)
        if FRONT_MATTER_DELIM_RE.match(stripped):
            if inside_table:
                end_current_block(i - 1)
                inside_table = False
            cleaned_lines.append(line)
            in_front_matter = not in_front_matter
            i += 1
            continue
        
        if in_front_matter:
            cleaned_lines.append(line)
            i += 1
            continue

        # 1) Hard boundaries: markers, section delimiters, protected ITEM headers
        if (GENERIC_MARKER_RE.match(stripped) or 
            SECTION_DELIM_LINE_RE.match(stripped) or 
            is_protected_header(line)):
            if inside_table:
                end_current_block(i - 1)
                inside_table = False
            cleaned_lines.append(line)
            i += 1
            continue

        # 2) State machine for table detection
        if not inside_table:
            if is_table_line(line):
                inside_table = True
                current_block = [line]
                current_start = i
            else:
                cleaned_lines.append(line)
        else:
            if is_table_line(line):
                current_block.append(line)
            elif is_narrative_line(line) and not is_table_line(next_line):
                end_current_block(i - 1)
                inside_table = False
                cleaned_lines.append(line)
            else:
                current_block.append(line)
        i += 1

    # Catch unclosed block at EOF
    if inside_table and current_block:
        end_current_block(len(raw_lines) - 1)

    # Statistics
    total_lines_removed = sum(len(b.text) for b in table_blocks)
    
    logging.info(
        f"{os.path.basename(filing_dir)}: {len(table_blocks)} blocks, "
        f"{total_lines_removed} lines removed"
    )

    # DRY RUN: report but don't write files
    if dry_run:
        out_stats = {
            "candidates": len(table_blocks),
            "removed_blocks": len(table_blocks),
            "lines_removed": total_lines_removed,
            "dry_run": 1,
        }
        
        if preview and table_blocks:
            print(f"\n--- Preview: First {min(preview, len(table_blocks))} blocks in {merged_path} ---")
            for k, b in enumerate(table_blocks[:preview], 1):
                print(f"[{k}] Lines {b.start_line}-{b.end_line} | context={b.context}")
                print(f"    Diagnostic: {json.dumps(b.debug, sort_keys=True)}")
                for ln in b.text[:10]:
                    print("  " + ln.strip()[:160])
                if len(b.text) > 10:
                    print(f"  ... ({len(b.text) - 10} more lines)")
        
        return True, out_stats

    # WRITE OUTPUTS
    try:
        # Write cleaned.txt
        with open(cleaned_txt, "w", encoding="utf-8") as fo:
            fo.writelines(cleaned_lines)
        logging.debug(f"Wrote {len(cleaned_lines)} lines to cleaned.txt")

        # Write table_log.txt if any blocks removed
        if table_blocks:
            with open(log_txt, "w", encoding="utf-8") as tl:
                for b in table_blocks:
                    tl.write(f"##### TABLE BLOCK {b.idx} START #####\n")
                    tl.write(f"# context: {b.context} | reason: {b.reason}\n")
                    tl.write(f"# diag: {json.dumps(b.debug, sort_keys=True)}\n")
                    for ln in b.text:
                        tl.write(ln)
                    tl.write(f"##### TABLE BLOCK {b.idx} END #####\n\n")
            logging.debug(f"Wrote {len(table_blocks)} blocks to table_log.txt")

        # Write clean_stats.jsonl
        with open(stats_jsonl, "a", encoding="utf-8") as sp:
            sp.write(json.dumps({
                "candidates": len(table_blocks),
                "removed_blocks": len(table_blocks),
                "lines_removed": total_lines_removed,
            }) + "\n")

    except Exception as e:
        raise IOError(f"Failed to write output files for {merged_path}: {e}")

    return True, {
        "candidates": len(table_blocks),
        "removed_blocks": len(table_blocks),
        "lines_removed": total_lines_removed,
        "wrote_cleaned": 1,
    }


# =============================================================================
# FILE DISCOVERY
# =============================================================================

def find_merged(bases: List[str]) -> List[str]:
    """
    Find all merged.txt files in base directories.
    
    Args:
        bases: List of base directories (e.g., ["10-K", "10-Q"])
        
    Returns:
        List of paths to merged.txt files
    """
    out: List[str] = []
    for base in bases:
        if not os.path.isdir(base):
            logging.warning(f"Base directory not found: {base}")
            continue
        
        try:
            tickers = os.listdir(base)
        except Exception as e:
            logging.error(f"Could not list directory {base}: {e}")
            continue
        
        for ticker in tickers:
            tpath = os.path.join(base, ticker)
            if not os.path.isdir(tpath):
                continue
            
            try:
                filings = os.listdir(tpath)
            except Exception as e:
                logging.warning(f"Could not list ticker directory {tpath}: {e}")
                continue
            
            for filing in filings:
                fpath = os.path.join(tpath, filing)
                if not os.path.isdir(fpath):
                    continue
                mp = os.path.join(fpath, "merged.txt")
                if os.path.isfile(mp):
                    out.append(mp)
    
    return out


def process_all_filings(
    merged_files: List[str],
    overwrite: bool = False,
    dry_run: bool = False,
    preview: int = 0,
    limit: int = 0
) -> CleaningStats:
    """
    Process all merged.txt files.
    
    Args:
        merged_files: List of paths to merged.txt files
        overwrite: Whether to overwrite existing cleaned.txt files
        dry_run: If True, analyze but don't write files
        preview: In dry-run, show first N removed blocks per file
        limit: Process at most N filings (0 = no limit)
        
    Returns:
        CleaningStats with operation results
    """
    stats = CleaningStats()
    stats.total_filings_found = len(merged_files)
    
    for i, mp in enumerate(merged_files, 1):
        if limit and stats.filings_processed >= limit:
            logging.info(f"Reached limit of {limit} filings")
            break
        
        # Extract ticker and form from path
        parts = mp.split(os.sep)
        form = parts[-4] if len(parts) >= 4 else "unknown"
        ticker = parts[-3] if len(parts) >= 3 else "unknown"
        
        try:
            wrote, file_stats = clean_one(
                mp,
                overwrite=overwrite,
                dry_run=dry_run,
                preview=preview,
            )
            
            if wrote:
                stats.filings_processed += 1
                blocks = file_stats.get("removed_blocks", 0)
                lines = file_stats.get("lines_removed", 0)
                
                stats.total_blocks_removed += blocks
                stats.total_lines_removed += lines
                
                # Track by ticker
                if ticker not in stats.blocks_by_ticker:
                    stats.blocks_by_ticker[ticker] = 0
                    stats.lines_by_ticker[ticker] = 0
                stats.blocks_by_ticker[ticker] += blocks
                stats.lines_by_ticker[ticker] += lines
                
                # Track by form
                if form not in stats.blocks_by_form:
                    stats.blocks_by_form[form] = 0
                    stats.lines_by_form[form] = 0
                stats.blocks_by_form[form] += blocks
                stats.lines_by_form[form] += lines
            else:
                stats.filings_skipped += 1
                
        except Exception as e:
            stats.filings_failed += 1
            error_msg = f"{mp}: {e}"
            stats.errors.append(error_msg)
            logging.error(f"Failed to process {mp}: {e}")
    
    return stats


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: CleaningStats, duration: float, dry_run: bool):
    """
    Print summary statistics after cleaning operation.
    
    Args:
        stats: CleaningStats with operation results
        duration: Time taken in seconds
        dry_run: Whether this was a dry run
    """
    mode = "DRY RUN" if dry_run else "LIVE RUN"
    
    print("\n" + "=" * 70)
    print(f"TABLE CLEANING SUMMARY ({mode})")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Filings found:     {stats.total_filings_found}")
    print(f"")
    print(f"Processed:         {stats.filings_processed}")
    print(f"Skipped:           {stats.filings_skipped} (already cleaned)")
    print(f"Failed:            {stats.filings_failed}")
    print(f"")
    print(f"Total blocks:      {stats.total_blocks_removed:,}")
    print(f"Total lines:       {stats.total_lines_removed:,}")
    
    if stats.blocks_by_ticker:
        print(f"\nBlocks removed by ticker:")
        for ticker in sorted(stats.blocks_by_ticker.keys()):
            blocks = stats.blocks_by_ticker[ticker]
            lines = stats.lines_by_ticker.get(ticker, 0)
            print(f"   {ticker}: {blocks:,} blocks, {lines:,} lines")
    
    if stats.blocks_by_form:
        print(f"\nBlocks removed by form type:")
        for form in sorted(stats.blocks_by_form.keys()):
            blocks = stats.blocks_by_form[form]
            lines = stats.lines_by_form.get(form, 0)
            print(f"   {form}: {blocks:,} blocks, {lines:,} lines")
    
    if stats.errors:
        print(f"\nErrors ({len(stats.errors)}):")
        for err in stats.errors[:5]:
            print(f"   • {err}")
        if len(stats.errors) > 5:
            print(f"   ... and {len(stats.errors) - 5} more")
    
    print("=" * 70)


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(
        description="Remove financial tables from merged SEC filings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Clean all filings
  python S4Cleaner.py
  
  # Dry run to preview removals
  python S4Cleaner.py --dry-run --preview 3
  
  # Overwrite existing cleaned files
  python S4Cleaner.py --overwrite
  
  # Verbose mode with detailed logging
  python S4Cleaner.py --verbose
  
  # Process only 10-K filings
  python S4Cleaner.py --bases 10-K
  
  # Limit to first 5 filings (for testing)
  python S4Cleaner.py --limit 5

Output Files:
  cleaned.txt       - Merged text with tables removed
  table_log.txt     - Detailed log of removed table blocks
  clean_stats.jsonl - Statistics for this filing
        """
    )
    
    # Input options
    p.add_argument(
        "--bases",
        type=str,
        default="10-K,10-Q",
        help="Comma-separated base directories to scan (default: 10-K,10-Q)"
    )
    
    # Behavior options
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cleaned.txt files"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze only; do not write output files"
    )
    p.add_argument(
        "--preview",
        type=int,
        default=0,
        help="In dry-run, show first N removed blocks per file"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N filings (default: 0 = no limit)"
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
        version=f"Table Cleaner v{VERSION}"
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
    
    logging.info(f"Table Cleaner v{VERSION}")
    logging.info("=" * 70)
    
    # Parse base directories
    bases = [b.strip() for b in args.bases.split(",") if b.strip()]
    
    if not bases:
        logging.error("No base directories specified")
        sys.exit(1)
    
    logging.info(f"Base directories: {', '.join(bases)}")
    
    if args.dry_run:
        logging.info("Mode: Dry run (no files will be modified)")
    elif args.overwrite:
        logging.info("Mode: Overwrite existing cleaned files")
    else:
        logging.info("Mode: Skip existing cleaned files")
    
    # Find all merged.txt files
    merged_files = find_merged(bases)
    logging.info(f"Found {len(merged_files)} merged.txt files")
    
    if not merged_files:
        logging.warning("No merged.txt files found")
        sys.exit(0)
    
    # Process all filings
    stats = process_all_filings(
        merged_files,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        preview=args.preview,
        limit=args.limit
    )
    
    # Print summary
    duration = time.time() - start_time
    print_summary(stats, duration, args.dry_run)
    
    # Exit with error code if any failures
    if stats.filings_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()