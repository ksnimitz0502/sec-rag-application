#!/usr/bin/env python3
"""
SEC Filing Merger - Step 2 of SEC RAG Pipeline
===============================================

Merges extracted section files from Step 1 into unified documents per filing.
Creates merged.txt with all sections combined and merged_sections.jsonl index.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S2NewM.py
    python S2NewM.py --bases 10-K,10-Q --overwrite
    python S2NewM.py --verbose
    python S2NewM.py --help

Features:
    - Merges individual section .txt files into single merged.txt
    - Creates section index (merged_sections.jsonl) with statistics
    - Adds front matter with filing metadata
    - Preserves canonical section ordering
    - Includes human-readable section labels
    - Progress tracking and error handling
    - Detailed summary statistics
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"

# Section configuration - aligned with S1Downloader.py
DEFAULT_SECTIONS: Dict[str, List[str]] = {
    "10-K": ["item1", "item1a", "item1c", "item7", "item7a", "item8", "item9a"],
    "10-Q": ["item1", "item1a", "item2", "item3"],
}

# Regex to identify section files (avoid merging non-section files)
ITEM_RE = re.compile(r"^item[0-9a-z]+$", re.I)

# Human-readable section labels
FORM_LABELS: Dict[str, Dict[str, str]] = {
    "10-K": {
        "item1": "BUSINESS",
        "item1a": "RISK FACTORS",
        "item1c": "CYBERSECURITY",
        "item7": "MD&A",
        "item7a": "MARKET RISK",
        "item8": "FINANCIAL STATEMENTS",
        "item9a": "CONTROLS & PROCEDURES",
    },
    "10-Q": {
        "item1": "FINANCIAL STATEMENTS",
        "item1a": "RISK FACTORS",
        "item2": "MD&A",
        "item3": "MARKET RISK",
        "item4": "CONTROLS & PROCEDURES",
    },
}

# Fallback labels for sections not in form-specific maps
COMMON_LABELS: Dict[str, str] = {
    "item1": "BUSINESS / FINANCIALS",
    "item1a": "RISK FACTORS",
    "item1c": "CYBERSECURITY",
    "item7": "MD&A",
    "item7a": "MARKET RISK",
    "item8": "FINANCIAL STATEMENTS",
    "item9a": "CONTROLS & PROCEDURES",
    "item2": "MD&A (10-Q)",
    "item3": "MARKET RISK (10-Q)",
    "item4": "CONTROLS & PROCEDURES",
}


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class MergeStats:
    """Statistics for the merge operation."""
    total_filings_found: int = 0
    filings_merged: int = 0
    filings_skipped: int = 0
    filings_failed: int = 0
    total_sections: int = 0
    total_chars: int = 0
    total_bytes: int = 0
    errors: List[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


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
# SECTION LABELING
# =============================================================================

def _norm_item_key(s: str) -> str:
    """
    Normalize section basename to lookup key.
    
    Examples:
        'item1A' -> 'item1a'
        'ITEM 7' -> 'item7'
        'Item-1a' -> 'item1a'
    
    Args:
        s: Section identifier string
        
    Returns:
        Normalized lowercase section key
    """
    s = (s or "").strip().lower()
    s = re.sub(r"[\s_\-]+", "", s)
    return s


def label_for(form: str, sec: str) -> str:
    """
    Resolve user-friendly label for a section.
    
    Args:
        form: SEC form type (e.g., "10-K", "10-Q")
        sec: Section key (e.g., "item1", "item7")
        
    Returns:
        Human-readable label (e.g., "BUSINESS", "MD&A")
    """
    f = (form or "").upper()
    k = _norm_item_key(sec)
    
    # Try form-specific label first
    lbl = FORM_LABELS.get(f, {}).get(k)
    if lbl:
        return lbl
    
    # Try common fallback
    lbl = COMMON_LABELS.get(k)
    if lbl:
        return lbl
    
    # Smart fallback for Item 1 based on form type
    if k == "item1":
        if f == "10-K":
            return "BUSINESS"
        if f == "10-Q":
            return "FINANCIAL STATEMENTS"
    
    return ""


def section_header(sec: str, form: str | None = None) -> str:
    """
    Build delimiter line for section in merged file.
    
    Args:
        sec: Section key
        form: Optional form type for better labeling
        
    Returns:
        Formatted section header string
    """
    label = label_for(form or "", sec)
    header = f"##### {sec.upper()}"
    if label:
        header += f" ({label})"
    header += " #####"
    return header


# =============================================================================
# FILE I/O HELPERS
# =============================================================================

def load_metadata(dirpath: str) -> dict:
    """
    Load metadata.json from filing directory.
    
    Args:
        dirpath: Path to filing directory
        
    Returns:
        Dictionary with metadata, or empty dict if not found
    """
    meta_path = os.path.join(dirpath, "metadata.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.warning(f"Could not load metadata from {meta_path}: {e}")
            return {}
    return {}


def discover_sections(dirpath: str) -> List[str]:
    """
    Find all section .txt files in a filing directory.
    
    Args:
        dirpath: Path to filing directory
        
    Returns:
        List of section basenames (without .txt extension)
    """
    names = []
    try:
        for fname in os.listdir(dirpath):
            if not fname.endswith(".txt") or fname == "merged.txt":
                continue
            base = fname[:-4]  # strip ".txt"
            if ITEM_RE.match(base):
                names.append(base)
    except Exception as e:
        logging.warning(f"Could not list directory {dirpath}: {e}")
    return names


def order_sections(form: str, sections: List[str]) -> List[str]:
    """
    Order sections by canonical order for form type.
    
    Canonical sections come first in defined order, then extras sorted.
    
    Args:
        form: SEC form type
        sections: List of section keys found in filing
        
    Returns:
        Ordered list of section keys
    """
    form = (form or "").upper()
    canonical = [s.lower() for s in DEFAULT_SECTIONS.get(form, [])]
    
    # Deduplicate while preserving original case
    seen_lower = set()
    lower_to_orig = {}
    for s in sections:
        lo = s.lower()
        if lo not in seen_lower:
            seen_lower.add(lo)
            lower_to_orig[lo] = s
    
    # Canonical sections first
    ordered: List[str] = []
    for lo in canonical:
        if lo in lower_to_orig:
            ordered.append(lower_to_orig[lo])
    
    # Extra sections sorted alphabetically
    extras = sorted([
        lower_to_orig[lo] 
        for lo in seen_lower 
        if lo not in set(canonical)
    ])
    
    return ordered + extras


def read_section(path: str) -> str:
    """
    Read section text file.
    
    Args:
        path: Path to section .txt file
        
    Returns:
        Section content as string
        
    Raises:
        IOError: If file cannot be read
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def write_merged(
    dirpath: str, 
    merged_text: str, 
    sections_stats: List[Tuple[str, int, int]], 
    write_stats: bool = True
):
    """
    Write merged.txt and merged_sections.jsonl files.
    
    Args:
        dirpath: Filing directory path
        merged_text: Complete merged content
        sections_stats: List of (section, char_count, byte_count) tuples
        write_stats: Whether to write merged_sections.jsonl
    """
    # Write merged.txt
    out_txt = os.path.join(dirpath, "merged.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(merged_text)
    
    # Write merged_sections.jsonl index
    if write_stats:
        out_idx = os.path.join(dirpath, "merged_sections.jsonl")
        with open(out_idx, "w", encoding="utf-8") as f:
            for name, n_chars, n_bytes in sections_stats:
                record = {
                    "section": name,
                    "chars": n_chars,
                    "bytes": n_bytes
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


# =============================================================================
# CORE MERGE LOGIC
# =============================================================================

def merge_one_filing(
    dirpath: str, 
    overwrite: bool = False, 
    front_matter: bool = True, 
    write_stats: bool = True
) -> Tuple[bool, int, int, int]:
    """
    Merge sections for a single filing.
    
    Args:
        dirpath: Path to filing directory
        overwrite: Whether to overwrite existing merged.txt
        front_matter: Whether to add YAML-like header
        write_stats: Whether to write merged_sections.jsonl
        
    Returns:
        Tuple of (success, section_count, total_chars, total_bytes)
    """
    merged_path = os.path.join(dirpath, "merged.txt")
    
    # Skip if merged.txt exists and not overwriting
    if os.path.exists(merged_path) and not overwrite:
        logging.debug(f"Skipping {dirpath} (merged.txt exists)")
        return (False, 0, 0, 0)
    
    # Load metadata
    meta = load_metadata(dirpath)
    form = (meta.get("form") or "").upper()
    ticker = meta.get("ticker") or ""
    accession = meta.get("accession") or ""
    filing_date = meta.get("filing_date") or ""
    
    # Discover and order sections
    found_sections = discover_sections(dirpath)
    if not found_sections:
        logging.debug(f"No sections found in {dirpath}")
        return (False, 0, 0, 0)
    
    ordered = order_sections(form, found_sections)
    
    # Build merged content
    merged_lines: List[str] = []
    
    # Add front matter
    if front_matter:
        merged_lines.extend([
            "---",
            f"ticker: {ticker}",
            f"form: {form}",
            f"accession: {accession}",
            f"filing_date: {filing_date}",
            f"sections: {', '.join(ordered)}",
            "---",
            ""
        ])
    
    # Merge sections
    stats: List[Tuple[str, int, int]] = []
    for sec in ordered:
        sec_file = os.path.join(dirpath, f"{sec}.txt")
        if not os.path.isfile(sec_file):
            logging.debug(f"Section file not found: {sec_file}")
            continue
        
        try:
            content = read_section(sec_file)
            if not content:
                logging.debug(f"Empty section: {sec} in {dirpath}")
                continue
            
            # Add section with header
            merged_lines.append(section_header(sec, form))
            merged_lines.append(content)
            merged_lines.append("")  # spacing
            
            # Track statistics
            stats.append((sec, len(content), len(content.encode("utf-8"))))
            
        except Exception as e:
            logging.warning(f"Error reading section {sec} in {dirpath}: {e}")
            continue
    
    # Check if we have any content
    if not stats:
        logging.debug(f"No valid sections merged in {dirpath}")
        return (False, 0, 0, 0)
    
    # Write merged files
    try:
        write_merged(dirpath, "\n".join(merged_lines), stats, write_stats=write_stats)
        
        # Calculate totals
        total_chars = sum(n_chars for _, n_chars, _ in stats)
        total_bytes = sum(n_bytes for _, _, n_bytes in stats)
        
        logging.debug(
            f"Merged {len(stats)} sections in {os.path.basename(dirpath)}: "
            f"{total_chars:,} chars, {total_bytes:,} bytes"
        )
        
        return (True, len(stats), total_chars, total_bytes)
        
    except Exception as e:
        logging.error(f"Failed to write merged files in {dirpath}: {e}")
        return (False, 0, 0, 0)


def merge_all(
    bases: List[str], 
    overwrite: bool = False, 
    front_matter: bool = True, 
    write_stats: bool = True
) -> MergeStats:
    """
    Walk base directories and merge all filings.
    
    Args:
        bases: List of base directories to scan (e.g., ["10-K", "10-Q"])
        overwrite: Whether to overwrite existing merged.txt files
        front_matter: Whether to add YAML-like header to merged files
        write_stats: Whether to write merged_sections.jsonl files
        
    Returns:
        MergeStats object with operation statistics
    """
    stats = MergeStats()
    
    for base in bases:
        if not os.path.isdir(base):
            logging.warning(f"Base directory not found: {base}")
            continue
        
        logging.info(f"Processing base directory: {base}")
        
        try:
            tickers = os.listdir(base)
        except Exception as e:
            logging.error(f"Could not list directory {base}: {e}")
            stats.errors.append(f"{base}: {e}")
            continue
        
        for ticker in tickers:
            tpath = os.path.join(base, ticker)
            if not os.path.isdir(tpath):
                continue
            
            try:
                filings = os.listdir(tpath)
            except Exception as e:
                logging.warning(f"Could not list ticker directory {tpath}: {e}")
                stats.errors.append(f"{tpath}: {e}")
                continue
            
            for filing_dir in filings:
                fpath = os.path.join(tpath, filing_dir)
                if not os.path.isdir(fpath):
                    continue
                
                stats.total_filings_found += 1
                
                try:
                    success, n_sections, n_chars, n_bytes = merge_one_filing(
                        fpath,
                        overwrite=overwrite,
                        front_matter=front_matter,
                        write_stats=write_stats
                    )
                    
                    if success:
                        stats.filings_merged += 1
                        stats.total_sections += n_sections
                        stats.total_chars += n_chars
                        stats.total_bytes += n_bytes
                        logging.info(
                            f"Merged {ticker} {os.path.basename(fpath)}: "
                            f"{n_sections} sections"
                        )
                    else:
                        stats.filings_skipped += 1
                        
                except Exception as e:
                    stats.filings_failed += 1
                    error_msg = f"{fpath}: {e}"
                    stats.errors.append(error_msg)
                    logging.error(f"Failed to merge {fpath}: {e}")
    
    return stats


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: MergeStats, duration: float):
    """
    Print summary statistics after merge operation.
    
    Args:
        stats: MergeStats object with operation results
        duration: Time taken in seconds
    """
    print("\n" + "=" * 70)
    print("MERGE SUMMARY")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Filings found:     {stats.total_filings_found}")
    print(f"")
    print(f"Merged:            {stats.filings_merged}")
    print(f"Skipped:           {stats.filings_skipped} (already merged)")
    print(f"Failed:            {stats.filings_failed}")
    print(f"")
    print(f"Total sections:    {stats.total_sections}")
    print(f"Total chars:       {stats.total_chars:,}")
    print(f"Total bytes:       {stats.total_bytes:,}")
    
    if stats.errors:
        print(f"\nErrors ({len(stats.errors)}):")
        for err in stats.errors[:5]:  # Show first 5 errors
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
        description="Merge extracted section files into unified documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Merge all filings in 10-K and 10-Q directories
  python S2NewM.py
  
  # Merge with verbose logging
  python S2NewM.py --verbose
  
  # Overwrite existing merged files
  python S2NewM.py --overwrite
  
  # Merge only 10-K filings
  python S2NewM.py --bases 10-K
  
  # Skip front matter and statistics files
  python S2NewM.py --no-front-matter --no-stats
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
        help="Overwrite existing merged.txt files"
    )
    p.add_argument(
        "--no-front-matter",
        action="store_true",
        help="Do not add YAML-like metadata header to merged.txt"
    )
    p.add_argument(
        "--no-stats",
        action="store_true",
        help="Do not write merged_sections.jsonl index files"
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
        version=f"SEC Filing Merger v{VERSION}"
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
    
    logging.info(f"SEC Filing Merger v{VERSION}")
    logging.info("=" * 70)
    
    # Parse base directories
    bases = [b.strip() for b in args.bases.split(",") if b.strip()]
    
    if not bases:
        logging.error("No base directories specified")
        sys.exit(1)
    
    logging.info(f"Base directories: {', '.join(bases)}")
    
    if args.overwrite:
        logging.info("Mode: Overwrite existing merged files")
    else:
        logging.info("Mode: Skip existing merged files")
    
    # Run merge operation
    stats = merge_all(
        bases,
        overwrite=args.overwrite,
        front_matter=not args.no_front_matter,
        write_stats=not args.no_stats
    )
    
    # Print summary
    duration = time.time() - start_time
    print_summary(stats, duration)
    
    # Exit with error code if any failures
    if stats.filings_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()