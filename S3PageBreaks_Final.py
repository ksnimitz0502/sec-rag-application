#!/usr/bin/env python3
"""
Page Break Marker Inserter - Step 3 of SEC RAG Pipeline
========================================================

Detects page numbers in merged SEC filings and converts them to semantic markers
for improved source attribution and document navigation in RAG applications.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S3PBreaks.py
    python S3PBreaks.py --overwrite
    python S3PBreaks.py --dry-run --verbose
    python S3PBreaks.py --help

Features:
    - Detects ticker-specific page number patterns
    - Converts page numbers to semantic markers (##### PAGE NUMBER X)
    - Supports 20+ ticker-specific patterns (AAPL, MSFT, NVDA, etc.)
    - Optional page_map.jsonl index for metadata alignment
    - Idempotent operation (can safely re-run)
    - Dry-run mode for testing
    - Comprehensive error handling and logging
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
from typing import Dict, List, Optional, Tuple

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class PageBreakStats:
    """Statistics for page break insertion operation."""
    total_filings_found: int = 0
    filings_processed: int = 0
    filings_skipped: int = 0
    filings_failed: int = 0
    total_markers_inserted: int = 0
    markers_by_ticker: Dict[str, int] = None
    markers_by_form: Dict[str, int] = None
    errors: List[str] = None

    def __post_init__(self):
        if self.markers_by_ticker is None:
            self.markers_by_ticker = {}
        if self.markers_by_form is None:
            self.markers_by_form = {}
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
# PAGE BREAK DETECTION RULES
# =============================================================================

def PAGE_BREAK_RULES(ticker: str, base_dir: str, lines: List[str], i: int) -> Tuple[Optional[str], int]:
    """
    Detect page numbers using ticker-specific patterns.
    
    This function contains pattern matching rules for 20+ different tickers,
    each with unique page number formatting in their SEC filings.
    
    Args:
        ticker: Stock ticker symbol (e.g., "NVDA", "MSFT")
        base_dir: Form type directory ("10-K" or "10-Q")
        lines: All lines in the document
        i: Current line index
        
    Returns:
        Tuple of (page_number_string, lines_to_skip)
        Returns (None, 0) if no pattern matches
        
    Examples:
        AAPL: "Apple Inc. | Q3 2025 | 48" -> ("48", 1)
        NVDA: "3" followed by "Table of Contents" -> ("3", 2)
        MSFT: "85" followed by "PART II" -> ("85", 3)
    """
    line = lines[i].strip()
    next_line = lines[i+1].strip() if i + 1 < len(lines) else ""

    # Normalize inputs
    ticker = ticker.upper()
    filing = base_dir.upper()

    # AAPL - Format: "Apple Inc. | Q3 2025 | 48"
    if ticker == "AAPL" and re.match(r"Apple Inc\. \| .+ \| \d+", line):
        return line.split("|")[-1].strip(), 1

    # MSFT - Format: page number, then "PART", then "Item"
    if ticker == "MSFT" and (
        i + 2 < len(lines)
        and re.match(r"^\d+$", line)
        and lines[i+1].strip().startswith("PART")
        and lines[i+2].strip().startswith("Item")
    ):
        return line, 3

    # NVDA - Different patterns for 10-K vs 10-Q
    if ticker == "NVDA":
        if filing == "10-K" and re.match(r"^\d+$", line) and next_line == "Table of Contents":
            return line, 2
        elif filing == "10-Q" and re.match(r"^\d+$", line):
            return line, 1

    # ABBV - Multiple patterns
    if ticker == "ABBV":
        if filing == "10-K":
            if re.match(r"^\d+\s+\|\s+\d{4} Form 10-K", line):
                return line.split("|")[0].strip(), 1
            elif re.match(r"^\d{4} Form 10-K\s+\|\s+\d+", line):
                return line.split("|")[-1].strip(), 1
        elif filing == "10-Q" and re.match(r"\d{4} Form 10-Q\s+\|\s+\d+", line):
            return line.split("|")[-1].strip(), 1

    # AMZN, AVGO, META, LOW, ORCL, PEP, TSLA, V - Common pattern
    if ticker in {"AMZN", "AVGO", "META", "LOW", "ORCL", "PEP", "TSLA", "V"}:
        if re.match(r"^\d+$", line) and next_line.strip() == "Table of Contents":
            return line, 2

    # TSLA - Additional fallback pattern
    if ticker == "TSLA" and re.match(r"^\d+$", line):
        if next_line.strip() != "Table of Contents":
            return line, 1

    # BAC - Format: "85  Bank of America" or "Bank of America  85"
    if ticker == "BAC":
        if re.match(r"^\d+\s{2}Bank of America", line):
            return line.split()[0], 1
        elif re.match(r"Bank of America\s{2}\d+", line):
            return line.split()[-1], 1

    # BRK-B - Different formats for 10-K vs 10-Q
    if ticker == "BRK-B":
        if filing == "10-K" and re.match(r"^[A-Z]-\d+$", line):  # "K-34"
            return line.split("-")[-1], 1
        elif filing == "10-Q" and re.match(r"^\d+$", line):
            return line, 1

    # GOOG / GOOGL - Multiple patterns
    if ticker in {"GOOG", "GOOGL"}:
        if re.match(r"^\d+\.\s*$", line) and next_line.startswith("Table of Contents Alphabet Inc."):
            return line.replace(".", ""), 2
        elif re.match(r"^\d+$", line) and next_line.startswith("Table of Contents Alphabet Inc."):
            return line, 2
        elif re.match(r"^\d+$", line):
            return line, 1

    # HWM - Different patterns for 10-K vs 10-Q
    if ticker == "HWM":
        if filing == "10-K" and re.match(r"^\d+$", line) and next_line == "Table of Contents":
            return line, 2
        elif filing == "10-Q" and re.match(r"^\d+$", line):
            return line, 1

    # JNJ - Multiple patterns
    if ticker == "JNJ":
        if re.match(r"202\d Annual Report \d+", line):
            return line.split()[-1], 1
        elif re.match(r"^\d+$", line):
            return line, 1
        elif "Table of Contents" in next_line:
            return line, 2

    # LLY - Simple pattern
    if ticker == "LLY" and re.match(r"^\d+$", line):
        return line, 1

    # PGR - Different patterns for 10-K vs 10-Q
    if ticker == "PGR":
        if filing == "10-K" and re.match(r"^- \d+ -$", line):
            return re.sub(r"[^0-9]", "", line), 1
        elif filing == "10-Q" and re.match(r"^\d+$", line):
            return line, 1

    # XOM - Different patterns for 10-K vs 10-Q
    if ticker == "XOM":
        if filing == "10-K" and re.match(r"^\d+$", line):
            return line, 1
        elif filing == "10-Q" and next_line.strip() == "Table of Contents":
            return line, 2

    return None, 0  # No pattern matched


# =============================================================================
# FILE PROCESSING
# =============================================================================

def _strip_existing_markers(lines: List[str]) -> List[str]:
    """
    Remove previously inserted page markers for idempotent operation.
    
    Args:
        lines: Document lines
        
    Returns:
        Lines with markers removed
    """
    out = []
    for ln in lines:
        if ln.startswith("##### PAGE NUMBER") or ln.startswith("##### SECTION "):
            continue
        out.append(ln)
    return out


def _insert_markers_for_file(
    merged_path: str,
    base_dir: str,
    ticker: str,
    overwrite: bool = False,
    dry_run: bool = False,
    write_map: bool = False
) -> Tuple[int, List[str]]:
    """
    Insert page break markers into a single merged.txt file.
    
    Args:
        merged_path: Path to merged.txt file
        base_dir: Form type directory ("10-K" or "10-Q")
        ticker: Stock ticker symbol
        overwrite: Whether to strip existing markers first
        dry_run: If True, don't write files, just count markers
        write_map: Whether to write page_map.jsonl
        
    Returns:
        Tuple of (markers_inserted, unmatched_lines)
        
    Raises:
        IOError: If file cannot be read or written
    """
    try:
        with open(merged_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        raise IOError(f"Failed to read {merged_path}: {e}")

    # Remove existing markers if overwriting
    if overwrite:
        lines = _strip_existing_markers(lines)
        logging.debug(f"Stripped existing markers from {os.path.basename(merged_path)}")

    new_lines: List[str] = []
    page_map = []
    unmatched = []
    
    i = 0
    while i < len(lines):
        # Preserve existing markers if not overwriting
        if not overwrite and (lines[i].startswith("##### PAGE NUMBER") or lines[i].startswith("##### SECTION ")):
            new_lines.append(lines[i])
            i += 1
            continue

        # Try to match page number pattern
        page_number, skip = PAGE_BREAK_RULES(ticker, base_dir, lines, i)
        
        if page_number:
            # Create marker
            marker = f"##### {page_number}\n" if page_number.startswith("SECTION") \
                     else f"##### PAGE NUMBER {page_number}\n"
            new_lines.append(marker)
            
            # Record metadata
            page_map.append({
                "page": page_number,
                "line_idx": len(new_lines)
            })
            
            logging.debug(f"Inserted marker at line {i}: {page_number}")
            i += max(skip, 1)
        else:
            new_lines.append(lines[i])
            i += 1

    if dry_run:
        return len(page_map), unmatched

    # Write updated merged.txt
    try:
        with open(merged_path, "w", encoding="utf-8") as f_out:
            f_out.writelines(new_lines)
        logging.debug(f"Wrote {len(new_lines)} lines to {os.path.basename(merged_path)}")
    except Exception as e:
        raise IOError(f"Failed to write {merged_path}: {e}")

    # Write optional page_map.jsonl
    if write_map and page_map:
        pm_path = os.path.join(os.path.dirname(merged_path), "page_map.jsonl")
        try:
            with open(pm_path, "w", encoding="utf-8") as f_map:
                for row in page_map:
                    f_map.write(json.dumps(row, ensure_ascii=False) + "\n")
            logging.debug(f"Wrote page map to {os.path.basename(pm_path)}")
        except Exception as e:
            logging.warning(f"Failed to write page map: {e}")

    return len(page_map), unmatched


def insert_page_breaks(
    base_dirs: List[str],
    overwrite: bool = False,
    dry_run: bool = False,
    write_map: bool = False,
    limit: int = 0
) -> PageBreakStats:
    """
    Walk base directories and insert page markers in all filings.
    
    Args:
        base_dirs: List of base directories (e.g., ["10-K", "10-Q"])
        overwrite: Whether to strip and re-insert markers
        dry_run: If True, don't modify files
        write_map: Whether to write page_map.jsonl files
        limit: Maximum number of filings to process (0 = no limit)
        
    Returns:
        PageBreakStats with operation results
    """
    stats = PageBreakStats()
    
    for base_dir in base_dirs:
        if not os.path.isdir(base_dir):
            logging.warning(f"Base directory not found: {base_dir}")
            continue
        
        logging.info(f"Processing base directory: {base_dir}")
        
        try:
            tickers = os.listdir(base_dir)
        except Exception as e:
            logging.error(f"Could not list directory {base_dir}: {e}")
            stats.errors.append(f"{base_dir}: {e}")
            continue
        
        for ticker in tickers:
            tpath = os.path.join(base_dir, ticker)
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
                
                merged_path = os.path.join(fpath, "merged.txt")
                if not os.path.isfile(merged_path):
                    logging.debug(f"No merged.txt found in {filing_dir}")
                    continue
                
                stats.total_filings_found += 1
                
                try:
                    count, unmatched = _insert_markers_for_file(
                        merged_path=merged_path,
                        base_dir=base_dir,
                        ticker=ticker,
                        overwrite=overwrite,
                        dry_run=dry_run,
                        write_map=write_map
                    )
                    
                    stats.filings_processed += 1
                    stats.total_markers_inserted += count
                    
                    # Track by ticker
                    if ticker not in stats.markers_by_ticker:
                        stats.markers_by_ticker[ticker] = 0
                    stats.markers_by_ticker[ticker] += count
                    
                    # Track by form type
                    form = os.path.basename(base_dir)
                    if form not in stats.markers_by_form:
                        stats.markers_by_form[form] = 0
                    stats.markers_by_form[form] += count
                    
                    action = "would insert" if dry_run else "inserted"
                    logging.info(
                        f"{ticker} {os.path.basename(filing_dir)}: "
                        f"{action} {count} markers"
                    )
                    
                    if limit and stats.filings_processed >= limit:
                        return stats
                        
                except Exception as e:
                    stats.filings_failed += 1
                    error_msg = f"{merged_path}: {e}"
                    stats.errors.append(error_msg)
                    logging.error(f"Failed to process {merged_path}: {e}")
    
    return stats


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: PageBreakStats, duration: float, dry_run: bool):
    """
    Print summary statistics after page break insertion.
    
    Args:
        stats: PageBreakStats with operation results
        duration: Time taken in seconds
        dry_run: Whether this was a dry run
    """
    mode = "DRY RUN" if dry_run else "LIVE RUN"
    
    print("\n" + "=" * 70)
    print(f"PAGE BREAK INSERTION SUMMARY ({mode})")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Filings found:     {stats.total_filings_found}")
    print(f"")
    print(f"Processed:         {stats.filings_processed}")
    print(f"Failed:            {stats.filings_failed}")
    print(f"")
    print(f"Total markers:     {stats.total_markers_inserted:,}")
    
    if stats.markers_by_ticker:
        print(f"\nMarkers by ticker:")
        for ticker in sorted(stats.markers_by_ticker.keys()):
            count = stats.markers_by_ticker[ticker]
            print(f"   {ticker}: {count:,}")
    
    if stats.markers_by_form:
        print(f"\nMarkers by form type:")
        for form in sorted(stats.markers_by_form.keys()):
            count = stats.markers_by_form[form]
            print(f"   {form}: {count:,}")
    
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
        description="Insert page break markers into merged SEC filings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Insert page markers in all filings
  python S3PBreaks.py
  
  # Dry run to see what would be inserted
  python S3PBreaks.py --dry-run
  
  # Overwrite existing markers and re-detect
  python S3PBreaks.py --overwrite
  
  # Verbose mode with detailed logging
  python S3PBreaks.py --verbose
  
  # Process only 10-K filings
  python S3PBreaks.py --bases 10-K
  
  # Create page_map.jsonl index files
  python S3PBreaks.py --write-map
  
  # Limit to first 5 filings (for testing)
  python S3PBreaks.py --limit 5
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
        help="Remove existing markers and re-run detection"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Report counts without modifying files"
    )
    p.add_argument(
        "--write-map",
        action="store_true",
        help="Create page_map.jsonl index next to each merged.txt"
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
        version=f"Page Break Marker Inserter v{VERSION}"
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
    
    logging.info(f"Page Break Marker Inserter v{VERSION}")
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
        logging.info("Mode: Overwrite existing markers")
    else:
        logging.info("Mode: Skip existing markers")
    
    # Run page break insertion
    stats = insert_page_breaks(
        base_dirs=bases,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        write_map=args.write_map,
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