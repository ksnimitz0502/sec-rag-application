#!/usr/bin/env python3
"""
SEC Filing Downloader - Step 1 of SEC RAG Pipeline
===================================================

Downloads and parses 10-K and 10-Q filings from SEC EDGAR, extracting specific
sections for downstream RAG processing.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S1Downloader.py --tickers NVDA,MSFT,AAPL --k10 1 --k10q 3
    python S1Downloader.py --config config.json --dry-run
    python S1Downloader.py --help

Features:
    - Downloads latest SEC filings via datamule library
    - Extracts specific sections (Business, MD&A, Risk Factors, etc.)
    - Supports configuration files for flexibility
    - Includes dry-run mode for testing
    - Provides detailed progress and summary statistics
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    from datamule import Portfolio
except ImportError:
    print("ERROR: datamule library not found. Install with: pip install datamule")
    sys.exit(1)

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"

DEFAULT_SECTIONS = {
    "10-K": [
        "item1",    # Business
        "item1a",   # Risk factors
        "item1c",   # Cybersecurity
        "item7",    # MD&A
        "item7a",   # Market risk
        "item8",    # Financial statements
        "item9a",   # Controls and procedures
    ],
    "10-Q": [
        "item1",    # Financial statements
        "item1a",   # Risk factor updates
        "item2",    # MD&A
        "item3",    # Market risk
    ],
}

DEFAULT_TICKERS = "AAPL,MSFT,NVDA,AMZN,META,AVGO,GOOG,GOOGL,TSLA,ORCL,PEP,BAC,BRK-B,JNJ,LLY,PGR,XOM,HWM,LOW,V,ABBV"

# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class OutputMeta:
    """Metadata for each downloaded filing."""
    ticker: str
    cik: Optional[str]
    company: Optional[str]
    form: str
    accession: str
    filing_date: str
    accepted_datetime: Optional[str]
    source_tar: Optional[str]
    sections_written: List[str]


@dataclass
class DownloadStats:
    """Statistics for the download run."""
    total_tickers: int = 0
    total_forms_processed: int = 0
    successful_downloads: int = 0
    failed_downloads: int = 0
    total_sections_extracted: int = 0
    skipped_existing: int = 0
    errors: List[Dict[str, str]] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


# =============================================================================
# LOGGING SETUP
# =============================================================================

def setup_logging(verbose: bool, log_file: Optional[str] = None):
    """
    Configure logging for console and optionally to file.
    
    Args:
        verbose: If True, set DEBUG level; otherwise INFO
        log_file: Optional path to write logs to file
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers
    )


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def safe_join(*parts: str) -> str:
    """Join path parts safely."""
    return os.path.join(*parts)


def slug(s: str) -> str:
    """Convert text to filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def ensure_dir(p: str):
    """Ensure directory exists (idempotent)."""
    os.makedirs(p, exist_ok=True)


def write_json(path: str, data: dict):
    """Write JSON file with pretty formatting."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_config(config_path: str) -> dict:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to config.json
        
    Returns:
        Dictionary with configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file is invalid JSON
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    logging.info(f"Loaded configuration from: {config_path}")
    return config


def validate_tickers(tickers: List[str]) -> List[str]:
    """
    Validate ticker symbols (basic format check).
    
    Args:
        tickers: List of ticker symbols
        
    Returns:
        List of validated, uppercase tickers
        
    Raises:
        ValueError: If no valid tickers found
    """
    valid = []
    invalid = []
    
    for ticker in tickers:
        # Basic validation: alphanumeric plus dash/dot
        if re.match(r'^[A-Z0-9.\-]+$', ticker.upper()):
            valid.append(ticker.upper())
        else:
            invalid.append(ticker)
    
    if invalid:
        logging.warning(f"Invalid ticker symbols (skipped): {', '.join(invalid)}")
    
    if not valid:
        raise ValueError("No valid ticker symbols provided")
    
    return valid


# =============================================================================
# SEC FILING HELPERS
# =============================================================================

def extract_filing_date(sub) -> Optional[str]:
    """
    Extract and normalize filing date from submission.
    
    Args:
        sub: Datamule submission object
        
    Returns:
        Filing date as "YYYY-MM-DD" or None
    """
    raw = getattr(sub, "filing_date", None)
    if isinstance(raw, str):
        try:
            return datetime.strptime(raw, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            return None
    if hasattr(raw, "strftime"):
        return raw.strftime("%Y-%m-%d")
    return None


def accepted_dt_str(sub) -> Optional[str]:
    """Extract accepted datetime as string."""
    raw = getattr(sub, "accepted_datetime", None)
    if hasattr(raw, "strftime"):
        return raw.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(raw, str):
        return raw
    return None


def get_docs_for_form(sub, form_type: str) -> List:
    """
    Fetch documents matching form type from submission.
    
    Args:
        sub: Datamule submission object
        form_type: Form type (e.g., "10-K", "10-Q")
        
    Returns:
        List of document objects
    """
    try:
        return list(sub.document_type(form_type))
    except Exception as e:
        logging.warning(
            f"Failed to list documents for {form_type} "
            f"{getattr(sub, 'accession', '?')}: {e}"
        )
        return []


def pick_docs(docs) -> List:
    """
    Select the best primary document from a list.
    
    Preference: HTML files > exact form match > largest size
    
    Args:
        docs: List of document objects
        
    Returns:
        Single-element list with best document, or empty list
    """
    if not docs:
        return []
    
    def score(d):
        p = (getattr(d, "path", "") or "").lower()
        is_html = p.endswith((".htm", ".html"))
        dtype = (getattr(d, "document_type", "") or "").upper()
        size = getattr(d, "size", 0) or 0
        return (is_html, dtype in {"10-K", "10-Q", "FORM 10-K", "FORM 10-Q"}, size)
    
    return [max(docs, key=score)]


def is_amendment(form_type: str) -> bool:
    """Check if form type is an amendment (ends with /A)."""
    return form_type.upper().endswith("/A")


# =============================================================================
# CLEANUP FUNCTIONS
# =============================================================================

def prune_portfolio_tars(portfolio_dir: str, keep_tars: Set[str]):
    """
    Remove old .tar archives not in keep set.
    
    Args:
        portfolio_dir: Directory containing .tar files
        keep_tars: Set of .tar filenames to preserve
    """
    if not os.path.isdir(portfolio_dir):
        return
    
    deleted_count = 0
    for f in os.listdir(portfolio_dir):
        if f.endswith(".tar") and f not in keep_tars:
            path = safe_join(portfolio_dir, f)
            try:
                os.remove(path)
                logging.debug(f"Deleted old tar: {f}")
                deleted_count += 1
            except Exception as e:
                logging.warning(f"Could not delete {f}: {e}")
    
    if deleted_count > 0:
        logging.info(f"Pruned {deleted_count} old .tar archives from {portfolio_dir}")


def parse_acc_date_from_dir(dirname: str) -> Tuple[str, str]:
    """
    Parse directory name formatted as '{accession}_{filing_date}'.
    
    Args:
        dirname: Directory name to parse
        
    Returns:
        Tuple of (accession, date) or (dirname, "") if malformed
    """
    try:
        acc, date = dirname.rsplit("_", 1)
        return acc, date
    except ValueError:
        return dirname, ""


def prune_old_output_dirs(output_base_dir: str, keep_pairs: Set[Tuple[str, str]]):
    """
    Remove output directories not in keep set.
    
    Args:
        output_base_dir: Base directory containing output folders
        keep_pairs: Set of (accession, filing_date) tuples to preserve
    """
    if not os.path.isdir(output_base_dir):
        return
    
    pruned_count = 0
    for d in os.listdir(output_base_dir):
        if not os.path.isdir(safe_join(output_base_dir, d)):
            continue
        
        acc, dt = parse_acc_date_from_dir(d)
        if (acc, dt) not in keep_pairs:
            path = safe_join(output_base_dir, d)
            try:
                shutil.rmtree(path)
                logging.debug(f"Pruned old output dir: {d}")
                pruned_count += 1
            except Exception as e:
                logging.warning(f"Could not remove {d}: {e}")
    
    if pruned_count > 0:
        logging.info(f"Pruned {pruned_count} old output directories")


# =============================================================================
# SECTION EXTRACTION
# =============================================================================

#Variant Catchall - Generate simple case/whitespace variants (e.g., "item7", "Item7", "ITEM7", "Item 7")
CASE_VARIANTS = lambda s: list({s, s.lower(), s.upper(), s.title(), s.replace(" ", ""), s.replace(" ", "").lower()})


def sections_for_form(form_type: str, sections_map: dict) -> List[str]:
    """
    Get section keys for a given form type.
    
    Args:
        form_type: SEC form type (e.g., "10-K", "10-Q")
        sections_map: Dictionary mapping form types to section lists
        
    Returns:
        List of section keys to extract
    """
    return sections_map.get(form_type.upper(), [])


def try_write(path: str, text: str):
    """
    Write UTF-8 text to file (create/overwrite).
    
    Args:
        path: File path to write
        text: Text content to write
        
    Raises:
        IOError: If write fails
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def parse_and_save_doc(
    doc, 
    sub, 
    out_dir: str, 
    section_keys: List[str],
    ticker: str,
    form_type: str
) -> OutputMeta:
    """
    Parse SEC document and extract configured sections.
    
    This function:
    1. Parses the document using datamule's doc.parse()
    2. Saves the full parsed JSON for reference
    3. Extracts specific sections (trying case variants)
    4. Saves sections as .txt files
    5. Returns metadata about what was extracted
    
    Args:
        doc: Document object from datamule
        sub: Submission object from datamule
        out_dir: Output directory path
        section_keys: List of section keys to extract (e.g., ["item1", "item7"])
        ticker: Stock ticker symbol (passed explicitly)
        form_type: Form type like "10-K" or "10-Q" (passed explicitly)
        
    Returns:
        OutputMeta object with extraction results
        
    Raises:
        Exception: If parsing or file writing fails
    """
    # Parse the document (datamule handles HTML → structured data)
    logging.debug(f"Parsing {getattr(doc, 'path', '?')}")
    doc.parse()
    
    accession = getattr(sub, "accession", "unknown")
    filing_date = extract_filing_date(sub) or "unknown_date"
    
    ensure_dir(out_dir)
    
    # Save full parsed JSON for reference/debugging
    doc_json_path = safe_join(out_dir, f"{accession}.json")
    write_json(doc_json_path, getattr(doc, "data", {}))
    
    # Extract selected sections with case-insensitive fallback
    written = []
    for key in section_keys:
        variants = CASE_VARIANTS(key)  # Try "item7", "Item7", "ITEM7", etc.
        captured = False
        
        for v in variants:
            try:
                section_text = doc.get_section(v, format="text")
                if section_text and section_text[0].strip():
                    out_path = safe_join(out_dir, f"{key}.txt")
                    try_write(out_path, section_text[0])
                    written.append(key)
                    captured = True
                    logging.debug(f"Extracted {key} from {accession}")
                    break
            except Exception as e:
                logging.debug(f"Could not extract {v} from {accession}: {e}")
        
        if not captured:
            logging.info(f"Section not found: {key} | {accession}")
    
    # Extract metadata with fallbacks
    cik_val = getattr(sub, "cik", None)
    if cik_val is not None:
        cik_val = str(cik_val).zfill(10)  # Pad to 10 digits: "1045810" -> "0001045810"
    
    company_val = (
        getattr(sub, "company", None) or
        getattr(sub, "company_name", None) or
        getattr(sub, "entity_name", None)
    )
    
    # Create metadata object (use explicitly passed ticker and form_type)
    meta = OutputMeta(
        ticker=ticker,
        cik=cik_val,
        company=company_val,
        form=form_type,
        accession=accession,
        filing_date=filing_date,
        accepted_datetime=accepted_dt_str(sub),
        source_tar=None,  # Filled in by caller
        sections_written=written,
    )
    
    # Write metadata
    write_json(safe_join(out_dir, "metadata.json"), asdict(meta))
    
    return meta


# =============================================================================
# PORTFOLIO ORGANIZATION
# =============================================================================

def organize_portfolio_folders(base_path: str = ".") -> str:
    """
    Organize portfolio folders into 10-Ks_xmn/ and 10-Qs_xmn/.
    
    Moves raw datamule portfolio folders (*_10-qs, *_10-ks) into organized
    subdirectories to keep the workspace clean.
    
    Args:
        base_path: Base directory containing portfolio folders
        
    Returns:
        Status message with count of moved folders
    """
    q_folder = safe_join(base_path, "10-Qs_xmn")
    k_folder = safe_join(base_path, "10-Ks_xmn")
    
    ensure_dir(q_folder)
    ensure_dir(k_folder)
    
    moved = 0
    
    for name in os.listdir(base_path):
        full_path = safe_join(base_path, name)
        
        if not os.path.isdir(full_path):
            continue
        
        # Don't touch parsed output roots
        if name in {"10-K", "10-Q"}:
            continue
        
        # Move *_10-qs folders
        if name.endswith("_10-qs"):
            dest = safe_join(q_folder, name)
            if os.path.exists(dest):
                logging.info(f"Skipping move; destination exists: {dest}")
            else:
                try:
                    shutil.move(full_path, dest)
                    logging.info(f"Moved portfolio: {name} -> {os.path.basename(dest)}")
                    moved += 1
                except Exception as e:
                    logging.error(f"Failed to move {name}: {e}")
        
        # Move *_10-ks folders
        elif name.endswith("_10-ks"):
            dest = safe_join(k_folder, name)
            if os.path.exists(dest):
                logging.info(f"Skipping move; destination exists: {dest}")
            else:
                try:
                    shutil.move(full_path, dest)
                    logging.info(f"Moved portfolio: {name} -> {os.path.basename(dest)}")
                    moved += 1
                except Exception as e:
                    logging.error(f"Failed to move {name}: {e}")
    
    return f"Organized {moved} portfolio folders"


# =============================================================================
# CORE PROCESSING
# =============================================================================

def process_ticker(
    ticker: str,
    form_type: str,
    keep: int,
    sections_map: dict,
    include_amendments: bool,
    output_root: str,
    force: bool,
    sleep_s: float,
    manifest_fp,
    dry_run: bool = False
) -> Dict[str, any]:
    """
    Download and process filings for a single ticker and form type.
    
    Args:
        ticker: Stock ticker symbol
        form_type: SEC form type ("10-K" or "10-Q")
        keep: Number of most recent filings to keep
        sections_map: Dictionary mapping form types to section keys
        include_amendments: Whether to include amended filings
        output_root: Root directory for output
        force: Re-process even if output exists
        sleep_s: Seconds to sleep between downloads
        manifest_fp: Open file handle for manifest
        dry_run: If True, simulate without actually downloading
        
    Returns:
        Dictionary with processing results and statistics
    """
    form_type = form_type.upper()
    portfolio_dir = f"{ticker.lower()}_{form_type.lower()}s"
    output_base_dir = safe_join(output_root, form_type, ticker.upper())
    
    result = {
        "ticker": ticker,
        "form": form_type,
        "success": False,
        "filings_processed": 0,
        "sections_extracted": 0,
        "error": None
    }
    
    try:
        # Step 1: Download submissions
        if dry_run:
            logging.info(f"[DRY RUN] Would download {ticker} {form_type}")
            result["success"] = True
            return result
        
        logging.info(f"Downloading {ticker} {form_type} filings...")
        portfolio = Portfolio(portfolio_dir)
        
        try:
            portfolio.download_submissions(
                submission_type=form_type,
                document_type=form_type,
                ticker=ticker
            )
        except Exception as e:
            raise Exception(f"Download failed: {e}")
        
        # Step 2: Sort and filter submissions
        submissions = list(portfolio)
        submissions.sort(
            key=lambda s: (extract_filing_date(s) or "", getattr(s, "accession", "")),
            reverse=True
        )
        
        if not include_amendments:
            submissions = [
                s for s in submissions
                if not is_amendment(getattr(s, "submission_type", form_type))
            ]
        
        keep_submissions = submissions[:keep]
        
        if not keep_submissions:
            logging.warning(f"No submissions found for {ticker} {form_type}")
            result["success"] = True
            return result
        
        # Step 3: Build keep sets
        keep_tars = set()
        keep_pairs = set()
        
        for sub in keep_submissions:
            docs = get_docs_for_form(sub, form_type)
            if docs:
                try:
                    tar_name = docs[0].path.split("::")[0].split(os.sep)[-1]
                    keep_tars.add(tar_name)
                except Exception:
                    pass
            
            acc = getattr(sub, "accession", "unknown")
            fd = extract_filing_date(sub) or "unknown_date"
            keep_pairs.add((acc, fd))
        
        # Step 4: Cleanup
        prune_portfolio_tars(portfolio_dir, keep_tars)
        ensure_dir(output_base_dir)
        prune_old_output_dirs(output_base_dir, keep_pairs)
        
        # Step 5: Parse and save
        total_sections = 0
        
        for sub in keep_submissions:
            filing_date = extract_filing_date(sub) or "unknown_date"
            accession = getattr(sub, "accession", "unknown")
            doc_output_dir = safe_join(output_base_dir, f"{accession}_{filing_date}")
            
            if os.path.isdir(doc_output_dir) and not force:
                logging.info(f"Skipping existing: {ticker} {form_type} {accession}")
                result["filings_processed"] += 1
                continue
            
            ensure_dir(doc_output_dir)
            
            docs = pick_docs(get_docs_for_form(sub, form_type))
            if not docs:
                logging.warning(f"No documents for {ticker} {form_type} {accession}")
                continue
            
            all_written = []
            for doc in docs:
                meta = parse_and_save_doc(
                    doc=doc,
                    sub=sub,
                    out_dir=doc_output_dir,
                    section_keys=sections_for_form(form_type, sections_map),
                    ticker=ticker,
                    form_type=form_type
                )
                
                # Update source tar
                try:
                    tar_name = doc.path.split("::")[0].split(os.sep)[-1]
                except Exception:
                    tar_name = None
                meta.source_tar = tar_name
                
                # Write updated metadata
                write_json(safe_join(doc_output_dir, "metadata.json"), asdict(meta))
                all_written.extend(meta.sections_written)
                
                if sleep_s > 0:
                    time.sleep(sleep_s)
            
            # Update manifest
            manifest_row = {
                "ticker": ticker,
                "form": form_type,
                "accession": accession,
                "filing_date": filing_date,
                "output_dir": doc_output_dir,
                "sections_written": sorted(set(all_written)),
            }
            manifest_fp.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
            manifest_fp.flush()
            
            result["filings_processed"] += 1
            total_sections += len(all_written)
        
        result["sections_extracted"] = total_sections
        result["success"] = True
        
        logging.info(
            f"✓ {ticker} {form_type}: {result['filings_processed']} filings, "
            f"{total_sections} sections"
        )
        
    except Exception as e:
        result["error"] = str(e)
        logging.error(f"✗ {ticker} {form_type} failed: {e}")
    
    return result


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(
        description="Download and parse SEC filings for RAG pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download 1 10-K and 3 10-Qs for NVDA, MSFT, AAPL
  python S1Downloader.py --tickers NVDA,MSFT,AAPL --k10 1 --k10q 3
  
  # Use configuration file
  python S1Downloader.py --config config.json
  
  # Test without downloading (dry run)
  python S1Downloader.py --tickers AAPL --dry-run
  
  # Verbose output with log file
  python S1Downloader.py --tickers MSFT --verbose --log-file logs/download.log
        """
    )
    
    # Input options
    p.add_argument(
        "--tickers",
        type=str,
        help=f"Comma-separated ticker symbols (default: {DEFAULT_TICKERS})"
    )
    p.add_argument(
        "--config",
        type=str,
        help="Path to configuration JSON file (overrides other args)"
    )
    
    # Download options
    p.add_argument(
        "--k10",
        type=int,
        default=1,
        help="Number of most recent 10-Ks to keep per ticker (default: 1)"
    )
    p.add_argument(
        "--k10q",
        type=int,
        default=3,
        help="Number of most recent 10-Qs to keep per ticker (default: 3)"
    )
    p.add_argument(
        "--include-amendments",
        action="store_true",
        help="Include amended filings (10-K/A, 10-Q/A)"
    )
    
    # Output options
    p.add_argument(
        "--output-root",
        type=str,
        default=".",
        help="Root directory for output files (default: current directory)"
    )
    p.add_argument(
        "--organize-portfolios",
        action="store_true",
        default=True,
        help="Organize portfolio folders after processing (default: True, use --no-organize-portfolios to disable)"
    )
    p.add_argument(
        "--no-organize-portfolios",
        dest="organize_portfolios",
        action="store_false",
        help="Disable automatic portfolio organization"
    )
    
    # Behavior options
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-process filings even if output already exists"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate downloads without actually downloading"
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Seconds to sleep between operations (default: 0.25)"
    )
    
    # Logging options
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG level) logging"
    )
    p.add_argument(
        "--log-file",
        type=str,
        help="Write logs to file in addition to console"
    )
    
    # Utility
    p.add_argument(
        "--version",
        action="version",
        version=f"SEC Downloader v{VERSION}"
    )
    
    return p.parse_args()


def print_summary(stats: DownloadStats, start_time: float):
    """
    Print summary statistics after download completes.
    
    Args:
        stats: DownloadStats object with run statistics
        start_time: Start timestamp from time.time()
    """
    duration = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Tickers processed: {stats.total_tickers}")
    print(f"Forms processed:   {stats.total_forms_processed}")
    print(f"")
    print(f"Successful:        {stats.successful_downloads}")
    print(f"Skipped:           {stats.skipped_existing}")
    print(f"Failed:            {stats.failed_downloads}")
    print(f"Sections:          {stats.total_sections_extracted}")
    
    if stats.errors:
        print(f"\nErrors ({len(stats.errors)}):")
        for err in stats.errors[:5]:  # Show first 5 errors
            print(f"   • {err['ticker']} {err['form']}: {err['error']}")
        if len(stats.errors) > 5:
            print(f"   ... and {len(stats.errors) - 5} more")
    
    print("=" * 70)


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    args = parse_args()
    start_time = time.time()
    
    # Setup logging
    setup_logging(args.verbose, args.log_file)
    
    logging.info(f"SEC Filing Downloader v{VERSION}")
    logging.info("=" * 70)
    
    # Load configuration
    if args.config:
        try:
            config = load_config(args.config)
            tickers = config.get("tickers", DEFAULT_TICKERS)
            k10 = config.get("k10", args.k10)
            k10q = config.get("k10q", args.k10q)
            sections_map = config.get("sections", DEFAULT_SECTIONS)
        except Exception as e:
            logging.error(f"Failed to load config: {e}")
            sys.exit(1)
    else:
        tickers = args.tickers or DEFAULT_TICKERS
        k10 = args.k10
        k10q = args.k10q
        sections_map = DEFAULT_SECTIONS
    
    # Parse and validate tickers
    if isinstance(tickers, str):
        ticker_list = [t.strip() for t in tickers.split(",") if t.strip()]
    else:
        ticker_list = tickers
    
    try:
        ticker_list = validate_tickers(ticker_list)
    except ValueError as e:
        logging.error(f"Invalid tickers: {e}")
        sys.exit(1)
    
    logging.info(f"Tickers: {', '.join(ticker_list)}")
    logging.info(f"Forms: 10-K (keep={k10}), 10-Q (keep={k10q})")
    
    if args.dry_run:
        logging.info("DRY RUN MODE - No files will be downloaded")
    
    # Prepare manifest
    manifest_path = safe_join(
        args.output_root,
        f"manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    ensure_dir(args.output_root)
    
    # Initialize statistics
    stats = DownloadStats()
    stats.total_tickers = len(ticker_list)
    
    # Process all tickers
    forms = [("10-K", k10), ("10-Q", k10q)]
    
    with open(manifest_path, "w", encoding="utf-8") as manifest_fp:
        for ticker in ticker_list:
            for form_type, keep in forms:
                stats.total_forms_processed += 1
                
                result = process_ticker(
                    ticker=ticker,
                    form_type=form_type,
                    keep=keep,
                    sections_map=sections_map,
                    include_amendments=args.include_amendments,
                    output_root=args.output_root,
                    force=args.force,
                    sleep_s=args.sleep,
                    manifest_fp=manifest_fp,
                    dry_run=args.dry_run
                )
                
                if result["success"]:
                    stats.successful_downloads += 1
                    stats.total_sections_extracted += result.get("sections_extracted", 0)
                    if result.get("filings_processed", 0) == 0:
                        stats.skipped_existing += 1
                else:
                    stats.failed_downloads += 1
                    stats.errors.append({
                        "ticker": result["ticker"],
                        "form": result["form"],
                        "error": result.get("error", "Unknown error")
                    })
    
    # Organize portfolios if requested
    if args.organize_portfolios and not args.dry_run:
        msg = organize_portfolio_folders(base_path=args.output_root)
        logging.info(msg)
    
    # Print summary
    logging.info(f"Manifest written: {manifest_path}")
    print_summary(stats, start_time)
    
    # Exit with error code if any failures
    if stats.failed_downloads > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()