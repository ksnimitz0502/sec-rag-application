#!/usr/bin/env python3
"""
XBRL Financial Data Downloader - Step 6 of SEC RAG Pipeline
=============================================================

Downloads structured financial data from SEC's XBRL system to complement narrative chunks.
Fetches company facts via SEC API and filters to filing-specific metrics.

Author: Kyle
GitHub: [Your GitHub URL]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S6TableDownloader.py
    python S6TableDownloader.py --mode facts
    python S6TableDownloader.py --verbose --trace
    python S6TableDownloader.py --help

Features:
    - Downloads from SEC CompanyFacts API (free, no authentication)
    - Dual-tier filtering: accession-first (primary), period-end fallback
    - Rate limiting (5 req/sec default, respects SEC guidelines)
    - Exponential backoff retry logic
    - Intelligent caching (avoids redundant downloads)
    - MVP concept filtering (11 core financial metrics)
    - Comprehensive error handling and statistics

Why XBRL for RAG:
    Steps 1-5 extract narrative text for semantic search ("Explain Microsoft's strategy").
    Step 6 extracts structured financial data for precise queries ("What was Microsoft's Q3 revenue?").
    Combined: RAG system handles both qualitative and quantitative questions.

Filtering Strategy:
    Primary (Accession-based):
        - Filter facts where accn field matches filing accession number
        - Most reliable method - directly links facts to specific filing
        - Used in 95%+ of cases
    
    Fallback (Period-end based):
        - If accession filter yields nothing, infer period end from HTML/XML
        - Filter facts by end date
        - Handles edge cases where accession matching fails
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
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import requests

# Load environment variables for SEC email
try:
    from config import get_sec_email
except ImportError:
    # Fallback if config.py not available
    def get_sec_email():
        return os.getenv('SEC_EDGAR_EMAIL')

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"

# SEC API configuration
# User-Agent for SEC requests - reads email from environment variable
_sec_email = get_sec_email() or "your-email@example.com"
SEC_UA = os.getenv("SEC_UA", f"SEC-RAG-Project/1.0 (contact: {_sec_email})")
BASES_DEFAULT = "10-K,10-Q"

# Directory structure
CACHE_DIR = Path(".cache_sec")
RAW_FILES_DIR = Path("xbrl_raw")  # Only used in --mode files/both
INDEX_DIR = Path("xbrl_index")    # Only used in --mode files/both
FACTS_DIR = Path("xbrl_facts")
FACTS_COMPANY_DIR = FACTS_DIR / "company"
FACTS_FILTERED_DIR = FACTS_DIR / "filtered"
LOGS_DIR = Path("logs")

# Create directories (RAW_FILES_DIR and INDEX_DIR created only when needed)
for p in [CACHE_DIR, FACTS_DIR, FACTS_COMPANY_DIR, FACTS_FILTERED_DIR, LOGS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# SEC API endpoints
TICKERS_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANYFACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_pad}.json"
FILING_INDEX_TMPL = "https://www.sec.gov/Archives/edgar/data/{cik_nolead}/{acc_nodash}/index.json"

# File patterns for XBRL artifacts
XBRL_FILE_PATTERNS = (
    re.compile(r"(?i)(ins|instance).*\.xml$"),
    re.compile(r"(?i)(cal|calculation).*\.xml$"),
    re.compile(r"(?i)(def|definition).*\.xml$"),
    re.compile(r"(?i)(lab|label).*\.xml$"),
    re.compile(r"(?i)(pre|presentation).*\.xml$"),
    re.compile(r"(?i)filingsummary\.xml$"),
)
IXBRL_PRIMARY_RX = re.compile(r"(?i)\.htm(l)?$")

# MVP financial concepts to extract (US-GAAP taxonomy)
# MVP financial concepts to extract (US-GAAP taxonomy)
# MVP financial concepts to extract (US-GAAP taxonomy)
# Generated from diagnostic analysis of 20 companies (concepts used by 10+ companies)
MVP_CONCEPTS = [
    # REVENUE (Core concepts - 18/20 coverage)
    ("us-gaap", "Revenues"),  # 18/20 companies
    ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),  # 16/20 (ASC 606)
    ("us-gaap", "CostOfGoodsAndServicesSold"),  # 10/20 companies
    ("us-gaap", "CostOfRevenue"),  # 7/20 companies
    ("us-gaap", "SalesRevenueNet"),  # 9/20 companies
    ("us-gaap", "GrossProfit"),  # 11/20 companies
    
    # PROFITABILITY (Core income statement)
    ("us-gaap", "OperatingIncomeLoss"),  # 16/20 companies
    ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"),  # 19/20
    ("us-gaap", "NetIncomeLoss"),  # 20/20 companies
    ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),  # 13/20 companies
    ("us-gaap", "ComprehensiveIncomeNetOfTax"),  # 20/20 companies
    
    # EARNINGS PER SHARE
    ("us-gaap", "EarningsPerShareBasic"),  # 19/20 companies
    ("us-gaap", "EarningsPerShareDiluted"),  # 18/20 companies
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),  # 19/20 companies
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),  # 18/20 companies
    ("us-gaap", "CommonStockSharesOutstanding"),  # 12/20 companies
    
    # BALANCE SHEET - ASSETS
    ("us-gaap", "Assets"),  # 20/20 companies
    ("us-gaap", "AssetsCurrent"),  # 17/20 companies
    ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),  # 19/20 companies
    ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),  # 19/20 companies
    ("us-gaap", "AccountsReceivableNetCurrent"),  # 15/20 companies
    ("us-gaap", "InventoryNet"),  # 16/20 companies
    ("us-gaap", "PropertyPlantAndEquipmentNet"),  # Common concept
    ("us-gaap", "Goodwill"),  # Common concept
    ("us-gaap", "IntangibleAssetsNetExcludingGoodwill"),  # 18/20 companies
    
    # BALANCE SHEET - LIABILITIES
    ("us-gaap", "Liabilities"),  # Common concept
    ("us-gaap", "LiabilitiesCurrent"),  # Common concept
    ("us-gaap", "LiabilitiesNoncurrent"),  # Common concept
    ("us-gaap", "AccountsPayableCurrent"),  # 16/20 companies
    ("us-gaap", "DeferredRevenueCurrent"),  # 11/20 companies
    ("us-gaap", "DeferredRevenueNoncurrent"),  # 8/20 companies
    ("us-gaap", "LongTermDebt"),  # 18/20 companies
    ("us-gaap", "LongTermDebtCurrent"),  # 15/20 companies
    ("us-gaap", "LongTermDebtNoncurrent"),  # 15/20 companies
    ("us-gaap", "ShortTermBorrowings"),  # 10/20 companies
    
    # BALANCE SHEET - EQUITY
    ("us-gaap", "StockholdersEquity"),  # 20/20 companies
    ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),  # 12/20
    ("us-gaap", "RetainedEarningsAccumulatedDeficit"),  # 20/20 companies
    ("us-gaap", "AccumulatedOtherComprehensiveIncomeLossNetOfTax"),  # 20/20 companies
    ("us-gaap", "CommonStockValue"),  # Common concept
    ("us-gaap", "AdditionalPaidInCapital"),  # Common concept
    
    # CASH FLOW STATEMENT
    ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),  # 20/20 companies
    ("us-gaap", "NetCashProvidedByUsedInInvestingActivities"),  # 20/20 companies
    ("us-gaap", "NetCashProvidedByUsedInFinancingActivities"),  # 20/20 companies
    ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),  # Common concept
    ("us-gaap", "Depreciation"),  # Common concept
    ("us-gaap", "DepreciationDepletionAndAmortization"),  # Common concept
    ("us-gaap", "PaymentsToAcquireBusinessesNetOfCashAcquired"),  # 17/20 companies
    
    # OPERATING EXPENSES
    ("us-gaap", "OperatingExpenses"),  # Common concept
    ("us-gaap", "ResearchAndDevelopmentExpense"),  # Common concept
    ("us-gaap", "SellingGeneralAndAdministrativeExpense"),  # Common concept
    ("us-gaap", "InterestExpense"),  # Common concept
    
    # TAX
    ("us-gaap", "IncomeTaxExpenseBenefit"),  # 20/20 companies
    ("us-gaap", "CurrentIncomeTaxExpenseBenefit"),  # 18/20 companies
    ("us-gaap", "DeferredIncomeTaxExpenseBenefit"),  # 20/20 companies
    ("us-gaap", "EffectiveIncomeTaxRateContinuingOperations"),  # 20/20 companies
    
    # SHARE-BASED COMPENSATION
    ("us-gaap", "ShareBasedCompensation"),  # 17/20 companies
    ("us-gaap", "AllocatedShareBasedCompensationExpense"),  # 17/20 companies
]

# Date parsing regex
_DATE_RX = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DATE_RX = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
    re.I
)


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class DownloadStats:
    """Statistics for the XBRL download operation."""
    total_filings_found: int = 0
    filings_processed: int = 0
    filings_failed: int = 0
    facts_downloaded: int = 0
    facts_cached: int = 0
    accession_filter_used: int = 0
    period_end_filter_used: int = 0
    no_facts_found: int = 0
    total_facts_kept: int = 0
    facts_by_ticker: Dict[str, int] = field(default_factory=dict)
    facts_by_form: Dict[str, int] = field(default_factory=dict)
    http_requests: int = 0
    cache_hits: int = 0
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
# HTTP CLIENT WITH RATE LIMITING
# =============================================================================

class Http:
    """
    HTTP client with rate limiting and retry logic.
    
    Implements polite scraping practices:
    - Rate limiting (default 5 req/sec)
    - Exponential backoff retry
    - Proper User-Agent header
    """
    
    def __init__(self, rps: float = 5.0, timeout: float = 30.0, max_retries: int = 4):
        """
        Initialize HTTP client.
        
        Args:
            rps: Requests per second (rate limit)
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
        """
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": SEC_UA,
            "Accept": "application/json, text/plain, */*",
        })
        self.timeout = timeout
        self.max_retries = max_retries
        self.min_interval = 1.0 / max(0.1, rps)
        self._last_call = 0.0
        self.stats = {"requests": 0, "retries": 0}
        
        logging.debug(f"HTTP client initialized: {rps} req/sec, timeout={timeout}s")

    def _sleep_rate(self):
        """Sleep to enforce rate limit."""
        now = time.time()
        dt = now - self._last_call
        if dt < self.min_interval:
            sleep_time = self.min_interval - dt
            logging.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)
        self._last_call = time.time()

    def get(self, url: str) -> requests.Response:
        """
        GET request with retry logic.
        
        Args:
            url: URL to fetch
            
        Returns:
            Response object
            
        Raises:
            requests.RequestException: If all retries fail
        """
        attempt = 0
        while True:
            self._sleep_rate()
            self.stats["requests"] += 1
            
            try:
                logging.debug(f"GET {url} (attempt {attempt + 1})")
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                if attempt >= self.max_retries:
                    logging.error(f"Failed after {self.max_retries} retries: {url}")
                    raise
                attempt += 1
                self.stats["retries"] += 1
                sleep_time = 2 ** attempt + 0.1 * attempt
                logging.warning(f"Request failed, retrying in {sleep_time:.1f}s: {e}")
                time.sleep(sleep_time)
                continue
            
            # Handle rate limiting and server errors
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt >= self.max_retries:
                    logging.error(f"HTTP {resp.status_code} after {self.max_retries} retries")
                    return resp
                attempt += 1
                self.stats["retries"] += 1
                sleep_time = 2 ** attempt + 0.1 * attempt
                logging.warning(f"HTTP {resp.status_code}, retrying in {sleep_time:.1f}s")
                time.sleep(sleep_time)
                continue
            
            logging.debug(f"HTTP {resp.status_code} for {url}")
            return resp


# Global HTTP client
http: Optional[Http] = None


# =============================================================================
# UTILITIES
# =============================================================================

def sha256_bytes(b: bytes) -> str:
    """Calculate SHA256 hash of bytes."""
    return hashlib.sha256(b).hexdigest()


def pad_cik(cik: int | str) -> str:
    """Pad CIK to 10 digits."""
    return str(cik).strip().zfill(10)


def cik_path_component(cik: int | str) -> str:
    """Convert CIK to path component (no leading zeros)."""
    return str(int(str(cik)))


def accession_no_nodash(accession: str) -> str:
    """Remove dashes from accession number."""
    return accession.replace("-", "")


def write_json(path: Path, obj: dict):
    """Write JSON object to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_bytes(path: Path, data: bytes):
    """Write bytes to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def log_event(ev: dict):
    """Write event to log file."""
    line = json.dumps(ev, ensure_ascii=False)
    with open(LOGS_DIR / "xbrl_downloader.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# =============================================================================
# TICKER TO CIK MAPPING
# =============================================================================

def load_ticker_map(force: bool = False) -> Dict[str, str]:
    """
    Load ticker to CIK mapping from SEC.
    
    Args:
        force: If True, re-download even if cached
        
    Returns:
        Dictionary mapping ticker to padded CIK
    """
    cache_file = CACHE_DIR / "company_tickers.json"
    
    if cache_file.exists() and not force:
        logging.debug("Loading ticker map from cache")
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        logging.info("Downloading ticker map from SEC")
        resp = http.get(TICKERS_MAP_URL)
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to fetch company_tickers.json: {resp.status_code}")
        data = resp.json()
        write_json(cache_file, data)
        logging.debug(f"Cached ticker map: {len(data)} entries")
    
    # Parse mapping
    mapping: Dict[str, str] = {}
    for _, row in (data.items() if isinstance(data, dict) else enumerate(data)):
        tck = row.get("ticker") or row.get("Ticker")
        cik = row.get("cik_str") or row.get("cik") or row.get("CIK")
        if tck and cik:
            mapping[str(tck).upper()] = pad_cik(cik)
    
    logging.info(f"Loaded {len(mapping)} ticker-to-CIK mappings")
    return mapping


# =============================================================================
# FILING DISCOVERY
# =============================================================================

def find_filings(
    bases: List[str],
    tickers: Optional[List[str]] = None
) -> List[Tuple[str, str, str, Path]]:
    """
    Find all filing directories.
    
    Args:
        bases: List of base directories (e.g., ["10-K", "10-Q"])
        tickers: Optional list of tickers to filter
        
    Returns:
        List of tuples: (form, ticker, accession, filing_dir_path)
    """
    out: List[Tuple[str, str, str, Path]] = []
    tickset = {t.upper() for t in tickers} if tickers else None
    
    for base in bases:
        root = Path(base)
        if not root.is_dir():
            logging.warning(f"Base directory not found: {base}")
            continue
        
        try:
            ticker_list = sorted(os.listdir(root))
        except Exception as e:
            logging.error(f"Could not list directory {root}: {e}")
            continue
        
        for t in ticker_list:
            if tickset and t.upper() not in tickset:
                continue
            
            tdir = root / t
            if not tdir.is_dir():
                continue
            
            try:
                accession_list = sorted(os.listdir(tdir))
            except Exception as e:
                logging.warning(f"Could not list ticker directory {tdir}: {e}")
                continue
            
            for acc_folder in accession_list:
                fdir = tdir / acc_folder
                if not fdir.is_dir():
                    continue
                acc = acc_folder.split("_")[0] if "_" in acc_folder else acc_folder
                out.append((root.name, t, acc, fdir))
    
    return out


# =============================================================================
# COMPANYFACTS DOWNLOAD
# =============================================================================

def fetch_companyfacts(cik_pad: str, ticker: str, force: bool = False) -> Optional[dict]:
    """
    Fetch CompanyFacts JSON for a CIK.
    
    Args:
        cik_pad: Padded 10-digit CIK
        ticker: Stock ticker (for logging)
        force: If True, re-download even if cached
        
    Returns:
        CompanyFacts JSON dict or None if failed
    """
    cache_file = FACTS_COMPANY_DIR / f"CIK{cik_pad}.json"
    
    if cache_file.exists() and not force:
        logging.debug(f"{ticker}: Loading CompanyFacts from cache")
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.warning(f"{ticker}: Failed to load cached CompanyFacts: {e}")
    
    # Download from SEC API
    url = COMPANYFACTS_URL_TMPL.format(cik_pad=cik_pad)
    logging.debug(f"{ticker}: Downloading CompanyFacts from {url}")
    
    try:
        resp = http.get(url)
        if resp.status_code == 404:
            logging.warning(f"{ticker}: No CompanyFacts available (404)")
            return None
        if resp.status_code != 200:
            logging.error(f"{ticker}: CompanyFacts download failed: HTTP {resp.status_code}")
            return None
        
        data = resp.json()
        write_json(cache_file, data)
        logging.info(f"{ticker}: Downloaded and cached CompanyFacts")
        return data
        
    except Exception as e:
        logging.error(f"{ticker}: CompanyFacts fetch failed: {e}")
        return None


# =============================================================================
# FACT FILTERING
# =============================================================================

def filter_facts_for_accession(cf: dict, accession: str) -> dict:
    """
    Filter CompanyFacts to specific accession (primary method).
    
    Args:
        cf: CompanyFacts JSON dict
        accession: Accession number to filter
        
    Returns:
        Dict of filtered facts by concept
    """
    out = {}
    facts = cf.get("facts", {})
    
    for ns_key, ns_data in facts.items():
        for concept, data in ns_data.items():
            full_key = f"{ns_key}:{concept}"
            
            # Check if this is an MVP concept
            if (ns_key, concept) not in MVP_CONCEPTS:
                continue
            
            units = data.get("units", {})
            kept = []
            
            for unit_name, rows in units.items():
                for row in rows:
                    if row.get("accn") == accession:
                        kept.append(row)
            
            if kept:
                out[full_key] = kept
    
    return out


def filter_facts_for_end_date(cf: dict, end_date: str) -> dict:
    """
    Filter CompanyFacts to specific period end date (fallback method).
    
    Args:
        cf: CompanyFacts JSON dict
        end_date: Period end date (YYYY-MM-DD)
        
    Returns:
        Dict of filtered facts by concept
    """
    out = {}
    facts = cf.get("facts", {})
    
    for ns_key, ns_data in facts.items():
        for concept, data in ns_data.items():
            full_key = f"{ns_key}:{concept}"
            
            # Check if this is an MVP concept
            if (ns_key, concept) not in MVP_CONCEPTS:
                continue
            
            units = data.get("units", {})
            kept = []
            
            for unit_name, rows in units.items():
                for row in rows:
                    if row.get("end") == end_date:
                        kept.append(row)
            
            if kept:
                out[full_key] = kept
    
    return out


# =============================================================================
# DATE INFERENCE (FALLBACK)
# =============================================================================

def _canon_date(s: str) -> Optional[str]:
    """Canonicalize date string to YYYY-MM-DD."""
    s = s.strip()
    
    # Try ISO format
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    
    # Try long format (e.g., "January 31, 2024")
    months = {
        "january": "01", "february": "02", "march": "03", "april": "04",
        "may": "05", "june": "06", "july": "07", "august": "08",
        "september": "09", "october": "10", "november": "11", "december": "12"
    }
    
    for month_name, month_num in months.items():
        pattern = rf"{month_name}\s+(\d{{1,2}}),?\s+(\d{{4}})"
        m = re.search(pattern, s, re.I)
        if m:
            day = m.group(1).zfill(2)
            year = m.group(2)
            return f"{year}-{month_num}-{day}"
    
    return None


def _find_filing_summary(form: str, ticker: str, accession: str) -> Optional[Path]:
    """Find FilingSummary.xml file."""
    base = RAW_FILES_DIR / form / ticker / accession_no_nodash(accession)
    for p in base.glob("*"):
        if p.name.lower() == "filingsummary.xml":
            return p
    return None


def _find_candidate_instance_xmls(form: str, ticker: str, accession: str) -> List[Path]:
    """Find candidate instance XML files."""
    base = RAW_FILES_DIR / form / ticker / accession_no_nodash(accession)
    out = []
    for p in sorted(base.glob("*.xml")):
        for pat in XBRL_FILE_PATTERNS:
            if pat.search(p.name):
                out.append(p)
                break
    return out


def _dates_from_html(html_path: Optional[Path]) -> List[Tuple[str, str, int]]:
    """Extract dates from HTML file."""
    out: List[Tuple[str, str, int]] = []
    if not html_path:
        return out
    
    try:
        txt = html_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return out
    
    # Search for common date patterns
    for m in _DATE_RX.finditer(txt):
        out.append((m.group(0), "html_any_iso", 5))
    for m in _MONTH_DATE_RX.finditer(txt):
        out.append((m.group(0), "html_any_long", 5))
    
    return out


def _dates_from_filingsummary_xml(path: Optional[Path]) -> List[Tuple[str, str, int]]:
    """Extract dates from FilingSummary.xml."""
    out: List[Tuple[str, str, int]] = []
    if not path:
        return out
    
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return out
    
    tags = (
        "PeriodEnd", "PeriodEndDate", "EndDate", "ReportPeriod",
        "RptPeriod", "RptPeriodEnd", "Period", "DocumentPeriodEndDate"
    )
    
    for tag in tags:
        for m in re.finditer(fr"<{tag}[^>]*>([^<]+)</{tag}>", raw, flags=re.I):
            out.append((m.group(1), f"fs_tag_{tag}", 90))
    
    for m in re.finditer(
        r'\b(PeriodEnd|PeriodEndDate|EndDate|ReportPeriod|RptPeriod|'
        r'RptPeriodEnd|Period|DocumentPeriodEndDate)\s*=\s*"([^"]+)"',
        raw, flags=re.I
    ):
        out.append((m.group(2), f"fs_attr_{m.group(1)}", 85))
    
    return out


def _dates_from_instance_xmls(paths: List[Path]) -> List[Tuple[str, str, int]]:
    """Extract dates from instance XML files."""
    out: List[Tuple[str, str, int]] = []
    
    for p in paths:
        try:
            tree = ET.parse(str(p))
            root = tree.getroot()
        except Exception:
            continue
        
        # Look for DocumentPeriodEndDate element
        for el in root.iter():
            local = el.tag.split("}")[-1].lower()
            if local == "documentperiodenddate":
                val = (el.text or "").strip()
                if val:
                    out.append((val, f"ins_dei_element:{p.name}", 95))
        
        # Look for context period end dates
        for ctx in root.iter():
            if ctx.tag.split("}")[-1].lower() != "context":
                continue
            for child in ctx:
                if child.tag.split("}")[-1].lower() != "period":
                    continue
                for sub in child:
                    if sub.tag.split("}")[-1].lower() == "enddate":
                        val = (sub.text or "").strip()
                        if val:
                            out.append((val, f"ins_context_endDate:{p.name}", 70))
    
    return out


def _pick_best_date(
    cands: List[Tuple[str, str, int]],
    filing_date: Optional[str],
    trace: bool = False
) -> Optional[Tuple[str, str]]:
    """
    Pick best date from candidates.
    
    Args:
        cands: List of (date_string, source, weight) tuples
        filing_date: Filing date for distance calculation
        trace: If True, log candidate selection process
        
    Returns:
        Tuple of (chosen_date, source_list) or None
    """
    if not cands:
        return None
    
    # Canonicalize dates and track best weight per date
    best: Dict[str, Tuple[int, List[str]]] = {}
    for s, src, w in cands:
        canon = _canon_date(s)
        if not canon:
            continue
        if canon not in best or w > best[canon][0]:
            best[canon] = (w, [src])
        elif w == best[canon][0]:
            best[canon][1].append(src)
    
    if not best:
        return None
    
    # Calculate distance to filing date if available
    filing_dt = None
    if filing_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", filing_date):
        try:
            filing_dt = datetime.strptime(filing_date, "%Y-%m-%d")
        except Exception:
            filing_dt = None
    
    items = []
    for d, (w, srcs) in best.items():
        dist = 999999
        if filing_dt:
            try:
                dd = datetime.strptime(d, "%Y-%m-%d")
                dist = abs((filing_dt - dd).days)
            except Exception:
                pass
        items.append((d, w, len(set(srcs)), dist, sorted(set(srcs))))
    
    # Sort by weight desc, source count desc, distance asc, date asc
    items.sort(key=lambda x: (x[1], x[2], -x[3], x[0]))
    chosen = items[-1]
    
    if trace:
        logging.debug(f"Date candidates: {len(cands)} total, {len(best)} unique")
        logging.debug(f"Chosen: {chosen[0]} from {'+'.join(chosen[4])}")
    
    return chosen[0], "+".join(chosen[4])


def infer_period_end(
    form: str,
    ticker: str,
    accession: str,
    filing_date: Optional[str],
    trace: bool = False
) -> Optional[Tuple[str, str]]:
    """
    Infer period end date from HTML and XML files.
    
    Args:
        form: Form type
        ticker: Stock ticker
        accession: Accession number
        filing_date: Filing date for distance calculation
        trace: If True, log inference process
        
    Returns:
        Tuple of (period_end_date, source_description) or None
    """
    base = RAW_FILES_DIR / form / ticker / accession_no_nodash(accession)
    
    # Find HTML file
    html = None
    for p in sorted(base.glob("*.htm*"), key=lambda x: (len(x.name), x.name.lower())):
        html = p
        break
    
    # Find FilingSummary.xml
    fs = _find_filing_summary(form, ticker, accession)
    
    # Find instance XMLs
    insts = _find_candidate_instance_xmls(form, ticker, accession)
    
    # Collect date candidates
    cands: List[Tuple[str, str, int]] = []
    cands += _dates_from_html(html)
    cands += _dates_from_filingsummary_xml(fs)
    cands += _dates_from_instance_xmls(insts)
    
    # Pick best date
    picked = _pick_best_date(cands, filing_date, trace=trace)
    
    if trace and picked:
        logging.debug(
            f"Period-end inference: {len(cands)} candidates, "
            f"chose {picked[0]} from {picked[1]}"
        )
    
    return picked


# =============================================================================
# PROCESSING ORCHESTRATION
# =============================================================================

def process_filing(
    form: str,
    ticker: str,
    accession: str,
    fdir: Path,
    cik_pad: str,
    mode: str,
    force: bool,
    trace: bool,
    stats: DownloadStats
) -> bool:
    """
    Process a single filing.
    
    Args:
        form: Form type
        ticker: Stock ticker
        accession: Accession number
        fdir: Filing directory path
        cik_pad: Padded CIK
        mode: Processing mode (files/facts/both)
        force: Force re-download
        trace: Enable trace logging
        stats: Statistics tracker
        
    Returns:
        True if successful
    """
    try:
        # Skip file downloads for now (mode='facts')
        if mode in ("facts", "both"):
            # Fetch CompanyFacts
            cf = fetch_companyfacts(cik_pad, ticker, force=False)
            if cf:
                stats.cache_hits += 1
            else:
                stats.facts_downloaded += 1
            
            if not cf:
                logging.warning(f"{ticker}: No CompanyFacts available")
                stats.no_facts_found += 1
                return False
            
            # Extract filing date
            filing_date = fdir.name.split("_")[-1] if "_" in fdir.name else None
            
            # Try accession-first filtering (primary method)
            filt = filter_facts_for_accession(cf, accession)
            used_method = None
            period_end = None
            pe_src = None
            
            if filt:
                used_method = "accession"
                stats.accession_filter_used += 1
                logging.debug(f"{ticker}: Used accession filter")
            else:
                # Fallback: infer period end and filter by date
                logging.debug(f"{ticker}: Accession filter empty, trying period-end")
                pe = infer_period_end(form, ticker, accession, filing_date, trace=trace)
                if pe:
                    period_end, pe_src = pe
                    filt = filter_facts_for_end_date(cf, period_end)
                    if filt:
                        used_method = "period_end"
                        stats.period_end_filter_used += 1
                        logging.debug(f"{ticker}: Used period-end filter: {period_end}")
            
            if not filt:
                logging.warning(f"{ticker}: No facts matched filters")
                stats.no_facts_found += 1
                return False
            
            # Save filtered facts
            outp = FACTS_FILTERED_DIR / form / ticker
            outp.mkdir(parents=True, exist_ok=True)
            save = outp / f"{accession_no_nodash(accession)}.json"
            
            write_json(save, {
                "ticker": ticker,
                "form": form,
                "accession": accession,
                "end_date": period_end,
                "facts": filt
            })
            
            # Update statistics
            fact_count = sum(len(v) for v in filt.values())
            stats.total_facts_kept += fact_count
            
            if ticker not in stats.facts_by_ticker:
                stats.facts_by_ticker[ticker] = 0
            stats.facts_by_ticker[ticker] += fact_count
            
            if form not in stats.facts_by_form:
                stats.facts_by_form[form] = 0
            stats.facts_by_form[form] += fact_count
            
            method_str = f"method={used_method}"
            if used_method == "period_end" and pe_src:
                method_str += f" [{pe_src}]"
            
            logging.info(
                f"{form}/{ticker}/{os.path.basename(fdir)}: "
                f"{fact_count} facts | {method_str}"
            )
            
            stats.filings_processed += 1
            return True
            
    except Exception as e:
        error_msg = f"{form}/{ticker}/{accession}: {e}"
        stats.errors.append(error_msg)
        stats.filings_failed += 1
        logging.error(f"Failed to process filing: {e}")
        return False


def run(
    bases: List[str],
    tickers: Optional[List[str]],
    mode: str,
    limit: int,
    rps: float,
    force: bool,
    trace: bool
) -> DownloadStats:
    """
    Main processing orchestration.
    
    Args:
        bases: List of base directories
        tickers: Optional ticker filter
        mode: Processing mode
        limit: Maximum filings to process
        rps: Requests per second
        force: Force re-download
        trace: Enable trace logging
        
    Returns:
        DownloadStats with operation results
    """
    global http
    http = Http(rps=rps)
    stats = DownloadStats()
    
    # Load ticker-to-CIK mapping
    tmap = load_ticker_map()
    
    # Find filings
    filings = find_filings(bases, tickers)
    stats.total_filings_found = len(filings)
    
    if limit:
        filings = filings[:limit]
    
    logging.info(f"Found {len(filings)} filings to process")
    
    # Process each filing
    for i, (form, ticker, accession, fdir) in enumerate(filings, 1):
        cik_pad = tmap.get(ticker.upper())
        if not cik_pad:
            logging.warning(f"No CIK found for ticker: {ticker}")
            stats.filings_failed += 1
            continue
        
        logging.info(f"[{i}/{len(filings)}] {form}/{ticker}/{accession}")
        
        process_filing(
            form, ticker, accession, fdir, cik_pad,
            mode, force, trace, stats
        )
    
    # Add HTTP stats
    if http:
        stats.http_requests = http.stats["requests"]
    
    return stats


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: DownloadStats, duration: float):
    """
    Print summary statistics after download operation.
    
    Args:
        stats: DownloadStats with operation results
        duration: Time taken in seconds
    """
    print("\n" + "=" * 70)
    print("XBRL DOWNLOAD SUMMARY")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Filings found:     {stats.total_filings_found}")
    print(f"")
    print(f"Processed:         {stats.filings_processed}")
    print(f"Failed:            {stats.filings_failed}")
    print(f"No facts:          {stats.no_facts_found}")
    print(f"")
    print(f"Total facts:       {stats.total_facts_kept:,}")
    print(f"Cache hits:        {stats.cache_hits}")
    print(f"Downloaded:        {stats.facts_downloaded}")
    print(f"HTTP requests:     {stats.http_requests}")
    
    # Filtering method breakdown
    total_filtered = stats.accession_filter_used + stats.period_end_filter_used
    if total_filtered > 0:
        acc_pct = (stats.accession_filter_used / total_filtered) * 100
        pe_pct = (stats.period_end_filter_used / total_filtered) * 100
        print(f"")
        print(f"Filtering methods:")
        print(f"   Accession:      {stats.accession_filter_used} ({acc_pct:.1f}%)")
        print(f"   Period-end:     {stats.period_end_filter_used} ({pe_pct:.1f}%)")
    
    if stats.facts_by_ticker:
        print(f"\nFacts by ticker:")
        for ticker in sorted(stats.facts_by_ticker.keys()):
            count = stats.facts_by_ticker[ticker]
            print(f"   {ticker}: {count:,}")
    
    if stats.facts_by_form:
        print(f"\nFacts by form type:")
        for form in sorted(stats.facts_by_form.keys()):
            count = stats.facts_by_form[form]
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
        description="Download XBRL financial data from SEC CompanyFacts API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download facts for all filings
  python S6TableDownloader.py
  
  # Download facts only (skip file downloads)
  python S6TableDownloader.py --mode facts
  
  # Verbose mode with trace logging
  python S6TableDownloader.py --verbose --trace
  
  # Process specific tickers only
  python S6TableDownloader.py --tickers AAPL,MSFT
  
  # Limit to first 5 filings (for testing)
  python S6TableDownloader.py --limit 5
  
  # Force re-download (ignore cache)
  python S6TableDownloader.py --force

Output:
  xbrl_facts/filtered/FORM/TICKER/ACCESSION.json
  
  Each file contains:
    - ticker, form, accession, end_date
    - facts: Dictionary of financial metrics by concept
    
Filtering Methods:
  Primary (Accession):
    - Matches facts where accn field equals filing accession
    - Most reliable - directly links facts to filing
    - Used in 95%+ of cases
    
  Fallback (Period-end):
    - Infers period end from HTML/XML files
    - Filters facts by end date
    - Used when accession filter yields no results
        """
    )
    
    # Input options
    p.add_argument(
        "--bases",
        type=str,
        default=BASES_DEFAULT,
        help="Comma-separated base directories (default: 10-K,10-Q)"
    )
    p.add_argument(
        "--tickers",
        type=str,
        default="",
        help="Comma-separated tickers to include (default: all)"
    )
    
    # Processing options
    p.add_argument(
        "--mode",
        type=str,
        default="facts",
        choices=["files", "facts", "both"],
        help="What to fetch (default: facts)"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N filings (default: 0 = no limit)"
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files exist"
    )
    
    # Rate limiting
    p.add_argument(
        "--rps",
        type=float,
        default=5.0,
        help="Requests per second (default: 5.0)"
    )
    
    # Debugging
    p.add_argument(
        "--trace",
        action="store_true",
        help="Print period-end inference details (fallback path)"
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG level) logging"
    )
    
    # Utility
    p.add_argument(
        "--version",
        action="version",
        version=f"XBRL Downloader v{VERSION}"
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
    
    logging.info(f"XBRL Financial Data Downloader v{VERSION}")
    logging.info("=" * 70)
    
    # Parse arguments
    bases = [b.strip() for b in args.bases.split(",") if b.strip()]
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or None
    
    if not bases:
        logging.error("No base directories specified")
        sys.exit(1)
    
    logging.info(f"Base directories: {', '.join(bases)}")
    if tickers:
        logging.info(f"Filtering tickers: {', '.join(tickers)}")
    logging.info(f"Mode: {args.mode}")
    logging.info(f"Rate limit: {args.rps} req/sec")
    
    # Run processing
    try:
        stats = run(
            bases=bases,
            tickers=tickers,
            mode=args.mode,
            limit=args.limit,
            rps=args.rps,
            force=args.force,
            trace=args.trace
        )
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        sys.exit(1)
    
    # Print summary
    duration = time.time() - start_time
    print_summary(stats, duration)
    
    # Exit with error code if any failures
    if stats.filings_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()