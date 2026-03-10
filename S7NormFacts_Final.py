#!/usr/bin/env python3
"""
XBRL Facts Normalizer - Step 7 of SEC RAG Pipeline
===================================================

Normalizes XBRL facts from CompanyFacts files into standardized rows and fact cards.
Handles multi-period data, YTD to quarterly periodization, and fiscal period labeling.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S7NormFacts.py
    python S7NormFacts.py --preview 5
    python S7NormFacts.py --verbose
    python S7NormFacts.py --help

Features:
    - Normalizes XBRL facts from CompanyFacts JSON files
    - Matches facts to specific filings (accession-based)
    - Handles instant vs duration fact types
    - Periodizes YTD values into quarterly values
    - Creates human-readable fact cards for RAG
    - Supports multiple concepts with unit validation
    - Comprehensive error handling and statistics

Why Normalization:
    CompanyFacts contain ALL historical data across many filings. Step 7:
    1. Filters facts to specific filings we downloaded
    2. Normalizes units and values for consistent querying
    3. Periodizes cumulative (YTD) values into quarterly values
    4. Creates atomic fact cards: "MSFT reported $X.XB net income in Q3 FY2025"
    
Output Files:
    - normalized.jsonl: Structured rows with all metadata
    - fact_cards.jsonl: Human-readable sentences for RAG embedding
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "2.0.0"

# Directories
COMPANY_DIR = Path("xbrl_facts/company")
CACHE_DIR = Path(".cache_sec")
NORMALIZED_JSONL = Path("xbrl_facts/normalized.jsonl")
FACT_CARDS_JSONL = Path("xbrl_facts/fact_cards.jsonl")
PARQUET_PATH = Path("xbrl_facts/normalized.parquet")
BASES_DEFAULT = "10-K,10-Q"

# SEC ticker map
TICKERS_MAP_URL = "https://www.sec.gov/files/company_tickers.json"

# Canonical concept mapping (display names)
CANONICAL_CONCEPTS = {
    # Revenue concepts
    "Revenues": "Revenue",
    "SalesRevenueNet": "Revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "Revenue",
    "RevenueFromContractWithCustomerIncludingAssessedTax": "Revenue",
    "RevenueFromContractWithCustomer": "Revenue",
    "CostOfRevenue": "Cost Of Revenue",
    "CostOfGoodsAndServicesSold": "Cost Of Revenue",
    "SalesRevenueServicesNet": "Revenue",
    "OperatingRevenues": "Revenue",
    
    # Income & Profitability
    "GrossProfit": "Gross Profit",
    "OperatingIncomeLoss": "Operating Income",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": "Income Before Tax",
    "NetIncomeLoss": "Net Income",
    "NetIncomeLossAvailableToCommonStockholdersBasic": "Net Income",
    "ProfitLoss": "Net Income",
    "ComprehensiveIncomeNetOfTax": "Comprehensive Income",
    "IncomeTaxExpenseBenefit": "Income Tax Expense",
    
    # EPS
    "EarningsPerShareBasic": "Earnings Per Share Basic",
    "EarningsPerShareDiluted": "Earnings Per Share Diluted",
    "WeightedAverageNumberOfSharesOutstandingBasic": "Basic Shares Outstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding": "Diluted Shares Outstanding",
    "CommonStockSharesOutstanding": "Common Shares Outstanding",
    
    # Assets
    "Assets": "Total Assets",
    "AssetsCurrent": "Current Assets",
    "AssetsNoncurrent": "Noncurrent Assets",
    "CashAndCashEquivalentsAtCarryingValue": "Cash And Equivalents",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents": "Cash And Equivalents",
    "AccountsReceivableNetCurrent": "Accounts Receivable",
    "InventoryNet": "Inventory",
    "PropertyPlantAndEquipmentNet": "Property Plant And Equipment",
    "Goodwill": "Goodwill",
    "IntangibleAssetsNetExcludingGoodwill": "Intangible Assets",
    
    # Liabilities
    "Liabilities": "Total Liabilities",
    "LiabilitiesCurrent": "Current Liabilities",
    "LiabilitiesNoncurrent": "Noncurrent Liabilities",
    "AccountsPayableCurrent": "Accounts Payable",
    "DeferredRevenueCurrent": "Deferred Revenue Current",
    "DeferredRevenueNoncurrent": "Deferred Revenue Noncurrent",
    "LongTermDebt": "Long Term Debt",
    "LongTermDebtNoncurrent": "Long Term Debt Noncurrent",
    "LongTermDebtCurrent": "Long Term Debt Current",
    "ShortTermBorrowings": "Short Term Borrowings",
    
    # Equity
    "StockholdersEquity": "Stockholders' Equity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": "Stockholders' Equity",
    "RetainedEarningsAccumulatedDeficit": "Retained Earnings",
    "AccumulatedOtherComprehensiveIncomeLossNetOfTax": "Accumulated Other Comprehensive Income",
    "CommonStockValue": "Common Stock",
    "AdditionalPaidInCapital": "Additional Paid In Capital",
    
    # Cash Flow
    "NetCashProvidedByUsedInOperatingActivities": "Operating Cash Flow",
    "NetCashProvidedByUsedInInvestingActivities": "Investing Cash Flow",
    "NetCashProvidedByUsedInFinancingActivities": "Financing Cash Flow",
    "PaymentsToAcquirePropertyPlantAndEquipment": "Capital Expenditures",
    "Depreciation": "Depreciation",
    "DepreciationDepletionAndAmortization": "Depreciation And Amortization",
    "PaymentsToAcquireBusinessesNetOfCashAcquired": "Business Acquisitions",
    
    # Operating Expenses
    "OperatingExpenses": "Operating Expenses",
    "ResearchAndDevelopmentExpense": "Research And Development",
    "SellingGeneralAndAdministrativeExpense": "SG&A Expense",
    "InterestExpense": "Interest Expense",
    
    # Tax
    "CurrentIncomeTaxExpenseBenefit": "Current Tax Expense",
    "DeferredIncomeTaxExpenseBenefit": "Deferred Tax Expense",
    "EffectiveIncomeTaxRateContinuingOperations": "Effective Tax Rate",
    
    # Share-Based Compensation
    "ShareBasedCompensation": "Share Based Compensation",
    "AllocatedShareBasedCompensationExpense": "Share Based Compensation",
}

# Canonical label -> concept synonyms (ordered by preference)
CANONICAL_SYNONYMS: Dict[str, List[str]] = {
    # Revenue (try modern ASC 606 first, then legacy)
    "Revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomer",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueServicesNet",
        "OperatingRevenues",
    ],
    "Cost Of Revenue": [
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
    ],
    "Gross Profit": ["GrossProfit"],
    "Operating Income": ["OperatingIncomeLoss"],
    "Income Before Tax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"],
    "Net Income": [
        "NetIncomeLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "ProfitLoss",
    ],
    "Comprehensive Income": ["ComprehensiveIncomeNetOfTax"],
    
    # EPS
    "Earnings Per Share Basic": ["EarningsPerShareBasic"],
    "Earnings Per Share Diluted": ["EarningsPerShareDiluted"],
    "Basic Shares Outstanding": ["WeightedAverageNumberOfSharesOutstandingBasic"],
    "Diluted Shares Outstanding": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "Common Shares Outstanding": ["CommonStockSharesOutstanding"],
    
    # Assets
    "Total Assets": ["Assets"],
    "Current Assets": ["AssetsCurrent"],
    "Noncurrent Assets": ["AssetsNoncurrent"],
    "Cash And Equivalents": [
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalentsAtCarryingValue",
    ],
    "Accounts Receivable": ["AccountsReceivableNetCurrent"],
    "Inventory": ["InventoryNet"],
    "Property Plant And Equipment": ["PropertyPlantAndEquipmentNet"],
    "Goodwill": ["Goodwill"],
    "Intangible Assets": ["IntangibleAssetsNetExcludingGoodwill"],
    
    # Liabilities
    "Total Liabilities": ["Liabilities"],
    "Current Liabilities": ["LiabilitiesCurrent"],
    "Noncurrent Liabilities": ["LiabilitiesNoncurrent"],
    "Accounts Payable": ["AccountsPayableCurrent"],
    "Deferred Revenue Current": ["DeferredRevenueCurrent"],
    "Deferred Revenue Noncurrent": ["DeferredRevenueNoncurrent"],
    "Long Term Debt": ["LongTermDebt"],
    "Long Term Debt Noncurrent": ["LongTermDebtNoncurrent"],
    "Long Term Debt Current": ["LongTermDebtCurrent"],
    "Short Term Borrowings": ["ShortTermBorrowings"],
    
    # Equity
    "Stockholders' Equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "Retained Earnings": ["RetainedEarningsAccumulatedDeficit"],
    "Accumulated Other Comprehensive Income": ["AccumulatedOtherComprehensiveIncomeLossNetOfTax"],
    "Common Stock": ["CommonStockValue"],
    "Additional Paid In Capital": ["AdditionalPaidInCapital"],
    
    # Cash Flow
    "Operating Cash Flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "Investing Cash Flow": ["NetCashProvidedByUsedInInvestingActivities"],
    "Financing Cash Flow": ["NetCashProvidedByUsedInFinancingActivities"],
    "Capital Expenditures": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "Depreciation": ["Depreciation"],
    "Depreciation And Amortization": ["DepreciationDepletionAndAmortization"],
    "Business Acquisitions": ["PaymentsToAcquireBusinessesNetOfCashAcquired"],
    
    # Operating Expenses
    "Operating Expenses": ["OperatingExpenses"],
    "Research And Development": ["ResearchAndDevelopmentExpense"],
    "SG&A Expense": ["SellingGeneralAndAdministrativeExpense"],
    "Interest Expense": ["InterestExpense"],
    
    # Tax
    "Income Tax Expense": ["IncomeTaxExpenseBenefit"],
    "Current Tax Expense": ["CurrentIncomeTaxExpenseBenefit"],
    "Deferred Tax Expense": ["DeferredIncomeTaxExpenseBenefit"],
    "Effective Tax Rate": ["EffectiveIncomeTaxRateContinuingOperations"],
    
    # Share-Based Compensation
    "Share Based Compensation": [
        "ShareBasedCompensation",
        "AllocatedShareBasedCompensationExpense",
    ],
}

# Acceptable units by canonical label
UNITS_ALLOW: Dict[str, List[str]] = {
    # Monetary (USD in millions/billions)
    "Revenue": ["USD"],
    "Cost Of Revenue": ["USD"],
    "Gross Profit": ["USD"],
    "Operating Income": ["USD"],
    "Income Before Tax": ["USD"],
    "Net Income": ["USD"],
    "Comprehensive Income": ["USD"],
    "Total Assets": ["USD"],
    "Current Assets": ["USD"],
    "Noncurrent Assets": ["USD"],
    "Cash And Equivalents": ["USD"],
    "Accounts Receivable": ["USD"],
    "Inventory": ["USD"],
    "Property Plant And Equipment": ["USD"],
    "Goodwill": ["USD"],
    "Intangible Assets": ["USD"],
    "Total Liabilities": ["USD"],
    "Current Liabilities": ["USD"],
    "Noncurrent Liabilities": ["USD"],
    "Accounts Payable": ["USD"],
    "Deferred Revenue Current": ["USD"],
    "Deferred Revenue Noncurrent": ["USD"],
    "Long Term Debt": ["USD"],
    "Long Term Debt Noncurrent": ["USD"],
    "Long Term Debt Current": ["USD"],
    "Short Term Borrowings": ["USD"],
    "Stockholders' Equity": ["USD"],
    "Retained Earnings": ["USD"],
    "Accumulated Other Comprehensive Income": ["USD"],
    "Common Stock": ["USD"],
    "Additional Paid In Capital": ["USD"],
    "Operating Cash Flow": ["USD"],
    "Investing Cash Flow": ["USD"],
    "Financing Cash Flow": ["USD"],
    "Capital Expenditures": ["USD"],
    "Depreciation": ["USD"],
    "Depreciation And Amortization": ["USD"],
    "Business Acquisitions": ["USD"],
    "Operating Expenses": ["USD"],
    "Research And Development": ["USD"],
    "SG&A Expense": ["USD"],
    "Interest Expense": ["USD"],
    "Income Tax Expense": ["USD"],
    "Current Tax Expense": ["USD"],
    "Deferred Tax Expense": ["USD"],
    "Share Based Compensation": ["USD"],
    
    # EPS (per share)
    "Earnings Per Share Basic": ["USD/shares", "USD / shares", "USD per share", "USD/share"],
    "Earnings Per Share Diluted": ["USD/shares", "USD / shares", "USD per share", "USD/share"],
    
    # Shares (count)
    "Basic Shares Outstanding": ["shares"],
    "Diluted Shares Outstanding": ["shares"],
    "Common Shares Outstanding": ["shares"],
    
    # Percentages
    "Effective Tax Rate": ["pure"],  # pure numbers (0.21 = 21%)
}


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class NormalizationStats:
    """Statistics for the normalization operation."""
    total_filings_found: int = 0
    filings_processed: int = 0
    filings_skipped: int = 0
    filings_failed: int = 0
    total_rows: int = 0
    total_cards: int = 0
    rows_by_ticker: Dict[str, int] = field(default_factory=dict)
    rows_by_form: Dict[str, int] = field(default_factory=dict)
    concepts_found: Dict[str, int] = field(default_factory=dict)
    ytd_periodized: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class Candidate:
    """Candidate fact for selection."""
    val: float
    unit: str
    fy: Optional[int]
    fp: Optional[str]
    start: Optional[str]
    end: Optional[str]
    filed: Optional[str]
    accn: Optional[str]
    form_from_fact: Optional[str]
    dim: Any
    duration_days: Optional[int]
    is_consolidated: bool
    score: float = 0.0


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
# TICKER TO CIK MAPPING
# =============================================================================

def pad_cik(cik: int | str) -> str:
    """Pad CIK to 10 digits."""
    return str(cik).strip().zfill(10)


def load_ticker_map() -> Dict[str, str]:
    """
    Load ticker to CIK mapping from cache.
    
    Returns:
        Dictionary mapping ticker to padded CIK
    """
    cache_file = CACHE_DIR / "company_tickers.json"
    
    if not cache_file.exists():
        logging.error(f"Ticker map not found: {cache_file}")
        logging.error("Please run S6TableDownloader.py first to download the ticker map")
        return {}
    
    logging.debug("Loading ticker map from cache")
    with open(cache_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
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
# UTILITIES
# =============================================================================

def human_format(num: Optional[float], canonical: Optional[str] = None) -> str:
    """
    Human-friendly formatter that respects metric type.
    
    Args:
        num: Number to format
        canonical: Canonical concept name (for type detection)
        
    Returns:
        Formatted string (e.g., "$123.4B", "$9.68", "7.5B")
    """
    if num is None:
        return "N/A"
    n = float(num)

    # EPS
    if canonical in ("Earnings Per Share Basic", "Earnings Per Share Diluted"):
        return f"${n:.2f}"

    # Shares (no dollar sign)
    if canonical in ("Diluted Shares Outstanding", "Common Shares Outstanding"):
        s = abs(n)
        if s >= 1e12:
            return f"{n/1e12:.1f}T"
        if s >= 1e9:
            return f"{n/1e9:.1f}B"
        if s >= 1e6:
            return f"{n/1e6:.1f}M"
        if s >= 1e3:
            return f"{n/1e3:.1f}K"
        return f"{n:.0f}"

    # Monetary (default) with dollar sign
    s = abs(n)
    if s >= 1e12:
        return f"${n/1e12:.1f}T"
    if s >= 1e9:
        return f"${n/1e9:.1f}B"
    if s >= 1e6:
        return f"${n/1e6:.1f}M"
    if s >= 1e3:
        return f"${n/1e3:.1f}K"
    return f"${n:.0f}"


def fiscal_period_label(
    start: Optional[str],
    end: Optional[str],
    fp: Optional[str],
    fy: Optional[int]
) -> str:
    """
    Generate fiscal period label.
    
    Args:
        start: Start date
        end: End date
        fp: Fiscal period (Q1, Q2, Q3, Q4, FY)
        fy: Fiscal year
        
    Returns:
        Label like "Q3 FY2025" or "FY2024"
    """
    if fp and fy:
        up = str(fp).upper()
        if up == "FY":
            return f"FY{fy}"
        if up in {"Q1", "Q2", "Q3", "Q4"}:
            return f"{up} FY{fy}"
    
    if not end:
        return "period"
    
    try:
        ed = datetime.strptime(end, "%Y-%m-%d")
    except Exception:
        return f"period ending {end}"
    
    if start:
        try:
            sd = datetime.strptime(start, "%Y-%m-%d")
            if (ed - sd).days > 300:
                return f"FY{ed.year}"
        except Exception:
            pass
    
    q = ((ed.month - 1) // 3) + 1
    return f"Q{q} {ed.year}"


def _norm_unit(u: str) -> str:
    """Normalize unit string."""
    return u.strip().lower().replace(" ", "")


def _allowed_unit(canonical: str, unit: str) -> bool:
    """Check if unit is allowed for concept."""
    nu = _norm_unit(unit)
    for allowed in UNITS_ALLOW.get(canonical, []):
        if _norm_unit(allowed) == nu:
            return True
    if canonical.startswith("Earnings Per Share") and nu in ("usd/share", "usdpershare"):
        return True
    return False


def _days(a: str, b: str) -> int:
    """Calculate days between two dates."""
    try:
        da = datetime.strptime(a, "%Y-%m-%d")
        db = datetime.strptime(b, "%Y-%m-%d")
        return abs((da - db).days)
    except Exception:
        return 10**6


def _best_precision(decimals: Any) -> float:
    """Extract best precision from decimals field."""
    try:
        return abs(float(decimals))
    except Exception:
        return 999.0


# =============================================================================
# FILE DISCOVERY
# =============================================================================

def parse_companyfacts(path: Path) -> Optional[dict]:
    """
    Load CompanyFacts JSON file.
    
    Args:
        path: Path to JSON file
        
    Returns:
        CompanyFacts dict or None if failed
    """
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Failed to parse {path}: {e}")
        return None


def find_local_filings(
    bases: List[str],
    tickers: Optional[List[str]] = None
) -> List[Tuple[str, str, str, str]]:
    """
    Find all filing directories.
    
    Args:
        bases: List of base directories (e.g., ["10-K", "10-Q"])
        tickers: Optional list of tickers to filter
        
    Returns:
        List of tuples: (form, ticker, accession, folder_date)
    """
    out: List[Tuple[str, str, str, str]] = []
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
                folder_list = sorted(os.listdir(tdir))
            except Exception as e:
                logging.warning(f"Could not list ticker directory {tdir}: {e}")
                continue
            
            for folder in folder_list:
                if "_" not in folder:
                    continue
                accession, folder_date = folder.split("_", 1)
                out.append((root.name, t, accession, folder_date))
    
    return out


# =============================================================================
# FACT SELECTION
# =============================================================================

def select_best_fact(
    candidates: List[Candidate],
    period_end: str,
    fuzz_days: int
) -> Optional[Candidate]:
    """
    Select best fact from candidates using scoring system.
    
    Args:
        candidates: List of candidate facts
        period_end: Expected period end date
        fuzz_days: Allowed days deviation from period_end
        
    Returns:
        Selected candidate or None
    """
    if not candidates:
        return None
    
    # Score each candidate
    for cand in candidates:
        score = 0.0
        
        # Exact end date match
        if cand.end == period_end:
            score += 100.0
        elif cand.end:
            days_off = _days(cand.end, period_end)
            if days_off <= fuzz_days:
                score += (50.0 - days_off)
        
        # Consolidated
        if cand.is_consolidated:
            score += 20.0
        
        # Has fiscal period info
        if cand.fp:
            score += 10.0
        
        # Prefer shorter durations (more specific)
        if cand.duration_days is not None:
            if cand.duration_days <= 100:
                score += 15.0
            elif cand.duration_days <= 200:
                score += 5.0
        
        cand.score = score
    
    # Sort by score descending, then by end date descending (most recent first)
    # This ensures when scores are tied, we pick the most recent fiscal year
    candidates.sort(key=lambda c: (c.score, c.end if c.end else ""), reverse=True)
    
    best = candidates[0]
    if best.score <= 0:
        return None
    
    return best


# =============================================================================
# NORMALIZATION
# =============================================================================

def build_normalized_rows(
    bases: List[str],
    tickers: Optional[List[str]],
    ticker_map: Dict[str, str],
    fuzz_days: int = 5,
    min_concepts: int = 1,
    preview: int = 0,
    stats: Optional[NormalizationStats] = None
) -> List[dict]:
    """
    Build normalized rows from CompanyFacts files.
    
    Args:
        bases: List of base directories
        tickers: Optional ticker filter
        ticker_map: Ticker to CIK mapping
        fuzz_days: Allowed date deviation
        min_concepts: Minimum concepts required per filing
        preview: Show first N filings details
        stats: Statistics tracker
        
    Returns:
        List of normalized row dicts
    """
    if stats is None:
        stats = NormalizationStats()
    
    # Find filings
    filings = find_local_filings(bases, tickers)
    stats.total_filings_found = len(filings)
    
    if not filings:
        logging.warning("No filings found")
        return []
    
    logging.info(f"Found {len(filings)} filings to process")
    
    rows: List[dict] = []
    
    for i, (form, ticker, accession, folder_date) in enumerate(filings, 1):
        try:
            # Get CIK for this ticker
            cik_pad = ticker_map.get(ticker.upper())
            if not cik_pad:
                logging.warning(f"{ticker}: No CIK found in ticker map")
                stats.filings_skipped += 1
                continue
            
            # Load CompanyFacts using CIK-based filename
            cf_path = COMPANY_DIR / f"CIK{cik_pad}.json"
            cf = parse_companyfacts(cf_path)
            if not cf:
                logging.warning(f"{ticker}: CompanyFacts not found at {cf_path}")
                stats.filings_skipped += 1
                continue
            
            # Infer period end from folder date
            period_end = folder_date
            period_end_source = "folder_date"
            
            logging.debug(f"Processing {form}/{ticker}/{accession}: period_end={period_end}")
            
            # Process each canonical concept
            per_filing: List[dict] = []
            
            for canonical, concept_list in CANONICAL_SYNONYMS.items():
                best_candidate = None
                
                # Try each concept synonym in order
                for concept in concept_list:
                    # Look in us-gaap namespace
                    facts_data = cf.get("facts", {}).get("us-gaap", {}).get(concept, {})
                    if not facts_data:
                        continue
                    
                    units = facts_data.get("units", {})
                    candidates: List[Candidate] = []
                    
                    for unit_name, rows_list in units.items():
                        # Check if unit is allowed
                        if not _allowed_unit(canonical, unit_name):
                            continue
                        
                        for row in rows_list:
                            # Filter by accession
                            if row.get("accn") != accession:
                                continue
                            
                            # Extract metadata
                            val = row.get("val")
                            if val is None:
                                continue
                            
                            start = row.get("start")
                            end = row.get("end")
                            
                            # Calculate duration
                            duration_days = None
                            if start and end:
                                duration_days = _days(start, end)
                            
                            # Check for consolidated
                            dim = row.get("dim")
                            is_consolidated = (dim is None or dim == {})
                            
                            candidates.append(Candidate(
                                val=float(val),
                                unit=unit_name,
                                fy=row.get("fy"),
                                fp=row.get("fp"),
                                start=start,
                                end=end,
                                filed=row.get("filed"),
                                accn=row.get("accn"),
                                form_from_fact=row.get("form"),
                                dim=dim,
                                duration_days=duration_days,
                                is_consolidated=is_consolidated,
                            ))
                    
                    # Select best candidate
                    if candidates:
                        sel = select_best_fact(candidates, period_end, fuzz_days)
                        if sel:
                            best_candidate = (concept, sel)
                            break  # Found a match, stop trying synonyms
                
                # Add selected fact to results
                if best_candidate:
                    concept, sel = best_candidate
                    
                    is_instant = (sel.start is None or sel.start == sel.end)
                    label = fiscal_period_label(sel.start, sel.end, sel.fp, sel.fy)
                    
                    row_dict = {
                        "ticker": ticker,
                        "form": form,
                        "accession": accession,
                        "filed_date": folder_date,
                        "period_end": period_end,
                        "period_end_source": period_end_source,
                        "concept": concept,
                        "canonical": canonical,
                        "value": sel.val,
                        "unit": sel.unit,
                        "fy": sel.fy,
                        "fp": sel.fp,
                        "start": sel.start,
                        "end": sel.end,
                        "duration_days": sel.duration_days,
                        "period_label": label,
                        "is_instant": is_instant,
                        "accn_from_fact": sel.accn,
                        "form_from_fact": sel.form_from_fact,
                        "filed_date_from_fact": sel.filed,
                        "dim_json": sel.dim if sel.dim else None,
                        "is_consolidated": sel.is_consolidated,
                        "is_fuzzy_match": bool(sel.end != period_end),
                        "source": "sec_companyfacts",
                    }
                    
                    per_filing.append(row_dict)
                    
                    # Track concept usage
                    if canonical not in stats.concepts_found:
                        stats.concepts_found[canonical] = 0
                    stats.concepts_found[canonical] += 1
            
            # Only keep filing if it has enough concepts
            if len(per_filing) >= min_concepts:
                rows.extend(per_filing)
                stats.filings_processed += 1
                
                # Update stats
                if ticker not in stats.rows_by_ticker:
                    stats.rows_by_ticker[ticker] = 0
                stats.rows_by_ticker[ticker] += len(per_filing)
                
                if form not in stats.rows_by_form:
                    stats.rows_by_form[form] = 0
                stats.rows_by_form[form] += len(per_filing)
                
                if preview and i <= preview:
                    concepts = sorted({r["canonical"] for r in per_filing})
                    logging.info(
                        f"{form}/{ticker}/{accession}: {len(per_filing)} concepts "
                        f"({', '.join(concepts)})"
                    )
            else:
                stats.filings_skipped += 1
                logging.debug(
                    f"Skipped {form}/{ticker}/{accession}: "
                    f"only {len(per_filing)} concepts (need {min_concepts})"
                )
        
        except Exception as e:
            error_msg = f"{form}/{ticker}/{accession}: {e}"
            stats.errors.append(error_msg)
            stats.filings_failed += 1
            logging.error(f"Failed to process filing: {e}")
    
    stats.total_rows = len(rows)
    return rows


# =============================================================================
# PERIODIZATION (YTD TO QUARTERLY)
# =============================================================================

def _looks_ytd(row: dict) -> bool:
    """
    Heuristic: Check if row looks like YTD cumulative data.
    
    Args:
        row: Normalized row dict
        
    Returns:
        True if likely YTD
    """
    if row["form"].upper() != "10-Q":
        return False
    if row.get("is_instant"):
        return False
    dur = row.get("duration_days")
    return bool(dur and dur > 150)


def periodize_rows(rows: List[dict], stats: Optional[NormalizationStats] = None) -> List[dict]:
    """
    Periodize YTD cumulative values into quarterly values.
    
    For 10-Q filings, identifies YTD facts and differences them to get
    single-quarter values.
    
    Args:
        rows: List of normalized rows
        stats: Statistics tracker
        
    Returns:
        Rows with periodization fields added
    """
    if stats is None:
        stats = NormalizationStats()
    
    # Group rows by (ticker, canonical, unit, fy)
    buckets: Dict[Tuple[str, str, str, Optional[int]], List[dict]] = defaultdict(list)
    for r in rows:
        key = (r["ticker"], r["canonical"], r["unit"], r.get("fy"))
        buckets[key].append(r)
    
    for key, lst in buckets.items():
        # Sort by end date
        lst.sort(key=lambda r: (r.get("end") or r.get("period_end")))
        
        # Mark likely YTD rows
        ytd_flags = [_looks_ytd(r) for r in lst]
        
        # If no YTD detected, set value_period = value
        if not any(ytd_flags):
            for r in lst:
                r["value_cumulative"] = None
                r["value_period"] = r["value"]
                r["is_cumulative_guess"] = False
                r["value_source"] = "period"
            continue
        
        # Difference YTD values within same FY
        prev_cum = None
        for idx, r in enumerate(lst):
            val = r["value"]
            if ytd_flags[idx]:
                # Cumulative YTD
                r["is_cumulative_guess"] = True
                r["value_cumulative"] = val
                if prev_cum is None:
                    # First quarter: period == cumulative
                    r["value_period"] = val
                    r["value_source"] = "cumulative->period"
                    prev_cum = val
                else:
                    # Difference from previous quarter
                    r["value_period"] = val - prev_cum
                    r["value_source"] = "cumulative->period"
                    prev_cum = val
                    stats.ytd_periodized += 1
            else:
                # Quarter-only value
                r["is_cumulative_guess"] = False
                r["value_cumulative"] = None
                r["value_period"] = val
                r["value_source"] = "period"
    
    return rows


# =============================================================================
# FACT CARDS
# =============================================================================

def _instant_phrase(start: Optional[str], end: Optional[str]) -> str:
    """Generate instant vs duration phrase."""
    if (not start) or (start == end):
        return f"as of {end or '?'}"
    return f"period {start}→{end}"


def card_text(row: dict) -> str:
    """
    Generate human-readable fact card text.
    
    Args:
        row: Normalized row dict
        
    Returns:
        Fact card sentence
    """
    canon = row["canonical"]
    unit = row["unit"]
    
    # Prefer periodized single-quarter value
    val = row.get("value_period", row.get("value"))
    text_val = human_format(val, canonical=canon)
    
    # Period end and label
    period_end = row.get("end") or row.get("period_end")
    label = fiscal_period_label(row.get("start"), period_end, row.get("fp"), row.get("fy"))
    
    # Date information
    filed_date = row.get("filed_date")
    date_bits = [f"period end {period_end}"]
    if filed_date and filed_date != period_end:
        date_bits.append(f"filed {filed_date}")
    dates_str = " • ".join(date_bits)
    
    tail = _instant_phrase(row.get("start"), period_end)
    
    return (
        f"{row['ticker']} • {row['form']} • {label} • {canon} ({unit}): "
        f"{text_val} • {dates_str} • {tail}."
    )


def rows_to_cards(rows: List[dict]) -> List[dict]:
    """
    Convert normalized rows to fact cards.
    
    Args:
        rows: List of normalized rows
        
    Returns:
        List of fact card dicts
    """
    cards: List[dict] = []
    
    for r in rows:
        # Only consolidated facts
        if not r.get("is_consolidated", True):
            continue
        
        txt = card_text(r)
        
        meta_keys = [
            "ticker", "form", "accession",
            "filed_date", "period_end", "period_end_source",
            "concept", "canonical", "unit", "fy", "fp",
            "start", "end", "duration_days", "period_label", "is_instant",
            "accn_from_fact", "form_from_fact", "filed_date_from_fact",
            "is_fuzzy_match", "is_consolidated", "source",
            "value", "value_cumulative", "value_period", "value_source", "is_cumulative_guess"
        ]
        
        cards.append({
            "text": txt,
            "meta": {k: r.get(k) for k in meta_keys},
        })
    
    return cards


# =============================================================================
# OUTPUT
# =============================================================================

def write_jsonl(path: Path, records: List[dict]):
    """Write records to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")
    logging.debug(f"Wrote {len(records)} records to {path}")


def try_write_parquet(path: Path, rows: List[dict]):
    """
    Attempt to write Parquet file if libraries available.
    
    Args:
        path: Output path
        rows: List of row dicts
    """
    try:
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq
        
        df = pd.DataFrame(rows)
        table = pa.Table.from_pandas(df, preserve_index=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        logging.info(f"Wrote Parquet: {path} ({len(rows)} rows)")
    except ImportError:
        logging.debug("Parquet export skipped (pandas/pyarrow not available)")
    except Exception as e:
        logging.warning(f"Parquet export failed: {e}")


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: NormalizationStats, duration: float):
    """
    Print summary statistics.
    
    Args:
        stats: NormalizationStats with operation results
        duration: Time taken in seconds
    """
    print("\n" + "=" * 70)
    print("NORMALIZATION SUMMARY")
    print("=" * 70)
    print(f"Duration:          {duration:.1f} seconds")
    print(f"Filings found:     {stats.total_filings_found}")
    print(f"")
    print(f"Processed:         {stats.filings_processed}")
    print(f"Skipped:           {stats.filings_skipped}")
    print(f"Failed:            {stats.filings_failed}")
    print(f"")
    print(f"Normalized rows:   {stats.total_rows:,}")
    print(f"Fact cards:        {stats.total_cards:,}")
    print(f"YTD periodized:    {stats.ytd_periodized}")
    
    if stats.concepts_found:
        print(f"\nConcepts extracted:")
        for concept in sorted(stats.concepts_found.keys()):
            count = stats.concepts_found[concept]
            print(f"   {concept}: {count}")
    
    if stats.rows_by_ticker:
        print(f"\nRows by ticker:")
        for ticker in sorted(stats.rows_by_ticker.keys()):
            count = stats.rows_by_ticker[ticker]
            print(f"   {ticker}: {count:,}")
    
    if stats.rows_by_form:
        print(f"\nRows by form type:")
        for form in sorted(stats.rows_by_form.keys()):
            count = stats.rows_by_form[form]
            print(f"   {form}: {count:,}")
    
    if stats.errors:
        print(f"\nErrors ({len(stats.errors)}):")
        for err in stats.errors[:5]:
            print(f"   • {err}")
        if len(stats.errors) > 5:
            print(f"   ... and {len(stats.errors) - 5} more")
    
    print(f"\nOutput:")
    print(f"   Rows: {NORMALIZED_JSONL}")
    print(f"   Cards: {FACT_CARDS_JSONL}")
    print("=" * 70)


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(
        description="Normalize XBRL facts to rows and fact cards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Normalize all filings
  python S7NormFacts.py
  
  # Preview first 5 filings with detailed output
  python S7NormFacts.py --preview 5
  
  # Verbose mode with DEBUG logging
  python S7NormFacts.py --verbose
  
  # Process specific tickers only
  python S7NormFacts.py --tickers AAPL,MSFT
  
  # Write Parquet file (requires pandas/pyarrow)
  python S7NormFacts.py --write-parquet

Output:
  normalized.jsonl - Structured rows with all metadata
  fact_cards.jsonl - Human-readable sentences for RAG
  
  Each fact card is an atomic sentence like:
  "MSFT • 10-Q • Q3 FY2025 • Net Income (USD): $24.7B • 
   period end 2025-03-31 • filed 2025-04-30 • period 2025-01-01→2025-03-31."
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
        "--fuzz-days",
        type=int,
        default=5,
        help="Allowed ± days from period_end (default: 5)"
    )
    p.add_argument(
        "--min-concepts",
        type=int,
        default=1,
        help="Min concepts required to keep a filing (default: 1)"
    )
    
    # Output options
    p.add_argument(
        "--write-parquet",
        action="store_true",
        help="Also write normalized.parquet (requires pandas/pyarrow)"
    )
    
    # Debugging
    p.add_argument(
        "--preview",
        type=int,
        default=0,
        help="Print first N filings' details (default: 0)"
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
        version=f"XBRL Facts Normalizer v{VERSION}"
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
    
    logging.info(f"XBRL Facts Normalizer v{VERSION}")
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
    
    # Load ticker-to-CIK mapping
    ticker_map = load_ticker_map()
    if not ticker_map:
        logging.error("Failed to load ticker map")
        logging.error("Please run S6TableDownloader.py first")
        sys.exit(1)
    
    # Initialize stats
    stats = NormalizationStats()
    
    # Build normalized rows
    try:
        rows = build_normalized_rows(
            bases=bases,
            tickers=tickers,
            ticker_map=ticker_map,
            fuzz_days=args.fuzz_days,
            min_concepts=args.min_concepts,
            preview=args.preview,
            stats=stats
        )
    except Exception as e:
        logging.error(f"Fatal error during normalization: {e}")
        sys.exit(1)
    
    # Periodize YTD values
    rows = periodize_rows(rows, stats)
    
    # Create fact cards
    cards = rows_to_cards(rows)
    stats.total_cards = len(cards)
    
    # Write outputs
    write_jsonl(NORMALIZED_JSONL, rows)
    write_jsonl(FACT_CARDS_JSONL, cards)
    
    # Optional Parquet output
    if args.write_parquet:
        try_write_parquet(PARQUET_PATH, rows)
    
    # Print summary
    duration = time.time() - start_time
    print_summary(stats, duration)
    
    # Exit with error code if any failures
    if stats.filings_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()