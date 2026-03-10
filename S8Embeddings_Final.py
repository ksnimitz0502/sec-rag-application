#!/usr/bin/env python3
"""
Vector Embeddings Generator - Step 8 of SEC RAG Pipeline
==========================================================

Creates vector embeddings for narrative chunks and financial fact cards using
SentenceTransformers. Outputs compressed NPZ files for efficient vector search.

Author: Kyle
GitHub: [https://github.com/ksnimitz0502/sec-rag-application]
Part of: SEC RAG Application Portfolio Project

Usage:
    python S8Embeddings.py
    python S8Embeddings.py --embed both --overwrite
    python S8Embeddings.py --demo facts --query "Microsoft net income"
    python S8Embeddings.py --help

Features:
    - Embeds narrative chunks (from Step 5) and fact cards (from Step 7)
    - Uses SentenceTransformers with BAAI/bge-base-en-v1.5 (768-dim)
    - L2-normalizes embeddings for efficient cosine similarity
    - Saves compressed NPZ files with metadata JSONL
    - Includes sanity checks for data quality
    - Built-in demo search functionality
    - Comprehensive error handling and statistics

Why Embeddings:
    Vector embeddings enable semantic search:
    - "Microsoft's AI strategy" retrieves relevant narrative chunks
    - "Q3 revenue" retrieves financial fact cards
    - Cosine similarity finds semantically similar content
    - Enables hybrid search (narrative + structured facts)

Model Choice:
    BAAI/bge-base-en-v1.5 is optimized for:
    - General-purpose retrieval tasks
    - 768-dimensional embeddings (good balance)
    - Strong performance on MTEB benchmark
    - Fast CPU inference (~200 texts/sec)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# =============================================================================
# CONFIGURATION
# =============================================================================

VERSION = "1.0.0"

# Default paths
NARRATIVE_DEFAULT = "chunked-filings/chunks.jsonl"
FACTS_DEFAULT = "xbrl_facts/fact_cards.jsonl"
OUTDIR_DEFAULT = "index"
MODEL_DEFAULT = "BAAI/bge-base-en-v1.5"


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class EmbeddingStats:
    """Statistics for the embedding operation."""
    narrative_texts: int = 0
    narrative_embedded: int = 0
    narrative_skipped: int = 0
    facts_texts: int = 0
    facts_embedded: int = 0
    facts_skipped: int = 0
    total_duration: float = 0.0
    narrative_duration: float = 0.0
    facts_duration: float = 0.0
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
# IO UTILITIES
# =============================================================================

def read_jsonl(path: Path) -> Iterable[Dict]:
    """
    Read JSONL file line by line.
    
    Args:
        path: Path to JSONL file
        
    Yields:
        Parsed JSON dicts
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                logging.warning(f"Skipped malformed JSON line: {e}")
                continue


def write_jsonl(path: Path, rows: List[Dict]):
    """
    Write list of dicts to JSONL file.
    
    Args:
        path: Output path
        rows: List of dicts to write
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")
    logging.debug(f"Wrote {len(rows)} records to {path}")


def save_npz(path: Path, embeddings: np.ndarray, ids: List[str]):
    """
    Save embeddings and IDs to compressed NPZ file.
    
    Args:
        path: Output path
        embeddings: Embedding matrix (N, D)
        ids: List of N ID strings
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=embeddings.astype(np.float32),
        ids=np.array(ids)
    )
    logging.debug(f"Wrote embeddings to {path}: shape={embeddings.shape}")


def load_npz(path: Path) -> Tuple[np.ndarray, List[str]]:
    """
    Load embeddings and IDs from NPZ file.
    
    Args:
        path: NPZ file path
        
    Returns:
        Tuple of (embeddings, ids)
    """
    data = np.load(path, allow_pickle=True)
    embs = data["embeddings"].astype(np.float32)
    ids = data["ids"].tolist()
    logging.debug(f"Loaded embeddings from {path}: shape={embs.shape}")
    return embs, ids


# =============================================================================
# EMBEDDING CORE
# =============================================================================

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    L2-normalize vectors.
    
    After normalization, cosine similarity becomes dot product.
    
    Args:
        x: Input matrix (N, D)
        eps: Small epsilon for numerical stability
        
    Returns:
        Normalized matrix (N, D)
    """
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def embed_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int = 32,
    normalize: bool = True,
    show_progress: bool = True
) -> np.ndarray:
    """
    Embed texts using SentenceTransformers model.
    
    Args:
        model: Loaded SentenceTransformer model
        texts: List of text strings
        batch_size: Batch size for encoding
        normalize: If True, L2-normalize embeddings
        show_progress: Show progress bar
        
    Returns:
        Embedding matrix (N, D)
    """
    logging.debug(f"Embedding {len(texts)} texts (batch_size={batch_size})")
    
    embs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
        normalize_embeddings=False,
    )
    
    if normalize:
        embs = l2_normalize(embs)
        logging.debug("Applied L2 normalization")
    
    return embs


# =============================================================================
# INDEX BUILDERS
# =============================================================================

def build_narrative_index(narr_path: Path) -> Tuple[List[str], List[Dict], List[str]]:
    """
    Build narrative index from chunks.jsonl.
    
    Args:
        narr_path: Path to chunks.jsonl
        
    Returns:
        Tuple of (texts, metas, ids)
    """
    logging.info(f"Loading narrative chunks from {narr_path}")
    
    texts: List[str] = []
    metas: List[Dict] = []
    ids: List[str] = []
    
    for rec in read_jsonl(narr_path):
        text = (rec.get("text") or "").strip()
        if not text:
            logging.debug("Skipped chunk with empty text")
            continue
        
        # Build stable ID
        rid = (
            f"{rec.get('form','')}/{rec.get('ticker','')}"
            f"/{rec.get('accession','')}:{rec.get('chunk_id','')}"
        )
        ids.append(rid)
        texts.append(text)
        
        # Build metadata
        m = {
            "ticker": rec.get("ticker"),
            "form": rec.get("form"),
            "accession": rec.get("accession"),
            "section": rec.get("section"),
            "page_start": rec.get("page_start"),
            "page_end": rec.get("page_end"),
            "chunk_id": rec.get("chunk_id"),
            "token_count": rec.get("token_count"),
            "text": text,
            "source_type": "narrative",
        }
        metas.append(m)
    
    logging.info(f"Loaded {len(texts)} narrative chunks")
    return texts, metas, ids


def build_facts_index(facts_path: Path) -> Tuple[List[str], List[Dict], List[str]]:
    """
    Build facts index from fact_cards.jsonl.
    
    Args:
        facts_path: Path to fact_cards.jsonl
        
    Returns:
        Tuple of (texts, metas, ids)
    """
    logging.info(f"Loading fact cards from {facts_path}")
    
    texts: List[str] = []
    metas: List[Dict] = []
    ids: List[str] = []
    
    for rec in read_jsonl(facts_path):
        text = (rec.get("text") or "").strip()
        if not text:
            logging.debug("Skipped fact card with empty text")
            continue
        
        meta = dict(rec.get("meta", {}))
        
        # Build stable ID using end date (or period_end as fallback)
        end_key = meta.get("end") or meta.get("period_end") or ""
        ticker = meta.get("ticker", "")
        accession = meta.get("accession", "")
        canonical = meta.get("canonical", "")
        
        rid = f"{ticker}/{accession}:{canonical}:{end_key}"
        ids.append(rid)
        texts.append(text)
        
        # Enrich metadata
        meta["period_end_used"] = end_key
        meta["text"] = text
        meta["source_type"] = "facts"
        metas.append(meta)
    
    logging.info(f"Loaded {len(texts)} fact cards")
    return texts, metas, ids


# =============================================================================
# SANITY CHECKS
# =============================================================================

def sanity_check(ids: List[str], metas: List[Dict], source_type: str):
    """
    Validate embeddings data quality.
    
    Args:
        ids: List of ID strings
        metas: List of metadata dicts
        source_type: "narrative" or "facts"
    """
    problems = []
    
    # Check length match
    if len(ids) != len(metas):
        problems.append(f"IDs length {len(ids)} != metas length {len(metas)}")
    
    # Check for duplicate IDs
    c = Counter(ids)
    dup = [k for k, ct in c.items() if ct > 1]
    if dup:
        problems.append(f"Duplicate IDs: {len(dup)} (sample: {dup[:3]})")
    
    # Check for empty/partial IDs
    empties = [i for i in ids if not i or i.endswith(":")]
    if empties:
        problems.append(f"Empty/partial IDs: {len(empties)} (sample: {empties[:3]})")
    
    # Check for short texts
    short_texts = sum(1 for m in metas if len((m.get("text") or "").strip()) < 20)
    if short_texts:
        problems.append(f"Texts shorter than 20 chars: {short_texts}")
    
    # Check for required keys
    key_checks = ["ticker", "accession", "source_type", "text"]
    missing_key_counts = {k: 0 for k in key_checks}
    for m in metas:
        for k in key_checks:
            if k not in m or m[k] is None:
                missing_key_counts[k] += 1
    
    missing_any = [f"{k} missing in {v}" for k, v in missing_key_counts.items() if v > 0]
    if missing_any:
        problems.append(" ; ".join(missing_any))
    
    # Report results
    if problems:
        logging.warning(f"Sanity check ({source_type}): " + " | ".join(problems))
    else:
        logging.info(f"Sanity check ({source_type}): OK (count={len(ids)})")


# =============================================================================
# DEMO SEARCH
# =============================================================================

def topk_search(
    model: SentenceTransformer,
    query: str,
    npz_path: Path,
    meta_path: Path,
    k: int = 5
) -> List[Dict]:
    """
    Perform top-k semantic search.
    
    Args:
        model: Loaded SentenceTransformer model
        query: Query string
        npz_path: Path to embeddings NPZ
        meta_path: Path to metadata JSONL
        k: Number of results
        
    Returns:
        List of result dicts with id, score, meta
    """
    logging.info(f"Loading index for search: {npz_path}")
    embs, ids = load_npz(npz_path)
    
    logging.info(f"Embedding query: '{query}'")
    q = embed_texts(model, [query], batch_size=1, normalize=True, show_progress=False)[0]
    
    # Compute cosine similarity (dot product on normalized vectors)
    sims = embs @ q
    top_idx = np.argsort(-sims)[:k]
    
    # Load metadata
    metas = list(read_jsonl(meta_path))
    
    results = []
    for i in top_idx:
        results.append({
            "id": ids[i],
            "score": float(sims[i]),
            "meta": metas[i],
        })
    
    return results


# =============================================================================
# PROCESSING
# =============================================================================

def process_narrative(
    model: SentenceTransformer,
    narr_path: Path,
    outdir: Path,
    batch_size: int,
    overwrite: bool,
    stats: EmbeddingStats
):
    """
    Process narrative chunks into embeddings.
    
    Args:
        model: SentenceTransformer model
        narr_path: Input chunks.jsonl path
        outdir: Output directory
        batch_size: Batch size for encoding
        overwrite: If True, overwrite existing files
        stats: Statistics tracker
    """
    narr_npz = outdir / "narrative_embeddings.npz"
    narr_meta = outdir / "narrative_meta.jsonl"
    
    if not overwrite and narr_npz.exists():
        logging.info(f"Skipping narrative (exists): {narr_npz}")
        logging.info("Use --overwrite to rebuild")
        return
    
    start_time = time.time()
    
    try:
        # Build index
        texts, metas, ids = build_narrative_index(narr_path)
        stats.narrative_texts = len(texts)
        
        if not texts:
            logging.warning("No narrative texts found")
            return
        
        # Embed
        logging.info(f"Embedding {len(texts)} narrative chunks...")
        embs = embed_texts(model, texts, batch_size=batch_size, normalize=True)
        stats.narrative_embedded = len(embs)
        
        # Sanity check
        sanity_check(ids, metas, "narrative")
        
        # Save
        save_npz(narr_npz, embs, ids)
        write_jsonl(narr_meta, metas)
        
        stats.narrative_duration = time.time() - start_time
        
        logging.info(
            f"Narrative complete: {narr_npz} | "
            f"shape={embs.shape} | {stats.narrative_duration:.1f}s"
        )
        
    except Exception as e:
        error_msg = f"Failed to process narrative: {e}"
        stats.errors.append(error_msg)
        logging.error(error_msg)
        raise


def process_facts(
    model: SentenceTransformer,
    facts_path: Path,
    outdir: Path,
    batch_size: int,
    overwrite: bool,
    stats: EmbeddingStats
):
    """
    Process fact cards into embeddings.
    
    Args:
        model: SentenceTransformer model
        facts_path: Input fact_cards.jsonl path
        outdir: Output directory
        batch_size: Batch size for encoding
        overwrite: If True, overwrite existing files
        stats: Statistics tracker
    """
    facts_npz = outdir / "facts_embeddings.npz"
    facts_meta = outdir / "facts_meta.jsonl"
    
    if not overwrite and facts_npz.exists():
        logging.info(f"Skipping facts (exists): {facts_npz}")
        logging.info("Use --overwrite to rebuild")
        return
    
    start_time = time.time()
    
    try:
        # Build index
        texts, metas, ids = build_facts_index(facts_path)
        stats.facts_texts = len(texts)
        
        if not texts:
            logging.warning("No fact cards found")
            return
        
        # Embed
        logging.info(f"Embedding {len(texts)} fact cards...")
        embs = embed_texts(model, texts, batch_size=batch_size, normalize=True)
        stats.facts_embedded = len(embs)
        
        # Sanity check
        sanity_check(ids, metas, "facts")
        
        # Extra check for trailing colons (missing dates)
        trailing_colon = sum(1 for i in ids if i.endswith(":"))
        if trailing_colon:
            logging.warning(
                f"Facts: {trailing_colon} IDs end with ':' "
                "(missing end/period_end in metadata)"
            )
        
        # Save
        save_npz(facts_npz, embs, ids)
        write_jsonl(facts_meta, metas)
        
        stats.facts_duration = time.time() - start_time
        
        logging.info(
            f"Facts complete: {facts_npz} | "
            f"shape={embs.shape} | {stats.facts_duration:.1f}s"
        )
        
    except Exception as e:
        error_msg = f"Failed to process facts: {e}"
        stats.errors.append(error_msg)
        logging.error(error_msg)
        raise


# =============================================================================
# SUMMARY DISPLAY
# =============================================================================

def print_summary(stats: EmbeddingStats):
    """
    Print summary statistics.
    
    Args:
        stats: EmbeddingStats with operation results
    """
    print("\n" + "=" * 70)
    print("EMBEDDING SUMMARY")
    print("=" * 70)
    print(f"Total duration:    {stats.total_duration:.1f} seconds")
    print()
    
    if stats.narrative_embedded > 0:
        print(f"Narrative chunks:")
        print(f"   Embedded:       {stats.narrative_embedded:,}")
        print(f"   Duration:       {stats.narrative_duration:.1f}s")
        rate = stats.narrative_embedded / stats.narrative_duration if stats.narrative_duration > 0 else 0
        print(f"   Rate:           {rate:.1f} texts/sec")
    
    if stats.facts_embedded > 0:
        print(f"\nFact cards:")
        print(f"   Embedded:       {stats.facts_embedded:,}")
        print(f"   Duration:       {stats.facts_duration:.1f}s")
        rate = stats.facts_embedded / stats.facts_duration if stats.facts_duration > 0 else 0
        print(f"   Rate:           {rate:.1f} texts/sec")
    
    total_embedded = stats.narrative_embedded + stats.facts_embedded
    if total_embedded > 0:
        print(f"\nTotal:")
        print(f"   Embeddings:     {total_embedded:,}")
        print(f"   Embedding dim:  768 (BGE-base)")
        print(f"   Normalization:  L2 (cosine = dot product)")
    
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
        description="Create vector embeddings for narrative chunks and fact cards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Embed both narrative and facts
  python S8Embeddings.py
  
  # Embed only narrative chunks
  python S8Embeddings.py --embed narrative
  
  # Overwrite existing embeddings
  python S8Embeddings.py --overwrite
  
  # Verbose mode with DEBUG logging
  python S8Embeddings.py --verbose
  
  # Demo search on facts index
  python S8Embeddings.py --demo facts --query "Microsoft net income Q3"
  
  # Demo search on narrative index
  python S8Embeddings.py --demo narrative --query "AI strategy cloud computing"

Output Files:
  index/narrative_embeddings.npz  - Narrative embeddings (N × 768)
  index/narrative_meta.jsonl      - Narrative metadata
  index/facts_embeddings.npz      - Facts embeddings (M × 768)
  index/facts_meta.jsonl          - Facts metadata

Model:
  BAAI/bge-base-en-v1.5
  - 768-dimensional embeddings
  - Optimized for retrieval tasks
  - L2-normalized for cosine similarity
        """
    )
    
    # Input options
    p.add_argument(
        "--narrative",
        type=str,
        default=NARRATIVE_DEFAULT,
        help=f"Path to narrative chunks.jsonl (default: {NARRATIVE_DEFAULT})"
    )
    p.add_argument(
        "--facts",
        type=str,
        default=FACTS_DEFAULT,
        help=f"Path to fact_cards.jsonl (default: {FACTS_DEFAULT})"
    )
    
    # Output options
    p.add_argument(
        "--outdir",
        type=str,
        default=OUTDIR_DEFAULT,
        help=f"Directory to write index files (default: {OUTDIR_DEFAULT})"
    )
    
    # Model options
    p.add_argument(
        "--model",
        type=str,
        default=MODEL_DEFAULT,
        help=f"SentenceTransformer model name (default: {MODEL_DEFAULT})"
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for encoding (default: 32)"
    )
    
    # Processing options
    p.add_argument(
        "--embed",
        choices=["both", "narrative", "facts"],
        default="both",
        help="What to embed (default: both)"
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing index files"
    )
    
    # Demo search
    p.add_argument(
        "--demo",
        choices=["narrative", "facts"],
        help="Run demo search against an index"
    )
    p.add_argument(
        "--query",
        type=str,
        default="",
        help="Query text for --demo"
    )
    p.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Number of results for --demo (default: 5)"
    )
    
    # Debugging
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG level) logging"
    )
    
    # Utility
    p.add_argument(
        "--version",
        action="version",
        version=f"Vector Embeddings Generator v{VERSION}"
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
    
    logging.info(f"Vector Embeddings Generator v{VERSION}")
    logging.info("=" * 70)
    
    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Output directory: {outdir}")
    
    # Initialize stats
    stats = EmbeddingStats()
    
    # Load model
    logging.info(f"Loading model: {args.model}")
    try:
        model = SentenceTransformer(args.model, device="cpu")
        logging.info(f"Model loaded: {args.model} (device=CPU)")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        sys.exit(1)
    
    # Process embeddings
    try:
        if args.embed in ("both", "narrative"):
            process_narrative(
                model=model,
                narr_path=Path(args.narrative),
                outdir=outdir,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
                stats=stats
            )
        
        if args.embed in ("both", "facts"):
            process_facts(
                model=model,
                facts_path=Path(args.facts),
                outdir=outdir,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
                stats=stats
            )
    
    except Exception as e:
        logging.error(f"Fatal error during embedding: {e}")
        sys.exit(1)
    
    # Demo search
    if args.demo:
        npz = outdir / (
            "facts_embeddings.npz" if args.demo == "facts"
            else "narrative_embeddings.npz"
        )
        meta = outdir / (
            "facts_meta.jsonl" if args.demo == "facts"
            else "narrative_meta.jsonl"
        )
        
        if not npz.exists() or not meta.exists():
            logging.error("Index not found for demo. Run embedding first.")
            sys.exit(1)
        
        if not args.query:
            logging.error("Please supply --query for demo search")
            sys.exit(1)
        
        logging.info(f"\n🔎 Demo search on {args.demo} index")
        logging.info(f"Query: '{args.query}'")
        
        results = topk_search(model, args.query, npz, meta, k=args.topk)
        
        print(f"\nTop {len(results)} results:")
        for i, r in enumerate(results, 1):
            meta_piece = r['meta'].get('canonical') or r['meta'].get('section')
            ticker = r['meta'].get('ticker', '?')
            print(
                f"{i}. score={r['score']:.3f} | "
                f"ticker={ticker} | "
                f"concept={meta_piece}"
            )
            if args.verbose:
                print(f"   id={r['id']}")
                print(f"   text={r['meta'].get('text', '')[:100]}...")
    
    # Print summary
    stats.total_duration = time.time() - start_time
    print_summary(stats)


if __name__ == "__main__":
    main()