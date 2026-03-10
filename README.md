# SEC Filing RAG System

A retrieval-augmented generation (RAG) system for querying SEC filings using natural language. Built to handle both narrative content and structured financial data across a portfolio of 20 large-cap companies and 21 tickers (GOOG & GOOGL both included).

## What It Does

This system lets you query SEC 10-K and 10-Q filings like this:

```
Query: "What was Apple's revenue in Q3 2025?"
Answer: AAPL — Revenue (Q3 FY2025): AAPL • 10-Q • Q3 FY2025 • Revenue (USD): $94.0B • period end 2025-06-28 • filed 2025-08-01....
        Source:[FACT] AAPL 10-Q — Revenue (Q3 FY2025) [cos: +0.713 | rerank: +2.432 (0.92)]

Query: "Compare ExxonMobil's and Tesla's environmental regulatory risks."
Answer: ExxonMobil’s financial and operating results are subject to a variety of risks inherent in the global oil, gas, and petrochemical businesses...
        Source: [NARR] XOM 10-K — ITEM1A (RISK FACTORS) ##### — ITEM 1A. RISK FACTORS (pages 1-1) [cos: +0.709 | rerank: +1.403 (0.80)]
        Demand for our products and services and our financial results may be impacted by the status of government and economic incentives...
        Source: [NARR] TSLA 10-Q — ITEM1A (RISK FACTORS) ##### — ITEM 1A. RISK FACTORS (pages 25-25) [cos: +0.709 | rerank: -2.902 (0.05)]
```

The system combines semantic search on narrative text with structured XBRL financial data to answer both qualitative questions (business strategy, risk factors) and quantitative questions (revenue, earnings, metrics).

## Portfolio Coverage

The system indexes filings for 20 companies across technology, healthcare, financial services, energy, and retail sectors:

**Technology**: AAPL, MSFT, NVDA, AMZN, META, AVGO, GOOG, GOOGL, TSLA, ORCL  
**Healthcare**: JNJ, LLY, ABBV  
**Financial**: BAC, BRK-B, PGR, V  
**Energy**: XOM  
**Industrial/Retail**: HWM, LOW, PEP

Each company includes the most recent 10-K (annual report) and up to three recent 10-Q (quarterly reports).

## Architecture

The pipeline consists of nine sequential stages that transform raw SEC filings into a searchable knowledge base:

### Data Acquisition (Stages 1-2)

**S1: Filing Downloader**  
Downloads 10-K and 10-Q filings from SEC EDGAR using the datamule library. Extracts specific sections (Business, MD&A, Risk Factors, Financial Statements, etc.) and stores them as separate text files with metadata.

**S2: Filing Merger**  
Combines extracted sections from each filing into a single merged document per filing, preserving section boundaries and metadata for downstream processing.

### Text Processing (Stages 3-5)

**S3: Page Break Normalization**  
Detects and standardizes page breaks across different filing formats (HTML, XBRL iHTML). Adds markers like `[##### PAGE 1]` to enable page-level source attribution in query responses.

**S4: Content Cleaner**  
Removes boilerplate (headers, footers, navigation, broken tabular data), fixes encoding issues, and normalizes whitespace. Preserves section markers and page numbers for retrieval.

**S5: Document Chunker**  
Splits cleaned documents into 400-token chunks using a paragraph-first strategy with sentence-aware overlap. Chunks respect section boundaries and track page ranges for citation purposes.

### Financial Data Integration (Stages 6-7)

**S6: XBRL Data Downloader**  
Fetches structured financial data from SEC's CompanyFacts API. Downloads all available XBRL facts for each company, then filters to metrics relevant to specific filings using accession number matching.

**S7: Financial Data Normalizer**  
Standardizes XBRL facts into a consistent format by mapping 60+ different GAAP taxonomy concepts (including both legacy and ASC 606 revenue tags) to 51 canonical metric labels. Handles unit conversions and produces normalized fact cards.

### Indexing and Query (Stages 8-9)

**S8: Embedding Generator**  
Generates vector embeddings for all text chunks and financial fact cards using BAAI/bge-base-en-v1.5. Stores vectors in NPZ format (L2-normalized) with separate indexes for narrative and facts.

**S9: Query Engine**  
Processes natural language queries through a hybrid search pipeline:
1. Classifies query type (financial/narrative/comparative)
2. Retrieves candidates from both narrative and facts indexes via cosine similarity
3. Reranks results using cross-encoder (ms-marco-MiniLM-L-6-v2)
4. Assembles context with facts-first priority
5. Generates answer with source citations

## Quick Start

### Prerequisites

- Python 3.9+
- 4GB RAM minimum (8GB recommended)
- ~2 GB disk space for full corpus

### Installation

```bash
# Clone the repository
git clone https://github.com/ksnimitz0502/sec-rag-application.git
cd sec-rag-application

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # On Linux/macOS: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your email for SEC API compliance
```

### Running the Pipeline

```bash
# Run all stages sequentially (recommended for first use)
python S1Downloader_Final.py      # ~10 min: Download filings (For all 20 companies)
python S2Merger_Final.py          # ~30 sec:  Merge sections
python S3PageBreaks_Final.py      # ~10 sec:  Normalize pages
python S4Cleaner_Final.py         # ~10 sec:  Clean text
python S5Chunker_Final.py         # ~1 min:  Create chunks
python S6TableDownloader_Final.py # ~30 sec: Download XBRL data
python S7NormFacts_Final.py       # ~10 sec:  Normalize facts
python S8Embeddings_Final.py      # ~45 min: Generate embeddings (For all 20 companies)
python S9QEngine_Final.py         # ~1 sec:  Ready for queries

# Or run specific stages with custom options
python S1Downloader_Final.py --tickers AAPL,MSFT --k10 1 --k10q 2
python S5Chunker_Final.py --max-tokens 400 --overlap-tokens 64
python S9QEngine_Final.py --query "What is Apple's revenue?"
```

### Query Interface

```bash
# Single query
python S9QEngine_Final.py --query "What was NVIDIA's revenue in Q3 2024?"

# Interactive mode (REPL)
python S9QEngine_Final.py --interactive

# Show detailed citations
python S9QEngine_Final.py --query "Apple risk factors" --show-citations
```

## Design Decisions

### Why RAG Instead of Fine-Tuning?

Fine-tuning would require constant retraining as new filings are released (quarterly for 10-Qs, annually for 10-Ks). RAG allows updating the knowledge base by simply re-running stages 1-8 when new filings are available, without model retraining.

### Why BGE Embeddings?

BAAI/bge-base-en-v1.5 balances quality and performance. It ranks highly on MTEB benchmarks for retrieval tasks and runs efficiently on CPU, making the system accessible without GPU requirements.

### Why NPZ Instead of Vector Database?

At current scale (20 companies, ~11,392 chunks), NPZ provides sub-second query performance with minimal overhead. A vector database would add complexity without meaningful performance gains. The system is designed to migrate to FAISS when the corpus grows beyond 50 companies.

### Why Cross-Encoder Reranking?

Bi-encoder (BGE) retrieval casts a wide net based on semantic similarity. Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) refines results by scoring query-document pairs directly, improving precision for the final context sent to the answer generator.

### Why Separate Narrative and Facts Indexes?

Financial queries benefit from precise numerical data in XBRL facts, while strategic or qualitative queries need narrative context. Maintaining separate indexes allows query-type-specific retrieval strategies and facts-first priority for quantitative questions.

### Why 400-Token Chunks?

This size fits within BGE's 512-token context window while being large enough to preserve semantic coherence within paragraphs. Smaller chunks fragment context; larger chunks dilute relevance signals during retrieval.

### Why Hybrid Search?

Pure semantic search on narrative text would miss exact financial metrics. Pure keyword search on structured data would miss context. Hybrid search leverages both, with the query classifier routing emphasis based on question type.

### Why Sequential Pipeline?

Each stage's output is a clean input for the next, making debugging straightforward. The trade-off is longer end-to-end runtime (~70 minutes), but this is acceptable for batch processing. Stages can be run independently after initial setup.

### Why XBRL Integration?

Modern SEC filings use XBRL (eXtensible Business Reporting Language) to tag financial data with standardized taxonomy concepts. This structured format provides precise, machine-readable metrics that complement the narrative text extracted from HTML filings.

## Repository Structure

```
sec-rag-application/
├── S1Downloader_Final.py
├── S2Merger_Final.py
├── S3PageBreaks_Final.py
├── S4Cleaner_Final.py
├── S5Chunker_Final.py
├── S6TableDownloader_Final.py
├── S7NormFacts_Final.py
├── S8Embeddings_Final.py
├── S9QEngine_Final.py
├── config.py
├── requirements.txt
├── .env.example
├── LICENSE
├── .gitignore
│
├── 10-K/                          # Annual reports
│   └── [TICKER]/                  # e.g., AAPL, MSFT, NVDA
│       └── [ACCESSION]/           # Filing identifier
│           ├── item1.txt          # Section extracts (S1)
│           ├── item1a.txt
│           ├── item7.txt
│           ├── ...
│           ├── metadata.json
│           ├── merged.txt         # Combined filing (S2, modified by S3)
│           ├── merged_sections.json
│           ├── cleaned.txt        # Cleaned text (S4)
│           ├── clean_stats.jsonl
│           └── table_log.txt
│
├── 10-Q/                          # Quarterly reports (same structure)
│
├── 10-Ks_xmn/                     # XBRL iHTML versions (S1)
├── 10-Qs_xmn/                     # XBRL iHTML versions (S1)
│
├── chunked-filings/               # Document chunks (S5)
│   └── chunks.jsonl
│
├── xbrl_facts/                    # Financial data (S6-S7)
│   ├── company/                   # Raw CompanyFacts (S6)
│   │   └── CIK[NUMBER].json
│   ├── filtered/                  # Filing-specific facts (S6)
│   │   ├── 10-K/
│   │   │   └── [TICKER]/
│   │   │       └── [ACCESSION].json
│   │   └── 10-Q/
│   │       └── [TICKER]/
│   │           └── [ACCESSION].json
│   ├── fact_cards.jsonl          # Formatted fact cards (S7)
│   └── normalized.jsonl          # Canonical metrics (S7)
│
└── index/                         # Embeddings (S8)
    ├── narrative_embeddings.npz
    ├── narrative_meta.json
    ├── facts_embeddings.npz
    └── facts_meta.json
```

## Performance Benchmarks

The SEC RAG system was evaluated using a 50-query benchmark dataset designed to simulate realistic financial analyst research questions using SEC 10-K and 10-Q filings. Queries span financial fact retrieval, narrative interpretation, and cross-period comparisons.

- **Accuracy**: 80% (40/50 queries passed ≥70% threshold) 
- **Perfect Scores**: 50% (25/50 queries scored 100/100)
- **Query Performance by Type**:
  - Comparative queries: 100% success rate (10/10)
  - Financial fact retrieval: 83% success rate (24/29)
  - Narrative section queries: 55% success rate (6/11)

The system excels at standardized XBRL fact retrieval and multi-period comparisons. Primary failure modes include: (1) data coverage gaps for certain company/fact combinations, (2) query intent misclassification for structural questions, and (3) narrative section routing for specific SEC items (Item 7A, Item 9A).

## Technical Specifications

**Embedding Model**: BAAI/bge-base-en-v1.5 (768-dimensional, L2-normalized)  
**Reranking Model**: cross-encoder/ms-marco-MiniLM-L-6-v2  
**Vector Storage**: NumPy NPZ format (separate indexes for narrative/facts)  
**Chunk Size**: 400 tokens (BGE tokenizer) with 64-token sentence-aware overlap  
**Retrieval**: Top-8 narrative chunks + top-10 results per query (default)
**Context Window**: Up to 2000 characters per narrative chunk in display  
**Processing**: CPU-only (no GPU required)

## Known Limitations

1. **Data Coverage Gaps**: XBRL fact availability varies by company and reporting practice. Notable gaps identified:
   - Certain company/metric combinations not universally available (e.g., Howmet Aerospace gross profit, Oracle SG&A expense)
   - Some facts contain null values in source XBRL data

2. **Query Intent Classification**: The system currently treats all queries as data extraction requests. Structural queries (e.g., "What financial statements does Meta include in their 10-Q?") return individual data points rather than section listings or content descriptions.

3. **Narrative Section Routing**: Certain SEC item sections have retrieval challenges:
   - Cross-reference handling: Some companies reference other sections (e.g., Item 7A pointing to Item 7) rather than providing standalone content
   - Item-specific routing: Controls & Procedures (Item 9A) and certain market risk disclosures require additional classification logic
   - Period filtering: MD&A queries may retrieve content from adjacent quarters when target period has minimal disclosure

4. **Metric Normalization**: Companies report functionally identical metrics under different XBRL tags (e.g., "Revenues" vs. "RevenueFromContractWithCustomerExcludingAssessedTax"). The system normalizes common variants but coverage depends on synonym mapping completeness.

## Future Enhancements

**V2 Roadmap**:

- Migration to FAISS vector database when corpus exceeds 50 companies
- Multi-period time-series analysis and automatic trend computation
- Extended XBRL taxonomy coverage (balance sheet, cash flow statement items)
- Query result caching for frequently asked questions
- Web interface for non-technical users
- Automated filing update pipeline (quarterly refresh)
- LLM-powered answer generation for natural language responses from retrieved context

## Why This Approach

This project demonstrates an end-to-end RAG implementation that addresses a real problem: financial analysts need to query SEC filings efficiently but face time-consuming manual review. The system architecture makes deliberate trade-offs:

- **RAG over fine-tuning**: Easier to update with new filings
- **CPU-only processing**: Accessible without specialized hardware
- **NPZ over vector DB**: Right-sized for current scale, easy migration path
- **Sequential pipeline**: Simpler debugging at the cost of runtime
- **Hybrid search**: Handles both qualitative and quantitative queries

Each decision prioritizes practical deployment and maintainability over theoretical optimization.

## License

MIT License - see LICENSE file for details.

## Contributing

This is a portfolio project and not currently accepting external contributions. For questions or feedback, please open an issue.

## Contact

Kyle S Nimitz  
[GitHub](https://github.com/ksnimitz0502) | [LinkedIn](https://www.linkedin.com/in/kylenimitz/)

## Acknowledgments

- SEC EDGAR for providing free access to filing data
- datamule library for simplified SEC filing downloads
- Sentence Transformers community for BGE and cross-encoder models
- Anthropic Claude for development assistance
