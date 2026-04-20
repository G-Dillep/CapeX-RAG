# CAPEX Extraction Pipeline

Production-style CAPEX extraction workflow for mining technical reports.

## What it does

- Loads PDFs with `pymupdf4llm` (direct `to_markdown` usage)
- Chunks markdown into section-aware chunks
- Builds a Chroma vector store with `sentence-transformers/all-MiniLM-L6-v2`
- Runs multi-query retrieval and BAAI reranking
- Extracts structured CAPEX JSON with Groq

## Configuration

Set these environment variables when needed:

- `GROQ_API_KEY` - required for extraction
- `HUGGINGFACEHUB_API_TOKEN` - optional but recommended for Hugging Face downloads
- `CAPEX_EMBEDDING_MODEL` - embedding model name
- `CAPEX_RERANKER_MODEL` - reranker model name
- `CAPEX_GROQ_MODEL` - Groq model name
- `CAPEX_OUTPUT_DIR` - output directory for markdown and JSON artifacts
- `CAPEX_CHROMA_DIR` - Chroma persistence directory
- `CAPEX_COLLECTION_NAME` - Chroma collection name

## Run

If you want to run without passing arguments, edit `DEFAULT_PDF_PATH` in [main.py](main.py).

```bash
uv run python main.py Data/Hounde_Technical_Rpt.pdf --output-dir Data/extracted_markdown

# Optional logging level
uv run python main.py Data/Hounde_Technical_Rpt.pdf --output-dir Data/extracted_markdown --log-level INFO
```

Or use the console script after sync:

```bash
uv run capex-extract Data/Hounde_Technical_Rpt.pdf --output-dir Data/extracted_markdown
```

## Layout

- `capex_rag/` - modular pipeline code
- `pdf_markdown_extractor/` - backward-compatible shim
- `tests/` - smoke tests
- `Data/` - input PDFs and generated artifacts
