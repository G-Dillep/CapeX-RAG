"""Prompt templates and retrieval queries for CAPEX extraction."""

from __future__ import annotations

DEFAULT_RETRIEVAL_QUERIES: tuple[str, ...] = (
    "total capital expenditure",
    "capital cost breakdown mining processing infrastructure",
    "initial capex mining project",
)

EXTRACTION_SCHEMA = """{
  "document": "string",
  "mine": "string",
  "total_capex": "string",
  "breakdown": {
    "mining": "string",
    "processing": "string",
    "infrastructure": "string"
  },
  "source_pages": [1, 2],
  "notes": "string"
}"""


def build_extraction_prompt(context: str) -> str:
    """Build the strict JSON extraction prompt.

    Args:
        context: Retrieved document context that will be passed to the model.

    Returns:
        A complete prompt string for the extraction model.
    """
    return f"""You are a financial data extraction system.
Extract CAPEX data only from the provided context.

Return STRICT JSON with this exact schema:
{EXTRACTION_SCHEMA}

Rules:
1. Use only the context provided below.
2. If unknown, return \"unknown\" (or [] for source_pages).
3. Do not include markdown fences.
4. Do not add extra keys.
5. Treat these as CAPEX-equivalent phrases when CAPEX is not explicitly named:
  - "life of mine capital cost estimate"
  - "LOM capital cost"
  - "capital expenditures for development"
  - "equipment acquisitions and replacements"
  - "sustaining capital" and "non-sustaining capital"
6. Preserve currency and units exactly as written (for example C$3,594 million).

Context:
{context}
"""
