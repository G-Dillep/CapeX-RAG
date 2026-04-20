"""Domain models for CAPEX extraction and document chunks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ChunkMetadata:
    """Metadata attached to a chunk of extracted document text."""

    doc_id: str
    page: int | None = None
    section: str = ""
    priority: str = "low"
    keywords: tuple[str, ...] = field(default_factory=tuple)
    chunk_type: str = "text"

    def to_dict(self) -> dict[str, Any]:
        """Convert the metadata to a Chroma-compatible dictionary.

        Returns:
            A JSON-serializable metadata dictionary.
        """
        return {
            "doc_id": self.doc_id,
            "page": self.page if self.page is not None else "",
            "section": self.section,
            "priority": self.priority,
            "keywords": ",".join(self.keywords),
            "chunk_type": self.chunk_type,
        }


@dataclass(slots=True)
class CapexExtractionResult:
    """Structured output returned by the extraction model."""

    document: str
    mine: str
    total_capex: str
    breakdown: dict[str, str]
    source_pages: list[int]
    notes: str
    raw_response: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CapexExtractionResult":
        """Create an extraction result from a dictionary payload.

        Args:
            payload: Parsed JSON payload from the model.

        Returns:
            A validated extraction result.
        """
        breakdown = payload.get("breakdown") or {}
        return cls(
            document=str(payload.get("document", "unknown")),
            mine=str(payload.get("mine", "unknown")),
            total_capex=str(payload.get("total_capex", "unknown")),
            breakdown={
                "mining": str(breakdown.get("mining", "unknown")),
                "processing": str(breakdown.get("processing", "unknown")),
                "infrastructure": str(breakdown.get("infrastructure", "unknown")),
            },
            source_pages=[
                int(page)
                for page in payload.get("source_pages", [])
                if str(page).isdigit()
            ],
            notes=str(payload.get("notes", "")),
            raw_response=str(payload.get("raw_response", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns:
            Dictionary representation of the result.
        """
        return {
            "document": self.document,
            "mine": self.mine,
            "total_capex": self.total_capex,
            "breakdown": self.breakdown,
            "source_pages": self.source_pages,
            "notes": self.notes,
            "raw_response": self.raw_response,
        }

    def to_json(self) -> str:
        """Serialize the result to pretty-printed JSON.

        Returns:
            JSON string representation of the result.
        """
        return json.dumps(self.to_dict(), indent=2)
