"""Groq-based CAPEX extraction utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from .config import LLMConfig
from .models import CapexExtractionResult
from .prompts import build_extraction_prompt


class GroqCapexExtractor:
    """Extract structured CAPEX data from reranked context."""

    def __init__(self, config: LLMConfig) -> None:
        """Initialize the extractor.

        Args:
            config: LLM configuration.
        """
        load_dotenv()
        self._config = config
        self._llm = ChatGroq(
            model=self._config.model,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            reasoning_format=self._config.reasoning_format,
            timeout=self._config.timeout,
            max_retries=self._config.max_retries,
        )

    def extract(
        self,
        documents: Sequence[Document],
        source_document: Path,
    ) -> CapexExtractionResult:
        """Extract CAPEX JSON from reranked documents.

        Args:
            documents: Reranked documents.
            source_document: Source PDF path.

        Returns:
            Structured extraction result.
        """
        context = self._build_context(documents)
        prompt = build_extraction_prompt(context)
        response = self._llm.invoke(prompt)
        raw_text = self._normalize_response_content(response)
        if not raw_text:
            raw_text = self._retry_for_json()

        payload = self._parse_json(raw_text)
        payload = self._apply_capex_fallback(payload, context)
        payload["document"] = source_document.name
        if not payload.get("source_pages"):
            payload["source_pages"] = self._extract_source_pages(documents)
        payload["raw_response"] = raw_text
        return CapexExtractionResult.from_dict(payload)

    def _apply_capex_fallback(
        self,
        payload: dict[str, Any],
        context: str,
    ) -> dict[str, Any]:
        """Apply deterministic fallback when the model returns unknown CAPEX.

        Args:
            payload: Parsed model payload.
            context: Retrieval context string.

        Returns:
            Updated payload with a fallback CAPEX amount when detected.
        """
        total_capex = str(payload.get("total_capex", "unknown")).strip().lower()
        if total_capex not in {"", "unknown", "n/a", "na", "none", "null"}:
            return payload

        detected_capex = self._extract_total_capex_from_context(context)
        if not detected_capex:
            return payload

        payload["total_capex"] = detected_capex
        notes = str(payload.get("notes", "")).strip()
        fallback_note = (
            "total_capex was inferred from explicit CAPEX-equivalent language in "
            "retrieved context."
        )
        payload["notes"] = f"{notes} {fallback_note}".strip()
        return payload

    def _extract_total_capex_from_context(self, context: str) -> str | None:
        """Extract total CAPEX from context using CAPEX-equivalent lexical patterns.

        Args:
            context: Retrieval context provided to the model.

        Returns:
            Currency amount string when matched, otherwise None.
        """
        patterns = (
            r"(?:life\s+of\s+mine|lom)[^.\n]{0,220}?capital\s+cost"
            r"(?:\s+estimate)?[^.\n]{0,220}?(c\$|us\$|\$)\s*"
            r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(million|billion|m|bn)?",
            r"(?:total\s+)?capital\s+expenditures?[^.\n]{0,220}?(c\$|us\$|\$)\s*"
            r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(million|billion|m|bn)?",
        )

        for pattern in patterns:
            match = re.search(pattern, context, flags=re.IGNORECASE)
            if not match:
                continue

            currency = match.group(1).upper().replace("US$", "US$").replace("C$", "C$")
            amount = match.group(2)
            unit_raw = (match.group(3) or "").lower()
            unit_map = {"m": "million", "bn": "billion"}
            unit = unit_map.get(unit_raw, unit_raw)
            if unit:
                return f"{currency}{amount} {unit}".strip()
            return f"{currency}{amount}".strip()

        return None

    def _extract_source_pages(self, documents: Sequence[Document]) -> list[int]:
        """Extract unique source pages from retrieved documents.

        Args:
            documents: Retrieved documents.

        Returns:
            Sorted list of unique page numbers.
        """
        pages: set[int] = set()
        for document in documents:
            for key in ("page", "page_number", "pageNo"):
                value = document.metadata.get(key)
                if isinstance(value, int):
                    pages.add(value)
                    break
                if isinstance(value, str) and value.isdigit():
                    pages.add(int(value))
                    break
        return sorted(pages)

    def _build_context(self, documents: Sequence[Document]) -> str:
        """Build a compact context string from retrieved documents.

        Args:
            documents: Retrieved documents.

        Returns:
            Concatenated context string.
        """
        chunks: list[str] = []
        for index, document in enumerate(documents, start=1):
            chunks.append(
                f"""[Chunk {index}]\n{document.page_content}
                \nMetadata: {document.metadata}"""
            )
        return "\n\n".join(chunks)

    def _normalize_response_content(self, response: Any) -> str:
        """Convert a model response to plain text.

        Args:
            response: Model response payload.

        Returns:
            String content extracted from the response.
        """
        content = response.content if hasattr(response, "content") else response
        if isinstance(content, dict):
            return json.dumps(content)
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            return "\n".join(parts).strip()
        return str(content).strip()

    def _retry_for_json(self) -> str:
        """Retry the model with a stricter JSON-only instruction.

        Returns:
            Model output as text.
        """
        retry_prompt = (
            "Return only valid JSON for the CAPEX extraction with the exact required "
            "schema. No explanation, no markdown."
        )
        response = self._llm.invoke(retry_prompt)
        return self._normalize_response_content(response)

    def _parse_json(self, text: str) -> dict[str, Any]:
        """Parse a JSON object from model output.

        Args:
            text: Model output text.

        Returns:
            Parsed JSON payload.

        Raises:
            ValueError: If no JSON payload can be found.
        """
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise ValueError(
                    f"Model did not return valid JSON. Raw output: {text[:400]}"
                )
            return json.loads(match.group(0))
