"""Document loading and chunking utilities for CAPEX extraction."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
import pymupdf4llm

from .config import DocumentProcessingConfig
from .models import ChunkMetadata


class PdfDocumentLoader:
    """Load PDFs into LangChain documents and save combined markdown."""

    def __init__(self, config: DocumentProcessingConfig) -> None:
        """Initialize the loader.

        Args:
            config: Document processing configuration.
        """
        self._config = config

    def load(self, pdf_path: Path) -> list[Document]:
        """Load a PDF file into page-level markdown documents.

        Args:
            pdf_path: Path to the source PDF.

        Returns:
            A list of LangChain documents.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            ValueError: If the input file is not a PDF.
        """
        self._validate_pdf(pdf_path)
        use_page_chunks = self._config.mode == "page"
        markdown_output = pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=use_page_chunks,
        )

        if isinstance(markdown_output, list):
            return self._from_page_chunks(markdown_output)

        return [
            Document(
                page_content=str(markdown_output),
                metadata={"source": str(pdf_path), "doc_id": str(pdf_path)},
            )
        ]

    def _from_page_chunks(self, page_chunks: list[dict[str, Any]]) -> list[Document]:
        """Convert `pymupdf4llm` page chunk output into LangChain documents.

        Args:
            page_chunks: Raw page chunk dictionaries from `to_markdown`.

        Returns:
            Page-level LangChain documents with metadata.
        """
        documents: list[Document] = []
        for chunk in page_chunks:
            text = str(chunk.get("text", ""))
            metadata = dict(chunk.get("metadata", {}))
            documents.append(Document(page_content=text, metadata=metadata))
        return documents

    def save_markdown(
        self,
        pdf_path: Path,
        documents: Sequence[Document],
        output_dir: Path,
    ) -> Path:
        """Persist combined markdown to disk.

        Args:
            pdf_path: Original source PDF path.
            documents: Loaded page documents.
            output_dir: Directory where the markdown file will be saved.

        Returns:
            The markdown file path.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        markdown_text = "\n\n".join(document.page_content for document in documents)
        output_path = output_dir / f"{pdf_path.stem}.md"
        output_path.write_text(markdown_text, encoding="utf-8")
        return output_path

    def _validate_pdf(self, pdf_path: Path) -> None:
        """Validate the input path.

        Args:
            pdf_path: Candidate PDF path.

        Raises:
            FileNotFoundError: If the PDF file is missing.
            ValueError: If the file is not a PDF.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Input file must be a PDF: {pdf_path}")


class MarkdownChunker:
    """Convert markdown documents into enriched, section-aware chunks."""

    def __init__(self, config: DocumentProcessingConfig) -> None:
        """Initialize the chunker.

        Args:
            config: Document processing configuration.
        """
        self._config = config
        self._headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self._headers_to_split_on
        )
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    def chunk(self, documents: Sequence[Document], pdf_path: Path) -> list[Document]:
        """Chunk loaded documents into enriched CAPEX chunks.

        Args:
            documents: Page-level markdown documents.
            pdf_path: Source PDF path.

        Returns:
            A list of chunked LangChain documents.
        """
        chunks: list[Document] = []
        for document in documents:
            page_number = self._extract_page_number(document.metadata)
            markdown = self._preprocess_markdown(document.page_content)
            section_documents = self._header_splitter.split_text(markdown)
            for section_document in section_documents:
                splits = self._recursive_splitter.split_text(
                    section_document.page_content
                )
                for split in splits:
                    metadata = self._build_metadata(
                        source_pdf=pdf_path,
                        page_number=page_number,
                        section_metadata=section_document.metadata,
                        chunk_text=split,
                    )
                    chunks.append(Document(page_content=split, metadata=metadata))
        return chunks

    def _preprocess_markdown(self, markdown_text: str) -> str:
        """Normalize markdown so section detection is more stable.

        Args:
            markdown_text: Raw markdown text.

        Returns:
            Cleaned markdown text.
        """
        lines = markdown_text.split("\n")
        cleaned_lines: list[str] = []

        for line in lines:
            stripped = line.strip()
            stripped = stripped.replace("**", "")
            if not stripped:
                cleaned_lines.append("")
                continue

            if self._looks_like_header(stripped):
                cleaned_lines.append(f"## {stripped}")
            else:
                cleaned_lines.append(stripped)

        return "\n".join(cleaned_lines)

    def _looks_like_header(self, text: str) -> bool:
        """Determine whether a line should be treated as a section header.

        Args:
            text: Candidate markdown line.

        Returns:
            True when the line is likely a section header.
        """
        stripped = text.strip()
        words = stripped.split()
        if not words:
            return False

        numbered_heading = re.match(r"^\d+(?:\.\d+)*\s+[A-Z]", stripped)
        if numbered_heading:
            return True

        if stripped.isupper() and len(words) <= 16:
            return True

        if stripped.endswith(":") and len(words) <= 16:
            return True

        if len(words) <= 6 and not stripped.endswith("."):
            return True

        return False

    def _build_metadata(
        self,
        source_pdf: Path,
        page_number: int | None,
        section_metadata: dict[str, Any],
        chunk_text: str,
    ) -> dict[str, Any]:
        """Build enriched metadata for a chunk.

        Args:
            source_pdf: Source PDF path.
            page_number: Page number, if available.
            section_metadata: Header metadata from the splitter.
            chunk_text: Chunk content.

        Returns:
            A metadata dictionary suitable for vector storage.
        """
        section = self._resolve_section(section_metadata)
        priority = self._classify_priority(chunk_text, section)
        keywords = self._extract_keywords(chunk_text, section)
        metadata = ChunkMetadata(
            doc_id=str(source_pdf),
            page=page_number,
            section=section,
            priority=priority,
            keywords=tuple(keywords),
            chunk_type="text",
        )
        result = metadata.to_dict()
        result.update(section_metadata)
        return result

    def _resolve_section(self, metadata: dict[str, Any]) -> str:
        """Resolve the best available section label.

        Args:
            metadata: Metadata from the markdown header splitter.

        Returns:
            The resolved section name.
        """
        for key in ("Header 3", "Header 2", "Header 1", "section"):
            value = metadata.get(key)
            if value:
                return str(value)
        return ""

    def _classify_priority(self, text: str, section: str) -> str:
        """Assign a retrieval priority to a chunk.

        Args:
            text: Chunk text.
            section: Resolved section name.

        Returns:
            A priority label.
        """
        lower_text = text.lower()
        lower_section = section.lower()
        if "capital expenditure" in lower_text or "capex" in lower_text:
            return "high"
        if any(
            keyword in lower_section for keyword in ("economic", "cost", "financial")
        ):
            return "medium"
        if "$" in lower_text or "million" in lower_text or "usd" in lower_text:
            return "medium"
        return "low"

    def _extract_keywords(self, text: str, section: str) -> list[str]:
        """Extract simple keywords for filtering and debugging.

        Args:
            text: Chunk text.
            section: Resolved section name.

        Returns:
            A list of keyword tags.
        """
        lower_text = text.lower()
        lower_section = section.lower()
        keywords: list[str] = []

        if "capex" in lower_text:
            keywords.append("capex")
        if "$" in lower_text or "usd" in lower_text or "million" in lower_text:
            keywords.append("financial")
        if any(term in lower_text for term in ("capital", "expenditure", "cost")):
            keywords.append("cost")
        if lower_section:
            keywords.append(lower_section)
        return list(dict.fromkeys(keywords))

    def _extract_page_number(self, metadata: dict[str, Any]) -> int | None:
        """Extract a page number from loader metadata.

        Args:
            metadata: Document metadata.

        Returns:
            The page number if present, otherwise None.
        """
        for key in ("page", "page_number", "pageNo"):
            value = metadata.get(key)
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.isdigit():
                return int(value)
        return None
