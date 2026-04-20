"""Compatibility shim for legacy markdown extraction imports."""

from __future__ import annotations

from pathlib import Path

from capex_rag.config import DocumentProcessingConfig
from capex_rag.document_processing import PdfDocumentLoader


class PdfMarkdownExtractor:
    """Extract Markdown from PDF files and persist it to disk.

    This wrapper preserves the original public API while delegating work to the
    modular document loader.
    """

    def __init__(self, config: DocumentProcessingConfig | None = None) -> None:
        """Initialize the extractor.

        Args:
            config: Optional document processing configuration.
        """
        self._config = config or DocumentProcessingConfig()
        self._loader = PdfDocumentLoader(self._config)

    def extract_to_file(self, pdf_path: Path, output_dir: Path) -> Path:
        """Extract a PDF file to Markdown and write it into an output folder.

        Args:
            pdf_path: Absolute or relative path to the source PDF file.
            output_dir: Directory where the Markdown file will be created.

        Returns:
            Path to the generated Markdown file.

        Raises:
            FileNotFoundError: If the provided PDF file does not exist.
            ValueError: If the source file does not have a .pdf extension.
        """
        documents = self._loader.load(pdf_path)
        return self._loader.save_markdown(pdf_path, documents, output_dir)
