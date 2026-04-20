"""End-to-end CAPEX extraction pipeline orchestration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import PipelineConfig
from .document_processing import MarkdownChunker, PdfDocumentLoader
from .extraction import GroqCapexExtractor
from .indexing import CapexVectorStoreBuilder
from .models import CapexExtractionResult
from .retrieval import CapexRetriever

LOGGER = logging.getLogger(__name__)


class CapexPipeline:
    """Coordinate loading, chunking, indexing, retrieval, and extraction."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        """Initialize the pipeline.

        Args:
            config: Optional pipeline configuration.
        """
        self._config = config or PipelineConfig.from_env()
        self._loader = PdfDocumentLoader(self._config.document)
        self._chunker = MarkdownChunker(self._config.document)
        self._index_builder = CapexVectorStoreBuilder(
            self._config.vectorstore,
            self._config.embedding,
        )
        self._extractor = GroqCapexExtractor(self._config.llm)

    def run(
        self, pdf_path: Path, output_dir: Path | None = None
    ) -> CapexExtractionResult:
        """Run the full CAPEX extraction workflow.

        Args:
            pdf_path: Source PDF path.
            output_dir: Optional output directory for markdown and JSON artifacts.

        Returns:
            The structured extraction result.
        """
        artifact_dir = output_dir or self._config.document.output_directory
        LOGGER.info("Starting CAPEX pipeline for %s", pdf_path)
        pages = self._loader.load(pdf_path)
        LOGGER.info("Loaded %d page documents", len(pages))
        markdown_path = self._loader.save_markdown(pdf_path, pages, artifact_dir)
        chunks = self._chunker.chunk(pages, pdf_path)
        LOGGER.info("Generated %d chunks", len(chunks))
        vectorstore = self._index_builder.build(chunks)
        retriever = CapexRetriever(
            vectorstore,
            self._config,
            corpus_documents=chunks,
        )
        reranked_docs = retriever.retrieve(
            self._config.retrieval.primary_query,
            source_document=pdf_path,
        )
        LOGGER.info("Retrieved %d reranked documents", len(reranked_docs))
        extraction = self._extractor.extract(reranked_docs, pdf_path)
        output_path = self._save_result(
            extraction, artifact_dir, pdf_path, markdown_path
        )
        LOGGER.info("Saved extraction artifact to %s", output_path)
        return extraction

    def _save_result(
        self,
        result: CapexExtractionResult,
        output_dir: Path,
        pdf_path: Path,
        markdown_path: Path,
    ) -> Path:
        """Save the extraction result as JSON.

        Args:
            result: Structured extraction result.
            output_dir: Output directory.
            pdf_path: Source PDF path.
            markdown_path: Saved markdown path.

        Returns:
            Path to the saved JSON artifact.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{pdf_path.stem}.json"
        payload = result.to_dict()
        payload["markdown_path"] = str(markdown_path)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path
