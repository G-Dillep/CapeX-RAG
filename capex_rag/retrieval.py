"""Retrieval and reranking utilities for CAPEX extraction."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

from .config import PipelineConfig

LOGGER = logging.getLogger(__name__)


class CapexRetriever:
    """Run multi-query retrieval and BAAI reranking."""

    def __init__(
        self,
        vectorstore: Chroma,
        config: PipelineConfig,
        corpus_documents: Sequence[Document] | None = None,
    ) -> None:
        """Initialize the retriever.

        Args:
            vectorstore: Populated Chroma vector store.
            config: Pipeline configuration.
            corpus_documents: Optional source chunks used for lexical fallback.
        """
        self._config = config
        self._vectorstore = vectorstore
        self._corpus_documents = list(corpus_documents or [])

        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        cross_encoder_kwargs = {"token": hf_token} if hf_token else {}
        self._cross_encoder = HuggingFaceCrossEncoder(
            model_name=self._config.retrieval.reranker_model,
            model_kwargs=cross_encoder_kwargs,
        )
        self._reranker = CrossEncoderReranker(
            model=self._cross_encoder,
            top_n=self._config.vectorstore.rerank_top_n,
        )

    def retrieve(
        self, query: str, source_document: Path | None = None
    ) -> list[Document]:
        """Retrieve and rerank documents for a given query.

        Args:
            query: Search query.
            source_document: Optional source PDF path used to constrain retrieval.

        Returns:
            Reranked document chunks.
        """
        candidate_docs = self._collect_candidates(query, source_document)

        if source_document:
            filtered_docs = self._filter_by_doc_id(candidate_docs, source_document)
            if filtered_docs:
                candidate_docs = filtered_docs
            elif self._config.retrieval.fallback_to_base:
                LOGGER.warning(
                    "No candidates matched doc_id=%s.",
                    source_document,
                )

        lexical_candidates = self._collect_keyword_candidates(source_document)
        if lexical_candidates:
            candidate_docs = self._merge_unique_documents(
                candidate_docs,
                lexical_candidates,
            )

        if not candidate_docs:
            return []

        docs_for_rerank = self._build_rerank_pool(candidate_docs)
        reranked_docs = self._reranker.compress_documents(docs_for_rerank, query)

        if not reranked_docs and self._config.retrieval.fallback_to_base:
            LOGGER.info(
                "Reranker returned no documents; falling back to base retrieval pool."
            )
            return docs_for_rerank[: self._config.vectorstore.rerank_top_n]

        if not self._has_capex_signal(reranked_docs):
            fallback_query = (
                "life of mine capital cost estimate and capital expenditures for "
                "development, equipment replacements, sustaining and non-sustaining "
                "capital"
            )
            LOGGER.info("Primary rerank lacked CAPEX signals; running fallback rerank.")
            fallback_reranked_docs = self._reranker.compress_documents(
                docs_for_rerank,
                fallback_query,
            )
            reranked_docs = self._merge_unique_documents(
                reranked_docs,
                fallback_reranked_docs,
            )

        return self._ensure_minimum_results(reranked_docs, docs_for_rerank)

    def _collect_keyword_candidates(
        self,
        source_document: Path | None,
    ) -> list[Document]:
        """Collect lexical CAPEX candidates from corpus chunks.

        Args:
            source_document: Optional source PDF path used to constrain matches.

        Returns:
            Lexically scored and sorted candidate documents.
        """
        if not self._corpus_documents:
            return []

        expected_doc_id = (
            self._normalize_doc_id(str(source_document)) if source_document else ""
        )
        scored_documents: list[tuple[int, Document]] = []

        for document in self._corpus_documents:
            if expected_doc_id:
                metadata_doc_id = self._normalize_doc_id(
                    str(document.metadata.get("doc_id", ""))
                )
                if metadata_doc_id != expected_doc_id:
                    continue

            score = self._score_lexical_capex_signal(
                document.page_content,
                document.metadata,
            )
            if score > 0:
                scored_documents.append((score, document))

        scored_documents.sort(key=lambda item: item[0], reverse=True)
        pool_size = max(
            self._config.vectorstore.top_k,
            self._config.vectorstore.rerank_top_n * 4,
        )
        return [document for _, document in scored_documents[:pool_size]]

    def _score_lexical_capex_signal(
        self,
        text: str,
        metadata: dict[str, object],
    ) -> int:
        """Assign a lexical relevance score for CAPEX extraction.

        Args:
            text: Chunk text.
            metadata: Chunk metadata fields.

        Returns:
            Integer lexical score.
        """
        metadata_text = " ".join(
            str(metadata.get(key, ""))
            for key in ("section", "Header 1", "Header 2", "Header 3", "keywords")
        )
        combined_text = f"{text}\n{metadata_text}"
        normalized = combined_text.lower()
        weighted_terms: tuple[tuple[str, int], ...] = (
            ("life of mine capital cost estimate", 8),
            ("lom capital cost", 8),
            ("capital expenditure", 5),
            ("capital expenditures", 5),
            ("capital cost estimate", 5),
            ("capex", 4),
            ("sustaining capital", 3),
            ("non-sustaining capital", 3),
            ("equipment acquisitions and replacements", 3),
            ("development of new mining areas", 3),
            ("capital cost", 2),
        )
        score = 0

        for term, weight in weighted_terms:
            if term in normalized:
                score += weight

        currency_pattern = re.compile(
            r"(?:c\$|us\$|\$)\s*\d[\d,]*(?:\.\d+)?\s*(?:million|billion|m|bn)?",
            flags=re.IGNORECASE,
        )
        if currency_pattern.search(combined_text):
            score += 3

        if "million" in normalized or "billion" in normalized:
            score += 1

        return score

    def _has_capex_signal(self, documents: list[Document]) -> bool:
        """Check whether retrieved documents contain CAPEX-like signal terms.

        Args:
            documents: Reranked candidate documents.

        Returns:
            True when CAPEX-oriented signals are present.
        """
        signal_terms = (
            "capex",
            "capital expenditure",
            "capital expenditures",
            "capital cost",
            "lom capital",
            "life of mine capital",
            "sustaining capital",
            "non-sustaining capital",
        )

        for document in documents:
            text = document.page_content.lower()
            if any(term in text for term in signal_terms):
                return True

        return False

    def _merge_unique_documents(
        self,
        primary_docs: list[Document],
        fallback_docs: list[Document],
    ) -> list[Document]:
        """Merge two document lists while preserving order and uniqueness.

        Args:
            primary_docs: Primary reranked documents.
            fallback_docs: Fallback reranked documents.

        Returns:
            Deduplicated merged document list.
        """
        merged = list(primary_docs)
        seen: set[tuple[str, str]] = {
            (document.page_content[:250], str(document.metadata)) for document in merged
        }

        for document in fallback_docs:
            key = (document.page_content[:250], str(document.metadata))
            if key in seen:
                continue
            seen.add(key)
            merged.append(document)

        return merged

    def _collect_candidates(
        self,
        query: str,
        source_document: Path | None,
    ) -> list[Document]:
        """Collect candidate documents from multi-query retrieval.

        Args:
            query: Primary query.
            source_document: Optional source PDF path used to constrain retrieval.

        Returns:
            Deduplicated candidate documents.
        """
        candidate_docs: list[Document] = []
        seen: set[tuple[str, str]] = set()
        queries = (query, *self._config.retrieval.queries)

        search_kwargs: dict[str, object] = {"k": self._config.vectorstore.top_k}
        if source_document:
            search_kwargs["filter"] = {"doc_id": str(source_document)}

        base_retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )

        for item in queries:
            for document in base_retriever.invoke(item):
                key = (document.page_content[:250], str(document.metadata))
                if key in seen:
                    continue
                seen.add(key)
                candidate_docs.append(document)
        return candidate_docs

    def _build_rerank_pool(self, candidate_docs: list[Document]) -> list[Document]:
        """Build a balanced rerank pool across priorities.

        Args:
            candidate_docs: Candidate documents from retrieval.

        Returns:
            A list of documents prioritized for reranking.
        """
        high_priority_docs = [
            document
            for document in candidate_docs
            if str(document.metadata.get("priority", "")).lower() == "high"
        ]
        medium_priority_docs = [
            document
            for document in candidate_docs
            if str(document.metadata.get("priority", "")).lower() == "medium"
        ]
        low_priority_docs = [
            document
            for document in candidate_docs
            if str(document.metadata.get("priority", "")).lower() == "low"
        ]
        unknown_priority_docs = [
            document
            for document in candidate_docs
            if str(document.metadata.get("priority", "")).lower()
            not in {"high", "medium", "low"}
        ]

        rerank_pool_size = max(
            self._config.vectorstore.rerank_top_n * 4,
            self._config.vectorstore.rerank_top_n,
        )
        rerank_pool = (
            high_priority_docs
            + medium_priority_docs
            + low_priority_docs
            + unknown_priority_docs
        )
        return rerank_pool[:rerank_pool_size]

    def _ensure_minimum_results(
        self,
        reranked_docs: list[Document],
        fallback_docs: list[Document],
    ) -> list[Document]:
        """Top up reranked results when fallback mode is enabled.

        Args:
            reranked_docs: Documents returned by the reranker.
            fallback_docs: Candidate documents from retrieval.

        Returns:
            A result list with up to `rerank_top_n` documents.
        """
        top_n = self._config.vectorstore.rerank_top_n
        if not self._config.retrieval.fallback_to_base:
            return reranked_docs[:top_n]

        final_docs = list(reranked_docs)
        seen: set[tuple[str, str]] = {
            (document.page_content[:250], str(document.metadata))
            for document in final_docs
        }

        for document in fallback_docs:
            if len(final_docs) >= top_n:
                break
            key = (document.page_content[:250], str(document.metadata))
            if key in seen:
                continue
            seen.add(key)
            final_docs.append(document)

        return final_docs[:top_n]

    def _filter_by_doc_id(
        self,
        candidate_docs: list[Document],
        source_document: Path,
    ) -> list[Document]:
        """Filter candidates to the active source document.

        Args:
            candidate_docs: Retrieved candidate documents.
            source_document: Active source PDF path.

        Returns:
            Documents whose `doc_id` matches the source path.
        """
        expected_doc_id = self._normalize_doc_id(str(source_document))
        return [
            document
            for document in candidate_docs
            if self._normalize_doc_id(str(document.metadata.get("doc_id", "")))
            == expected_doc_id
        ]

    def _normalize_doc_id(self, value: str) -> str:
        """Normalize a document path for robust equality checks.

        Args:
            value: Raw document identifier string.

        Returns:
            Normalized identifier string.
        """
        return value.replace("\\", "/").strip().lower()
