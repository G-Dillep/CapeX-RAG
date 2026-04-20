"""Vector store indexing utilities for CAPEX extraction."""

from __future__ import annotations

import os
from itertools import islice
from typing import Iterable, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from .config import EmbeddingConfig, VectorStoreConfig


class EmbeddingFactory:
    """Factory for creating embedding models."""

    def __init__(self, config: EmbeddingConfig) -> None:
        """Initialize the factory.

        Args:
            config: Embedding configuration.
        """
        self._config = config

    def create(self) -> HuggingFaceEmbeddings:
        """Create the configured embedding model.

        Returns:
            A configured Hugging Face embeddings instance.
        """
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if hf_token:
            # Keep both aliases set so downstream HF clients stay authenticated.
            os.environ.setdefault("HF_TOKEN", hf_token)
            os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", hf_token)

        model_kwargs: dict[str, str] = {}
        if hf_token:
            model_kwargs["token"] = hf_token

        return HuggingFaceEmbeddings(
            model_name=self._config.model_name,
            model_kwargs=model_kwargs,
            encode_kwargs={"normalize_embeddings": self._config.normalize_embeddings},
        )


class CapexVectorStoreBuilder:
    """Build and populate the Chroma vector store."""

    def __init__(
        self,
        vectorstore_config: VectorStoreConfig,
        embedding_config: EmbeddingConfig,
    ) -> None:
        """Initialize the vector store builder.

        Args:
            vectorstore_config: Vector store configuration.
            embedding_config: Embedding configuration.
        """
        self._config = vectorstore_config
        self._embeddings = EmbeddingFactory(embedding_config).create()

    def build(self, documents: Sequence[Document]) -> Chroma:
        """Create and populate a Chroma collection.

        Args:
            documents: Chunks to store in Chroma.

        Returns:
            The populated vector store.
        """
        vectorstore = Chroma(
            collection_name=self._config.collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(self._config.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

        for batch in self._batched(documents, self._config.batch_size):
            vectorstore.add_texts(
                texts=[document.page_content for document in batch],
                metadatas=[document.metadata for document in batch],
            )

        return vectorstore

    def _batched(
        self,
        documents: Sequence[Document],
        batch_size: int,
    ) -> Iterable[list[Document]]:
        """Yield the input documents in fixed-size batches.

        Args:
            documents: Source documents.
            batch_size: Number of documents per batch.

        Yields:
            Lists of documents.
        """
        iterator = iter(documents)
        while batch := list(islice(iterator, batch_size)):
            yield batch
