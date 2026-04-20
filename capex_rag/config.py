"""Configuration objects for the CAPEX extraction pipeline."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


def _split_values(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """Split a pipe-delimited environment variable into a tuple.

    Args:
        value: Raw environment value.
        default: Fallback values when the environment variable is not set.

    Returns:
        A tuple of cleaned string values.
    """
    if not value:
        return default

    items = [item.strip() for item in value.split("|")]
    return tuple(item for item in items if item)


def _env_cast(
    env_name: str,
    default: str,
    caster: Callable[[str], int | float],
) -> int | float:
    """Safely cast an environment value, falling back to a default string.

    Args:
        env_name: Environment variable name.
        default: Default value as string.
        caster: Type-casting callable.

    Returns:
        Parsed numeric value.

    Raises:
        ValueError: If neither the environment value nor default can be parsed.
    """
    raw_value = os.getenv(env_name, default)
    try:
        return caster(raw_value)
    except ValueError as error:
        raise ValueError(
            f"Invalid value for {env_name}: {raw_value!r}. Expected {caster.__name__}."
        ) from error


@dataclass(slots=True)
class EmbeddingConfig:
    """Settings for the embedding model."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize_embeddings: bool = True

    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        """Create embedding settings from environment variables.

        Returns:
            Configured embedding settings.
        """
        defaults = cls()
        return cls(
            model_name=os.getenv(
                "CAPEX_EMBEDDING_MODEL",
                defaults.model_name,
            ),
            normalize_embeddings=os.getenv("CAPEX_NORMALIZE_EMBEDDINGS", "1") != "0",
        )


@dataclass(slots=True)
class VectorStoreConfig:
    """Settings for the Chroma vector store."""

    persist_directory: Path = Path("chroma_db")
    collection_name: str = "mining_capex_documents"
    batch_size: int = 64
    top_k: int = 30
    rerank_top_n: int = 8

    @classmethod
    def from_env(cls) -> "VectorStoreConfig":
        """Create vector store settings from environment variables.

        Returns:
            Configured vector store settings.
        """
        defaults = cls()
        return cls(
            persist_directory=Path(
                os.getenv("CAPEX_CHROMA_DIR", str(defaults.persist_directory))
            ),
            collection_name=os.getenv(
                "CAPEX_COLLECTION_NAME", defaults.collection_name
            ),
            batch_size=int(
                _env_cast("CAPEX_BATCH_SIZE", str(defaults.batch_size), int)
            ),
            top_k=int(_env_cast("CAPEX_TOP_K", str(defaults.top_k), int)),
            rerank_top_n=int(
                _env_cast("CAPEX_RERANK_TOP_N", str(defaults.rerank_top_n), int)
            ),
        )


@dataclass(slots=True)
class RetrievalConfig:
    """Settings for multi-query retrieval and reranking."""

    primary_query: str = (
        "total capital expenditure and capex breakdown for mining, processing, "
        "and infrastructure"
    )
    reranker_model: str = "BAAI/bge-reranker-large"
    queries: tuple[str, ...] = field(
        default_factory=lambda: (
            "total capital expenditure",
            "capital cost breakdown mining processing infrastructure",
            "initial capex mining project",
            "sustaining capital expenditure",
            "non-sustaining capital expenditure",
            "growth capital projects",
            "capital expenditure table",
            "life of mine capital cost estimate",
            "lom capital cost estimate",
            "capital expenditures for development and equipment replacements",
        )
    )
    fallback_to_base: bool = True
    max_context_docs: int = 8

    @classmethod
    def from_env(cls) -> "RetrievalConfig":
        """Create retrieval settings from environment variables.

        Returns:
            Configured retrieval settings.
        """
        defaults = cls()
        return cls(
            primary_query=os.getenv("CAPEX_PRIMARY_QUERY", defaults.primary_query),
            reranker_model=os.getenv("CAPEX_RERANKER_MODEL", defaults.reranker_model),
            queries=_split_values(os.getenv("CAPEX_QUERIES"), defaults.queries),
            fallback_to_base=os.getenv("CAPEX_FALLBACK_TO_BASE", "1") != "0",
            max_context_docs=int(
                _env_cast("CAPEX_MAX_CONTEXT_DOCS", str(defaults.max_context_docs), int)
            ),
        )


@dataclass(slots=True)
class LLMConfig:
    """Settings for the Groq-hosted extraction model."""

    model: str = "qwen/qwen3-32b"
    temperature: float = 0.0
    max_tokens: int | None = None
    reasoning_format: str = "parsed"
    timeout: float | None = None
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Create LLM settings from environment variables.

        Returns:
            Configured LLM settings.
        """
        defaults = cls()
        max_tokens = os.getenv("CAPEX_LLM_MAX_TOKENS")
        timeout = os.getenv("CAPEX_LLM_TIMEOUT")

        return cls(
            model=os.getenv("CAPEX_GROQ_MODEL", defaults.model),
            temperature=float(
                _env_cast("CAPEX_LLM_TEMPERATURE", str(defaults.temperature), float)
            ),
            max_tokens=int(max_tokens) if max_tokens else defaults.max_tokens,
            reasoning_format=os.getenv(
                "CAPEX_LLM_REASONING_FORMAT",
                defaults.reasoning_format,
            ),
            timeout=float(timeout) if timeout else defaults.timeout,
            max_retries=int(
                _env_cast("CAPEX_LLM_MAX_RETRIES", str(defaults.max_retries), int)
            ),
        )


@dataclass(slots=True)
class DocumentProcessingConfig:
    """Settings for document loading and markdown chunking."""

    mode: str = "page"
    chunk_size: int = 500
    chunk_overlap: int = 100
    output_directory: Path = Path("Data/extracted_markdown")

    @classmethod
    def from_env(cls) -> "DocumentProcessingConfig":
        """Create document processing settings from environment variables.

        Returns:
            Configured document processing settings.
        """
        defaults = cls()
        return cls(
            mode=os.getenv("CAPEX_PDF_MODE", defaults.mode),
            chunk_size=int(
                _env_cast("CAPEX_CHUNK_SIZE", str(defaults.chunk_size), int)
            ),
            chunk_overlap=int(
                _env_cast("CAPEX_CHUNK_OVERLAP", str(defaults.chunk_overlap), int)
            ),
            output_directory=Path(
                os.getenv("CAPEX_OUTPUT_DIR", str(defaults.output_directory))
            ),
        )


@dataclass(slots=True)
class PipelineConfig:
    """Aggregate configuration for the complete CAPEX pipeline."""

    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vectorstore: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    document: DocumentProcessingConfig = field(default_factory=DocumentProcessingConfig)

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Create a pipeline configuration from environment variables.

        Returns:
            Fully populated pipeline configuration.
        """
        return cls(
            embedding=EmbeddingConfig.from_env(),
            vectorstore=VectorStoreConfig.from_env(),
            retrieval=RetrievalConfig.from_env(),
            llm=LLMConfig.from_env(),
            document=DocumentProcessingConfig.from_env(),
        )
