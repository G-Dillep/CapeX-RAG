"""Application entrypoint for the CAPEX extraction pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

from capex_rag import CapexPipeline, PipelineConfig

# Set this path directly if you want to run the script without command-line args.
DEFAULT_PDF_PATH = "Data/TR-Elkview-2023TR.pdf"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Extract CAPEX data from mining PDFs using LangChain.",
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=DEFAULT_PDF_PATH,
        help="Path to the source PDF.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for markdown and JSON artifacts.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    return parser


def configure_logging(level: str) -> None:
    """Configure application logging.

    Args:
        level: Logging level name.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for logger_name in (
        "httpx",
        "httpcore",
        "huggingface_hub",
        "transformers",
        "sentence_transformers",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def main() -> None:
    """Run the CAPEX extraction pipeline.

    Raises:
        FileNotFoundError: If the source PDF does not exist.
        ValueError: If the input file type or environment values are invalid.
    """
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)

    logger = logging.getLogger(__name__)
    logger.info("Loading configuration from environment")
    config = PipelineConfig.from_env()
    pipeline = CapexPipeline(config)

    output_dir = (
        Path(args.output_dir) if args.output_dir else config.document.output_directory
    )

    logger.info("Running pipeline for %s", args.pdf_path)
    result = pipeline.run(Path(args.pdf_path), output_dir)
    print(result.to_json())


if __name__ == "__main__":
    main()
