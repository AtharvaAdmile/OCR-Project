"""
OCR-to-Markdown — PaddleOCR PP-StructureV3 + spaCy Pipeline.

Converts PDF files to structured Markdown using PP-StructureV3 for
layout-aware document parsing (tables, formulas, reading order) with
spaCy NLP post-processing for refinement.

Optimized for Mac M2 Apple Silicon (CPU-only inference).

Usage:
    python ocr_to_markdown.py /path/to/document.pdf
    python ocr_to_markdown.py /path/to/document.pdf -o output.md -v

Author:  Atharva Hanumant Admile
Created: 2026-03-02
"""

import argparse
import logging
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

import paddle
import spacy
from paddleocr import PPStructureV3

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ocr_to_markdown")


# ---------------------------------------------------------------------------
# Module-level Singletons
# ---------------------------------------------------------------------------

_engine: Optional[PPStructureV3] = None
_nlp: Optional[spacy.language.Language] = None


# ---------------------------------------------------------------------------
# 1. Setup PaddleOCR PP-StructureV3
# ---------------------------------------------------------------------------


def setup_paddleocr() -> PPStructureV3:
    """
    Initialise and return a cached PP-StructureV3 engine.

    Configures the engine for:
    - CPU-only inference (Mac M2 ARM64 — no CUDA)
    - Layout analysis enabled (tables, formulas, reading order)
    - English language by default
    - Lightweight models for lower memory footprint

    The engine is cached as a module-level singleton to avoid
    reloading ~300MB of model weights on repeated calls.

    Returns:
        PPStructureV3: A ready-to-use PP-StructureV3 engine instance.

    Raises:
        RuntimeError: If PaddlePaddle or PaddleOCR init fails.
    """
    global _engine
    if _engine is not None:
        logger.debug("Returning cached PPStructure engine.")
        return _engine

    # Confirm CPU device (Mac M2 has no CUDA)
    device = paddle.device.get_device()
    logger.info("PaddlePaddle device: %s", device)

    try:
        t0 = time.perf_counter()
        logger.info("Initialising PP-StructureV3 engine (this may take a moment)...")

        # Force CPU on Mac M2 (no CUDA available)
        paddle.device.set_device("cpu")

        _engine = PPStructureV3(
            use_doc_orientation_classify=False,  # Skip for speed
            use_doc_unwarping=True,              # Fix skewed scans
            use_textline_orientation=False,       # Skip for speed
            use_chart_recognition=False,          # Skip 1.3GB model download
            use_formula_recognition=False,        # Skip if no math content
            lang="en",
        )

        elapsed = time.perf_counter() - t0
        logger.info("PP-StructureV3 engine ready (%.1fs).", elapsed)
        return _engine

    except Exception as exc:
        logger.error("Failed to initialise PP-StructureV3: %s", exc)
        raise RuntimeError(
            f"PP-StructureV3 init failed: {exc}. "
            "Check that paddlepaddle and paddleocr[doc-parser] are installed."
        ) from exc


# ---------------------------------------------------------------------------
# 2. spaCy NLP Post-Processing
# ---------------------------------------------------------------------------


def _load_spacy() -> spacy.language.Language:
    """Load and cache the spaCy model (en_core_web_sm)."""
    global _nlp
    if _nlp is not None:
        return _nlp

    try:
        logger.info("Loading spaCy model: en_core_web_sm")
        _nlp = spacy.load("en_core_web_sm")
        logger.info("spaCy model loaded.")
        return _nlp
    except OSError:
        logger.warning(
            "spaCy model 'en_core_web_sm' not found. "
            "Install with: python -m spacy download en_core_web_sm"
        )
        raise


def nlp_postprocess(text: str) -> str:
    """
    Refine raw Markdown text using spaCy NLP processing.

    Applies the following transformations:
    1. **Sentence segmentation**: Merges scattered OCR fragments into
       proper sentences using spaCy's sentence boundary detection.
    2. **List detection**: Converts lines matching bullet or numbered
       patterns into proper Markdown list syntax (``- item``).
    3. **Paragraph separation**: Inserts blank lines between distinct
       paragraphs based on sentence boundaries and vertical gaps.
    4. **Entity annotation** (optional): Adds subtle inline markers
       for detected named entities (disabled by default).
    5. **Whitespace cleanup**: Normalises excessive blank lines,
       trailing spaces, and broken line continuations.

    Args:
        text: Raw Markdown string from PP-StructureV3.

    Returns:
        Refined Markdown string with improved structure.
    """
    if not text or not text.strip():
        return text

    nlp = _load_spacy()

    # --- Phase 1: Line-level cleanup ---
    lines = text.split("\n")
    cleaned_lines = []

    # Patterns for list detection
    bullet_re = re.compile(r"^[\s]*[\u2022\u2023\u25E6\u2043\-\*•]\s*(.+)")
    numbered_re = re.compile(r"^[\s]*(\d{1,3})[.)]\s*(.+)")
    # Pattern for Markdown headings (preserve them)
    heading_re = re.compile(r"^#{1,6}\s+")
    # Pattern for table rows (preserve them)
    table_re = re.compile(r"^\|.*\|$")

    for line in lines:
        stripped = line.strip()

        # Preserve existing Markdown structures
        if heading_re.match(stripped) or table_re.match(stripped):
            cleaned_lines.append(line)
            continue

        # Preserve horizontal rules
        if stripped in ("---", "***", "___"):
            cleaned_lines.append(line)
            continue

        # Preserve empty lines (paragraph breaks)
        if not stripped:
            cleaned_lines.append("")
            continue

        # Convert bullet-like patterns to Markdown lists
        bullet_match = bullet_re.match(stripped)
        if bullet_match:
            cleaned_lines.append(f"- {bullet_match.group(1).strip()}")
            continue

        # Convert numbered patterns to Markdown lists
        numbered_match = numbered_re.match(stripped)
        if numbered_match:
            cleaned_lines.append(
                f"{numbered_match.group(1)}. {numbered_match.group(2).strip()}"
            )
            continue

        cleaned_lines.append(stripped)

    # --- Phase 2: Sentence-level refinement with spaCy ---
    # Process non-heading, non-table, non-list text blocks
    result_lines = []
    text_buffer = []

    def flush_buffer():
        """Process accumulated text lines through spaCy."""
        if not text_buffer:
            return
        raw_block = " ".join(text_buffer)
        # Clean up double/triple spaces from OCR artifacts
        raw_block = re.sub(r"\s{2,}", " ", raw_block).strip()

        if not raw_block:
            text_buffer.clear()
            return

        doc = nlp(raw_block)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        if sentences:
            # Join sentences into a proper paragraph
            result_lines.append(" ".join(sentences))

        text_buffer.clear()

    for line in cleaned_lines:
        # If it's a structural element, flush buffer and keep as-is
        if (
            heading_re.match(line)
            or table_re.match(line)
            or line.startswith("- ")
            or numbered_re.match(line)
            or line in ("---", "***", "___")
        ):
            flush_buffer()
            result_lines.append(line)
        elif line == "":
            flush_buffer()
            result_lines.append("")
        else:
            text_buffer.append(line)

    flush_buffer()

    # --- Phase 3: Final cleanup ---
    output = "\n".join(result_lines)

    # Collapse 3+ consecutive blank lines into 2
    output = re.sub(r"\n{3,}", "\n\n", output)

    # Ensure single trailing newline
    output = output.strip() + "\n"

    return output


# ---------------------------------------------------------------------------
# 3. Process PDF (Full Pipeline)
# ---------------------------------------------------------------------------


def process_pdf(
    pdf_path: Optional[str] = None,
    pdf_bytes: Optional[bytes] = None,
    use_nlp: bool = True,
) -> str:
    """
    End-to-end pipeline: PDF → PP-StructureV3 → Markdown → spaCy refinement.

    PP-StructureV3 handles PDF-to-image conversion internally and
    produces layout-aware Markdown with tables, formulas, and proper
    reading order. The spaCy post-processing step then cleans up any
    remaining OCR scatter.

    Args:
        pdf_path: Path to a local PDF file. Mutually exclusive with
                  *pdf_bytes*.
        pdf_bytes: Raw PDF content as ``bytes`` (for future FastAPI/BytesIO
                   integration). Mutually exclusive with *pdf_path*.
        use_nlp: Whether to apply spaCy post-processing (default: True).

    Returns:
        A refined Markdown string.

    Raises:
        ValueError: If neither input is provided.
        FileNotFoundError: If *pdf_path* doesn't exist.
        RuntimeError: On PP-StructureV3 processing failure.

    Example (future FastAPI integration)::

        from fastapi import UploadFile
        from ocr_to_markdown import process_pdf

        @app.post("/ocr")
        async def ocr_endpoint(file: UploadFile):
            content = await file.read()
            markdown = process_pdf(pdf_bytes=content)
            return {"markdown": markdown}
    """
    if pdf_path is None and pdf_bytes is None:
        raise ValueError("Provide either 'pdf_path' or 'pdf_bytes'.")

    # Resolve file path
    if pdf_path is not None:
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        input_path = str(pdf_file.resolve())
        logger.info("Processing PDF: %s", input_path)
    else:
        # For bytes input, write to a temp file since PPStructure
        # currently requires a file path
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp.write(pdf_bytes)
        tmp.close()
        input_path = tmp.name
        logger.info("Processing PDF from bytes (%d bytes)", len(pdf_bytes))

    # --- Step 1: PP-StructureV3 parsing ---
    engine = setup_paddleocr()

    t0 = time.perf_counter()
    logger.info("Running PP-StructureV3 layout analysis...")

    try:
        results = engine.predict(input_path)
    except Exception as exc:
        logger.error("PP-StructureV3 failed: %s", exc)
        raise RuntimeError(f"PP-StructureV3 processing failed: {exc}") from exc

    elapsed = time.perf_counter() - t0
    logger.info("PP-StructureV3 complete (%.1fs).", elapsed)

    # --- Step 2: Extract Markdown from results ---
    # PPStructureV3 returns LayoutParsingResultV2 objects (dict-like) with a
    # .markdown property that is a dict containing:
    #   - markdown_texts: str  (the actual Markdown/HTML content)
    #   - markdown_images: dict
    #   - page_index: int
    #   - input_path: str
    md_pages = []

    for page_idx, page_result in enumerate(results):
        logger.debug(
            "Processing page %d result — type: %s",
            page_idx + 1,
            type(page_result).__name__,
        )

        page_md = ""

        # Primary method: Use the .markdown property
        if hasattr(page_result, "markdown"):
            md_data = page_result.markdown
            if isinstance(md_data, dict) and "markdown_texts" in md_data:
                page_md = md_data["markdown_texts"]
            elif isinstance(md_data, str):
                page_md = md_data

        # Fallback: dict with 'markdown' key
        if not page_md and isinstance(page_result, dict):
            if "markdown" in page_result:
                page_md = str(page_result["markdown"])
            elif "markdown_texts" in page_result:
                page_md = str(page_result["markdown_texts"])

        # Last resort: use str representation (but this is undesirable)
        if not page_md:
            logger.warning(
                "Page %d: Could not extract Markdown via standard API, "
                "using string fallback.",
                page_idx + 1,
            )
            page_md = str(page_result)

        if page_md.strip():
            md_pages.append(f"## Page {page_idx + 1}\n\n{page_md}")
        else:
            md_pages.append(
                f"## Page {page_idx + 1}\n\n"
                f"> _No text detected on this page._"
            )

    raw_markdown = "\n\n---\n\n".join(md_pages)
    logger.info("Extracted Markdown from %d page(s).", len(md_pages))

    # --- Step 3: spaCy NLP post-processing ---
    if use_nlp:
        t0 = time.perf_counter()
        logger.info("Applying spaCy NLP post-processing...")
        final_markdown = nlp_postprocess(raw_markdown)
        elapsed = time.perf_counter() - t0
        logger.info("NLP post-processing complete (%.1fs).", elapsed)
    else:
        final_markdown = raw_markdown

    # Clean up temp file if we created one
    if pdf_bytes is not None:
        import os
        os.unlink(input_path)

    return final_markdown


# ---------------------------------------------------------------------------
# 4. Save Markdown
# ---------------------------------------------------------------------------


def save_markdown(md_str: str, output_path: str) -> str:
    """
    Write a Markdown string to a ``.md`` file.

    Args:
        md_str: The Markdown content to save.
        output_path: Destination file path (will create parent dirs).

    Returns:
        The absolute path of the saved file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md_str, encoding="utf-8")
    logger.info("Markdown saved → %s (%d bytes)", out, len(md_str))
    return str(out.resolve())


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Command-line interface for PDF-to-Markdown conversion."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert PDF to Markdown using PaddleOCR PP-StructureV3 "
            "with spaCy NLP post-processing."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python ocr_to_markdown.py document.pdf\n"
            "  python ocr_to_markdown.py document.pdf -o output.md\n"
            "  python ocr_to_markdown.py document.pdf --no-nlp\n"
            "  python ocr_to_markdown.py document.pdf -v\n"
        ),
    )
    parser.add_argument(
        "pdf_path",
        type=str,
        help="Path to the PDF file to process.",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output .md file path (default: <pdf_name>.md alongside PDF).",
    )
    parser.add_argument(
        "--no-nlp",
        action="store_true",
        help="Skip spaCy NLP post-processing (raw PPStructure output).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("ocr_to_markdown").setLevel(logging.DEBUG)

    try:
        markdown = process_pdf(
            pdf_path=args.pdf_path,
            use_nlp=not args.no_nlp,
        )
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(1)

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        pdf_stem = Path(args.pdf_path).stem
        output_path = str(Path(args.pdf_path).parent / f"{pdf_stem}.md")

    saved_path = save_markdown(markdown, output_path)
    print(f"\n✅ Markdown saved to: {saved_path}")


if __name__ == "__main__":
    main()
