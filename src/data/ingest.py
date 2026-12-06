"""
Data Ingestion Module (Optimized with PyMuPDF + PaddleOCR)

Handles:
- PDF text extraction with PyMuPDF (10-20x faster than pypdf)
- Table extraction with dot-leader and coverage-guard logic
- Image OCR with PaddleOCR (CPU-efficient)
- PowerPoint parsing
- Semantic chunking with overlap
- Metadata extraction
"""

import importlib.metadata
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import warnings

import pymupdf as fitz  # PyMuPDF (modern API)
import numpy as np
from pptx import Presentation
from paddleocr import PaddleOCR
from PIL import Image

# Suppress harmless libpng warnings about iCCP/sRGB profiles
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

logger = logging.getLogger(__name__)


# Initialize PaddleOCR once (models cached after first run)
_ocr_engine = None


def _get_ocr_engine():
    """Lazy-load PaddleOCR engine (models auto-download on first use)."""
    global _ocr_engine
    if _ocr_engine is None:
        logger.info("Initializing PaddleOCR (downloading models if needed)...")
        _ocr_engine = PaddleOCR(use_textline_orientation=True, lang="en")
    return _ocr_engine


def _is_decorative_image(pix) -> bool:
    """
    Filter out decorative elements (line breaks, thin borders, blank images).

    Rules:
    - Skip if area < 2500 pixels (50x50 minimum, but enforced by area)
    - Skip if either dimension < 10 pixels (catches thin lines/borders)
    - Skip if extreme aspect ratio > 10:1 (catches horizontal/vertical rule lines)
    - Skip if image is > 95% white/blank (histogram analysis)

    Args:
        pix: Pixmap object from PyMuPDF

    Returns:
        True if image should be skipped (decorative), False if content
    """
    # Rule 1: Minimum area (2500 pixels ≈ 50x50)
    area = pix.width * pix.height
    if area < 2500:
        return True

    # Rule 2: Minimum dimension (skip if either side < 10 pixels)
    if pix.width < 10 or pix.height < 10:
        return True

    # Rule 3: Extreme aspect ratio (> 10:1 indicates line/border)
    aspect_ratio = max(pix.width, pix.height) / min(pix.width, pix.height)
    if aspect_ratio > 10:
        return True

    # Rule 4: Mostly blank/white image (histogram-based)
    try:
        # Convert pixmap to PIL Image for histogram analysis
        import io

        img_bytes = pix.tobytes("ppm")
        from PIL import Image as PILImage

        img = PILImage.open(io.BytesIO(img_bytes))

        # For RGB or RGBA, check if > 95% white
        if img.mode in ("RGB", "RGBA"):
            pixels = list(img.getdata())
            white_count = sum(
                1 for p in pixels if (p[0] > 240 and p[1] > 240 and p[2] > 240)
            )
            white_ratio = white_count / len(pixels)
            if white_ratio > 0.95:
                return True
    except Exception:
        # If histogram check fails, don't block the image
        pass

    return False


def _is_uniform_colour(pix) -> bool:
    """True if every pixel is identical (all black, all white or one flat colour)."""
    try:
        pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(-1, pix.n)
    except ValueError:
        return False
    if pixels.shape[0] == 0:
        return True

    first = pixels[0]
    # Real images usually differ within the first rows, so check those before all pixels
    head = pixels[: pix.width * 4]
    return bool((head == first).all() and (pixels == first).all())


def _is_fully_transparent(doc, smask_xref: int) -> bool:
    """True if the image's soft mask makes every pixel invisible."""
    try:
        samples = fitz.Pixmap(doc, smask_xref).samples
    except Exception:
        return False
    return samples.count(0) == len(samples)


def _image_skip_reason(pix) -> Optional[str]:
    """Why an extracted image should not be kept ('blank' or 'decorative'), else None."""
    if _is_uniform_colour(pix):
        return "blank"
    if _is_decorative_image(pix):
        return "decorative"
    return None


def _png_is_blank(img) -> bool:
    """Same check for an image already saved to disk: one flat colour or fully transparent."""
    pixels = np.asarray(img.convert("RGBA")).reshape(-1, 4)
    if pixels.shape[0] == 0:
        return True
    return bool((pixels[:, 3] == 0).all() or (pixels == pixels[0]).all())


def _natural_key(name: str) -> list:
    """Sort key so that img_2 comes before img_10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _load_existing_images(
    images_dir: Path,
    name_pattern: str,
    page_key: str,
    skipped: Optional[list] = None,
) -> list:
    """Rebuild image_elements from PNGs saved by an earlier parse run.

    name_pattern must capture the page/slide number as its first group. Blank images
    saved by earlier runs are left out and, if `skipped` is given, listed there.
    """
    if not images_dir.is_dir():
        return []

    found = []
    for png in images_dir.glob("*.png"):
        match = re.fullmatch(name_pattern, png.name)
        if match:
            found.append((int(match.group(1)), _natural_key(png.name), png))

    elements = []
    for page, _, png in sorted(found):
        try:
            with Image.open(png) as img:
                width, height = img.size
                blank = _png_is_blank(img)
        except OSError as e:
            # Empty or truncated file from an interrupted run: re-extract the whole PDF
            logger.warning(f"Unreadable cached image {png} ({e}); re-extracting")
            return []

        if blank:
            if skipped is not None:
                skipped.append(
                    {"page": page, "width": width, "height": height, "reason": "blank"}
                )
            continue

        elements.append(
            {
                page_key: page,
                "image_path": str(png),
                "width": width,
                "height": height,
            }
        )
    return elements


def _table_rows(raw_rows, min_rows: int = 3, min_filled_rows: float = 0.75) -> list:
    """Turn raw table cells into one text line per row, or [] if this is not a real table.

    Empty cells and repeats from merged cells are dropped. Tables of contents (dot
    leaders) and grids where many rows are empty, which layout boxes often produce,
    are rejected. Cell fill is not used: merged cells leave real tables 80% empty.
    """
    filled = sum(1 for r in raw_rows if any((c or "").strip() for c in r))
    if not raw_rows or filled / len(raw_rows) < min_filled_rows:
        return []

    rows = []
    for raw in raw_rows:
        cells = []
        for cell in raw:
            cell = " ".join((cell or "").split())
            if cell and (not cells or cells[-1] != cell):
                cells.append(cell)
        if cells:
            rows.append(" | ".join(cells))

    if len(rows) < min_rows or any(re.search(r"\.{5,}|(\. ){5,}", r) for r in rows):
        return []
    return rows


# PyMuPDF 2.x runs an ONNX layout model per page unless told not to: ~6x slower, and
# it returns no table when the model sees none, dropping ruled tables. 1.x lacks the option.
_find_tables_kwargs = {"use_layout": False}


def _find_tables(page) -> list:
    global _find_tables_kwargs
    try:
        return page.find_tables(**_find_tables_kwargs).tables
    except TypeError:
        _find_tables_kwargs = {}
        return page.find_tables().tables


def _pdf_page_tables(page) -> list:
    """Real (ruled) tables on a PDF page, each as a list of row strings."""
    try:
        found = _find_tables(page)
    except Exception as e:
        logger.warning(f"Table detection failed on page {page.number + 1}: {e}")
        return []

    tables = []
    for table in found:
        if table.row_count < 3 or table.col_count < 2:
            continue
        rows = _table_rows(table.extract())
        if rows:
            tables.append(rows)
    return tables


TABLE_CACHE_NAME = "tables.json"
TABLE_CACHE_VERSION = 2  # bump when table detection or filtering rules change


def _load_cached_tables(cache_path: Path, pdf_path: str) -> Optional[list]:
    """Tables saved by an earlier run, or None if missing, stale or unreadable."""
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        stat = Path(pdf_path).stat()
    except (OSError, ValueError):
        return None
    if (
        data.get("version") != TABLE_CACHE_VERSION
        or data.get("pdf_size") != stat.st_size
        or data.get("pdf_mtime") != stat.st_mtime
    ):
        return None
    return data.get("tables")


def _save_cached_tables(cache_path: Path, pdf_path: str, tables: list) -> None:
    stat = Path(pdf_path).stat()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "version": TABLE_CACHE_VERSION,
                "pdf_size": stat.st_size,
                "pdf_mtime": stat.st_mtime,
                "tables": tables,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def parse_pdf(filepath: str, output_images_dir: Optional[str] = None) -> dict:
    """
    Extract text, tables, and images from PDF using PyMuPDF (fitz).

    ~10-20x faster than pypdf for structured documents.

    Tables are real ruled tables found by PyMuPDF (at least 3 rows and 2 columns),
    not tables of contents.

    Image filtering removes:
    - Decorative elements (line breaks, thin borders)
    - Blank images: one flat colour (all black, all white, ...) or fully transparent
    - Mostly-white images
    - Extreme aspect ratios (> 10:1)
    - Very small images (< 2500 pixels area)

    Args:
        filepath: Path to PDF file
        output_images_dir: Directory to save extracted images (optional)

    Returns:
        dict: {
            'text_elements': [{'page': int, 'text': str, 'bbox': tuple}],
            'table_elements': [{'page': int, 'rows': [str]}],
            'image_elements': [{'page': int, 'image_path': str, 'bbox': tuple, 'width': int, 'height': int}],
            'skipped_images': [{'page': int, 'width': int, 'height': int, 'reason': str}]
        }
    """
    result = {
        "text_elements": [],
        "table_elements": [],
        "image_elements": [],
        "skipped_images": [],
    }

    try:
        doc = fitz.open(filepath)
        pdf_stem = Path(filepath).stem

        # Use provided output directory or default to raw folder
        if output_images_dir:
            extracted_images_dir = Path(output_images_dir) / pdf_stem
        else:
            extracted_images_dir = Path(filepath).parent / f"{pdf_stem}_images"

        # A PDF with no kept images has no folder, so those are simply re-scanned
        existing_images = _load_existing_images(
            extracted_images_dir,
            r"page_(\d+)_img_\d+\.png",
            "page",
            skipped=result["skipped_images"],
        )
        reuse_images = bool(existing_images)
        if reuse_images:
            result["image_elements"].extend(existing_images)
            logger.info(
                f"Reusing {len(existing_images)} previously extracted images for {pdf_stem}"
            )
        else:
            # Nothing reusable (no folder, or only blank images): extract from the PDF
            result["skipped_images"].clear()

        # Table detection is the slowest step, so its result is kept next to the images
        table_cache = extracted_images_dir / TABLE_CACHE_NAME
        cached_tables = _load_cached_tables(table_cache, filepath)
        if cached_tables is not None:
            result["table_elements"].extend(cached_tables)
        elif len(doc) > 50:
            print(
                f"  detecting tables in {len(doc)} pages (slow once, cached afterwards)",
                flush=True,
            )

        for page_num, page in enumerate(doc):
            # Extract text
            text = page.get_text()
            if text.strip():
                result["text_elements"].append(
                    {
                        "page": page_num + 1,
                        "text": text,
                        "bbox": (0, 0, page.rect.width, page.rect.height),
                    }
                )

            # Extract tables
            if cached_tables is None:
                for rows in _pdf_page_tables(page):
                    result["table_elements"].append(
                        {"page": page_num + 1, "rows": rows}
                    )

            # Extract images
            image_list = [] if reuse_images else page.get_images(full=True)
            for img_index, img_info in enumerate(image_list):
                xref, smask_xref = img_info[0], img_info[1]
                img_path = (
                    extracted_images_dir / f"page_{page_num + 1}_img_{img_index}.png"
                )

                # A fully transparent image is invisible on the page, whatever its pixels are
                if smask_xref and _is_fully_transparent(doc, smask_xref):
                    result["skipped_images"].append(
                        {
                            "page": page_num + 1,
                            "width": img_info[2],
                            "height": img_info[3],
                            "reason": "transparent",
                        }
                    )
                    continue

                try:
                    pix = fitz.Pixmap(doc, xref)

                    # PNG only holds gray/RGB; CMYK and DeviceN images must be converted
                    if pix.colorspace is None or pix.colorspace.name not in (
                        "DeviceGray",
                        "DeviceRGB",
                    ):
                        pix = fitz.Pixmap(fitz.csRGB, pix)

                    # Skip blank and decorative elements
                    reason = _image_skip_reason(pix)
                    if reason:
                        result["skipped_images"].append(
                            {
                                "page": page_num + 1,
                                "width": pix.width,
                                "height": pix.height,
                                "reason": reason,
                            }
                        )
                        pix = None
                        continue

                    extracted_images_dir.mkdir(parents=True, exist_ok=True)
                    pix.save(str(img_path))
                except Exception as e:
                    # One bad image must not fail the whole document
                    logger.warning(
                        f"Skipping image {img_index} on page {page_num + 1} of {pdf_stem}: {e}"
                    )
                    img_path.unlink(missing_ok=True)
                    continue

                result["image_elements"].append(
                    {
                        "page": page_num + 1,
                        "image_path": str(img_path),
                        "bbox": (
                            img_info[1]
                            if len(img_info) > 1
                            else (0, 0, pix.width, pix.height)
                        ),
                        "width": pix.width,
                        "height": pix.height,
                    }
                )

                pix = None

        doc.close()
        if cached_tables is None:
            _save_cached_tables(table_cache, filepath, result["table_elements"])
        logger.info(
            f"Extracted from {filepath}: {len(result['text_elements'])} text, "
            f"{len(result['image_elements'])} images (decorative elements filtered)"
        )

    except Exception as e:
        logger.error(f"Error parsing PDF {filepath}: {e}")
        raise

    return result


def parse_pptx(filepath: str, output_images_dir: Optional[str] = None) -> dict:
    """
    Extract slides, text, and embedded images from PowerPoint.

    Args:
        filepath: Path to PPTX file
        output_images_dir: Directory to save extracted images (optional)

    Returns:
        dict (same shape as parse_pdf, with page = slide number): {
            'text_elements': [{'page': int, 'text': str}],
            'table_elements': [{'page': int, 'rows': [str]}],
            'image_elements': [{'page': int, 'image_path': str, 'width': int, 'height': int}]
        }
    """
    result = {
        "text_elements": [],
        "table_elements": [],
        "image_elements": [],
        "skipped_images": [],
    }

    try:
        prs = Presentation(filepath)
        pptx_stem = Path(filepath).stem

        # Use provided output directory or default to raw folder
        if output_images_dir:
            extracted_images_dir = Path(output_images_dir) / pptx_stem
        else:
            extracted_images_dir = Path(filepath).parent / f"{pptx_stem}_images"

        existing_images = _load_existing_images(
            extracted_images_dir,
            r"slide_(\d+)_.+\.png",
            "page",
            skipped=result["skipped_images"],
        )
        reuse_images = bool(existing_images)
        if reuse_images:
            result["image_elements"].extend(existing_images)
            logger.info(
                f"Reusing {len(existing_images)} previously extracted images for {pptx_stem}"
            )

        for slide_num, slide in enumerate(prs.slides):
            slide_text = []
            slide_img_count = 0

            # Extract text from shapes
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text)

                # Row text also stays in the slide text so text questions still find it
                if getattr(shape, "has_table", False):
                    raw_rows = [
                        [cell.text for cell in row.cells] for row in shape.table.rows
                    ]
                    rows = _table_rows(raw_rows)
                    if rows:
                        result["table_elements"].append(
                            {"page": slide_num + 1, "rows": rows}
                        )
                    for row in shape.table.rows:
                        row_text = "\t".join(cell.text.strip() for cell in row.cells)
                        if row_text.strip():
                            slide_text.append(row_text)

                # Extract images
                if not reuse_images and shape.shape_type == 13:  # Picture shape type
                    image = shape.image
                    extracted_images_dir.mkdir(parents=True, exist_ok=True)
                    # Index keeps same-named shapes on one slide from overwriting each other
                    safe_name = re.sub(r"[^\w\- ]", "_", shape.name)
                    img_path = (
                        extracted_images_dir
                        / f"slide_{slide_num + 1}_{slide_img_count}_{safe_name}.png"
                    )
                    slide_img_count += 1

                    with open(img_path, "wb") as f:
                        f.write(image.blob)

                    width = image.size[0] if hasattr(image, "size") else 0
                    height = image.size[1] if hasattr(image, "size") else 0

                    # Pictures are saved unfiltered, so drop blank ones after decoding
                    try:
                        with Image.open(img_path) as saved:
                            blank = _png_is_blank(saved)
                    except Exception:
                        blank = False
                    if blank:
                        img_path.unlink(missing_ok=True)
                        result["skipped_images"].append(
                            {
                                "page": slide_num + 1,
                                "width": width,
                                "height": height,
                                "reason": "blank",
                            }
                        )
                        continue

                    result["image_elements"].append(
                        {
                            "page": slide_num + 1,
                            "image_path": str(img_path),
                            "width": width,
                            "height": height,
                        }
                    )

            if slide_text:
                result["text_elements"].append(
                    {"page": slide_num + 1, "text": "\n".join(slide_text)}
                )

        logger.info(
            f"Extracted from {filepath}: {len(result['text_elements'])} slides with text, "
            f"{len(result['image_elements'])} images"
        )

    except Exception as e:
        logger.error(f"Error parsing PPTX {filepath}: {e}")
        raise

    return result


def extract_text_from_image(image_path: str) -> str:
    """
    Extract text from image using PaddleOCR (CPU-efficient).

    ~2-5x faster than EasyOCR on CPU with similar accuracy.

    Args:
        image_path: Path to image file

    Returns:
        str: Extracted text
    """
    try:
        ocr = _get_ocr_engine()
        result = ocr.predict(image_path)

        # PaddleOCR returns list of list of tuples: [([x1,y1,x2,y2,x3,y3,x4,y4], (text, confidence))]
        text_lines = []
        for line in result:
            if line:
                for detection in line:
                    text, confidence = detection[1]
                    if confidence > 0.3:  # Filter low-confidence detections
                        text_lines.append(text)

        extracted_text = "\n".join(text_lines)
        logger.debug(f"OCR extracted {len(text_lines)} lines from {image_path}")
        return extracted_text

    except Exception as e:
        # Log at debug level only (PaddleOCR backend issues are common on Windows/certain hardware)
        # Images are still preserved for future OCR attempts or visual embeddings
        logger.debug(f"OCR failed for {image_path}: {type(e).__name__}")
        return ""


def _detect_table_rows(text: str) -> list:
    """
    Detect table rows using heuristics:
    - Multiple spaces/tabs separate columns
    - Dot-leaders (...) indicate table of contents
    - Return list of rows (list of cells)
    """
    lines = text.strip().split("\n")
    rows = []

    for line in lines:
        # Skip empty lines
        if not line.strip():
            continue

        # Detect dot-leaders or multiple spaces
        if "." * 3 in line or "  " in line or "\t" in line:
            # Split on multiple spaces, tabs, or dot-leaders
            cells = re.split(r"(\s{2,}|\t|\.{3,})", line)
            cells = [
                c.strip() for c in cells if c.strip() and not re.match(r"^[\s.]+$", c)
            ]
            if len(cells) >= 2:  # Valid row has at least 2 columns
                rows.append(cells)

    return rows


def extract_tables(text: str, min_rows: int = 6) -> list:
    """
    Extract tables from text with coverage-guard logic.

    Coverage guard: If fewer than min_rows pass as table rows,
    treat entire text as prose (don't force table parsing).

    Args:
        text: Text content to parse
        min_rows: Minimum rows required to consider as valid table (default 6)

    Returns:
        list: [{'type': 'table', 'rows': [[cell1, cell2, ...]], 'coverage': float}]
              or [{'type': 'text', 'text': text}] if coverage guard triggers
    """
    rows = _detect_table_rows(text)

    # Coverage guard: requires >= min_rows to be considered a table
    if len(rows) < min_rows:
        # Fallback to text parsing
        return [{"type": "text", "text": text}]

    # Calculate coverage (fraction of lines that parsed as valid rows)
    total_lines = len([l for l in text.split("\n") if l.strip()])
    coverage = len(rows) / max(total_lines, 1)

    if coverage < 0.5:  # Less than 50% valid rows -> treat as prose
        return [{"type": "text", "text": text}]

    return [{"type": "table", "rows": rows, "coverage": coverage}]


def chunk_semantically(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    """
    Split text into semantic chunks with overlap.

    Args:
        text: Text to chunk
        chunk_size: Target chunk size in characters (default 500)
        overlap: Overlap between consecutive chunks (default 100)

    Returns:
        list: [{'text': str, 'start_char': int, 'end_char': int}]
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Only snap to a sentence boundary in the back half, to avoid tiny chunks
        if end < text_len:
            last_period = text.rfind(".", start + chunk_size // 2, end)
            if last_period != -1:
                end = last_period + 1

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({"text": chunk_text, "start_char": start, "end_char": end})

        if end >= text_len:
            break

        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


def generate_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate unique chunk ID."""
    return f"{document_id}_chunk_{chunk_index:04d}"


def ingest_document(
    filepath: str,
    document_id: str,
    document_title: Optional[str] = None,
    document_type: str = "unknown",
    topic: Optional[str] = None,
    chunk_size: int = 500,
    overlap: int = 100,
    extracted_images_root: Optional[str] = None,
) -> list:
    """
    Complete ingestion pipeline for a single document.

    Args:
        filepath: Path to document (PDF or PPTX)
        document_id: Unique document identifier
        document_title: Human-readable document title
        document_type: Type of document (pdf, pptx, etc.)
        topic: Domain topic/category
        chunk_size: Character-based chunk size
        overlap: Character overlap between chunks
        extracted_images_root: Root directory for extracted images (optional, should be passed from config)

    Returns:
        list: Fully-processed chunks matching schema:
              [{
                'chunk_id': str,
                'document_id': str,
                'document_title': str,
                'document_type': str,
                'topic': str,
                'page': int,
                'modality': str (text/table/image),
                'text': str,
                'table_path': Optional[str],
                'image_path': Optional[str],
                'sensitivity': str
              }]
    """
    chunks = []
    chunk_index = 0

    if not document_title:
        document_title = Path(filepath).stem

    # Create output directory for images if needed
    if extracted_images_root is None:
        # Note: extracted_images_root should be passed from config
        # Fallback to config-based default for compatibility
        output_images_root = Path("data/processed/extracted_images")
    else:
        output_images_root = Path(extracted_images_root)
    output_images_root.mkdir(parents=True, exist_ok=True)

    # Parse document
    if str(filepath).lower().endswith(".pdf"):
        parsed = parse_pdf(filepath, output_images_dir=str(output_images_root))
    elif str(filepath).lower().endswith(".pptx"):
        parsed = parse_pptx(filepath, output_images_dir=str(output_images_root))
    else:
        logger.warning(f"Unsupported file type: {filepath}")
        return []

    # Process text elements
    for text_elem in parsed.get("text_elements", []):
        page_num = text_elem.get("page", 1)
        text = text_elem.get("text", "")

        # Try to detect tables in the text
        extracted = extract_tables(text, min_rows=6)

        for item in extracted:
            if item["type"] == "table":
                # Store table data as JSON
                table_path = None  # Could serialize to temp file if needed
                chunk_text = json.dumps(
                    {
                        "type": "table",
                        "rows": item["rows"],
                        "coverage": item["coverage"],
                    }
                )
                modality = "table"
            else:
                # Regular text
                chunk_text = item["text"]
                table_path = None
                modality = "text"

            # Apply semantic chunking
            for sub_chunk in chunk_semantically(chunk_text, chunk_size, overlap):
                chunk_id = generate_chunk_id(document_id, chunk_index)
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "document_title": document_title,
                        "document_type": document_type,
                        "topic": topic or "unknown",
                        "section": "",  # Could extract from document structure
                        "page": page_num,
                        "modality": modality,
                        "text": sub_chunk["text"],
                        "table_path": table_path,
                        "image_path": None,
                        "sensitivity": "public",
                    }
                )
                chunk_index += 1

    # Process image elements
    for img_elem in parsed.get("image_elements", []):
        page_num = img_elem.get("page", 1)
        image_path = img_elem.get("image_path")

        # Extract text from image via OCR
        ocr_text = extract_text_from_image(image_path)

        # Create image chunk regardless of OCR success (preserves image metadata)
        chunk_id = generate_chunk_id(document_id, chunk_index)

        # Use OCR text if available, otherwise placeholder
        chunk_text = (
            ocr_text
            if ocr_text.strip()
            else "[Image: OCR extraction failed or image contains no readable text]"
        )

        chunks.append(
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_title": document_title,
                "document_type": document_type,
                "topic": topic or "unknown",
                "section": "",
                "page": page_num,
                "modality": "image",
                "text": chunk_text,
                "table_path": None,
                "image_path": image_path,
                "sensitivity": "public",
            }
        )
        chunk_index += 1

    logger.info(
        f"Ingested {filepath}: {chunk_index} chunks "
        f"({len(parsed.get('text_elements', []))} text, "
        f"{len(parsed.get('image_elements', []))} images)"
    )

    return chunks


def ingest_corpus(
    corpus_dir: str,
    output_cache: str,
    chunk_size: int = 500,
    overlap: int = 100,
    limit: Optional[int] = None,
    extracted_images_root: Optional[str] = None,
) -> dict:
    """
    Ingest entire corpus and generate chunk cache.

    Args:
        corpus_dir: Directory containing all documents
        output_cache: Path to output chunk_cache.json
        chunk_size: Chunk size in characters
        overlap: Overlap between chunks
        limit: Limit to N documents (for testing)
        extracted_images_root: Root directory for extracted images (optional)

    Returns:
        dict: Statistics {
            'total_documents': int,
            'total_chunks': int,
            'chunks_by_modality': {'text': int, 'table': int, 'image': int},
            'documents_failed': [str]
        }
    """
    corpus_path = Path(corpus_dir)
    documents = sorted(corpus_path.glob("*.pdf")) + sorted(corpus_path.glob("*.pptx"))

    if limit:
        documents = documents[:limit]

    all_chunks = []
    stats = {
        "total_documents": len(documents),
        "total_chunks": 0,
        "chunks_by_modality": {"text": 0, "table": 0, "image": 0},
        "documents_failed": [],
    }

    for idx, doc_path in enumerate(documents, 1):
        progress_msg = f"[{idx}/{len(documents)}] Ingesting {doc_path.name}..."
        print(progress_msg)  # Print to stdout for immediate visibility
        logger.info(progress_msg)

        try:
            doc_id = doc_path.stem
            chunks = ingest_document(
                str(doc_path),
                document_id=doc_id,
                document_title=doc_path.stem,
                document_type=doc_path.suffix.lower().lstrip("."),
                topic=None,
                chunk_size=chunk_size,
                overlap=overlap,
                extracted_images_root=extracted_images_root,
            )

            all_chunks.extend(chunks)

            # Update modality counts
            for chunk in chunks:
                modality = chunk.get("modality", "unknown")
                if modality in stats["chunks_by_modality"]:
                    stats["chunks_by_modality"][modality] += 1

        except Exception as e:
            logger.error(f"Failed to ingest {doc_path.name}: {e}")
            stats["documents_failed"].append(doc_path.name)

    stats["total_chunks"] = len(all_chunks)

    # Write cache
    output_path = Path(output_cache)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    logger.info(f"Ingestion complete. Saved {len(all_chunks)} chunks to {output_cache}")
    logger.info(f"Stats: {stats}")

    return stats


# ---------------------------------------------------------------------------
# Helpers used by corpus_pipeline.py and benchmark_pipeline.py
# ---------------------------------------------------------------------------

CHUNK_PRESETS = {
    "balanced": {"chunk_size": 500, "overlap": 100},
    "coarsed": {"chunk_size": 1024, "overlap": 256},
}

OCR_MIN_CONFIDENCE = 0.3


class OCRUnavailable(RuntimeError):
    """PaddleOCR could not be started, so no image can be OCR'd."""


_pipeline_ocr_engine = None
_pipeline_ocr_error = None


def _get_pipeline_ocr_engine():
    """Create PaddleOCR once; the constructor arguments differ between 2.x and 3.x."""
    global _pipeline_ocr_engine, _pipeline_ocr_error
    if _pipeline_ocr_error:
        raise OCRUnavailable(_pipeline_ocr_error)
    if _pipeline_ocr_engine is None:
        try:
            try:
                major = int(importlib.metadata.version("paddleocr").split(".")[0])
            except Exception:
                major = 3
            if major >= 3:
                _pipeline_ocr_engine = PaddleOCR(
                    use_textline_orientation=True, lang="en"
                )
            else:
                _pipeline_ocr_engine = PaddleOCR(
                    use_angle_cls=True, lang="en", show_log=False
                )
        except Exception as e:
            _pipeline_ocr_error = f"PaddleOCR could not start ({type(e).__name__}: {e})"
            raise OCRUnavailable(_pipeline_ocr_error) from e
    return _pipeline_ocr_engine


def _ocr_image_text(image_path: str) -> str:
    """Run OCR on one image. Raises on failure so errors are not mistaken for 'no text'."""
    ocr = _get_pipeline_ocr_engine()
    lines = []

    if hasattr(ocr, "predict"):
        # PaddleOCR 3.x: one dict-like result per image with parallel lists
        for page in ocr.predict(image_path) or []:
            for text, score in zip(page["rec_texts"], page["rec_scores"]):
                if score >= OCR_MIN_CONFIDENCE:
                    lines.append(text)
    else:
        # PaddleOCR 2.x: [[ [box, (text, score)], ... ]]
        for page in ocr.ocr(image_path, cls=True) or []:
            for detection in page or []:
                text, score = detection[1]
                if score >= OCR_MIN_CONFIDENCE:
                    lines.append(text)

    return "\n".join(lines)


def ocr_image_cached(image_path: str) -> Tuple[str, bool]:
    """OCR an image, reusing a '<image>.ocr.txt' file from an earlier run if present.

    Returns (text, loaded_from_cache). Only successful OCR runs are cached.
    """
    sidecar = Path(str(image_path) + ".ocr.txt")
    if sidecar.exists():
        return sidecar.read_text(encoding="utf-8"), True

    text = _ocr_image_text(image_path)
    sidecar.write_text(text, encoding="utf-8")
    return text, False


def list_corpus_documents(corpus_dir: str, limit_docs: Optional[int] = None) -> list:
    """PDF then PPTX files in sorted order, optionally the first N."""
    root = Path(corpus_dir)
    documents = sorted(root.glob("*.pdf")) + sorted(root.glob("*.pptx"))
    return documents[:limit_docs] if limit_docs else documents


def extract_corpus_assets(
    corpus_dir: str,
    extracted_images_root: str,
    limit_docs: Optional[int] = None,
    run_ocr: bool = True,
) -> Dict:
    """Parse every document once: page text, images (reused if already on disk) and OCR text.

    The result is independent of chunk size, so several chunking configs can be built
    from it without parsing or OCR being repeated.

    Returns:
        {
          'documents': [{'document_id', 'document_title', 'document_type',
                         'pages': [{'page', 'text'}],
                         'tables': [{'page', 'rows'}],
                         'images': [{'page', 'image_path', 'ocr_text', 'width',
                                     'height', 'ocr_status'}]}],
          'failed': [{'document', 'error'}],
          'images_without_ocr_text': [{'document', 'page', 'width', 'height',
                                       'image_path', 'reason'}],
          'skipped_images': [{'document', 'page', 'width', 'height', 'reason'}],
          'stats': {...}
        }

    images_without_ocr_text lists kept images that OCR found no text in (or could not
    read); skipped_images lists images dropped as blank, transparent or decorative.
    """
    documents = list_corpus_documents(corpus_dir, limit_docs)
    assets, failed = [], []
    images_without_ocr_text, skipped_images = [], []
    stats = {
        "documents": len(documents),
        "pages_with_text": 0,
        "tables": 0,
        "images": 0,
        "images_with_ocr_text": 0,
        "ocr_from_cache": 0,
        "ocr_failures": 0,
        "ocr_available": run_ocr,
        "images_dropped_at_extraction": {},
    }
    ocr_enabled = run_ocr

    for idx, path in enumerate(documents, 1):
        started = time.time()
        print(f"[{idx}/{len(documents)}] {path.name}", flush=True)

        try:
            if path.suffix.lower() == ".pdf":
                parsed = parse_pdf(
                    str(path), output_images_dir=str(extracted_images_root)
                )
            else:
                parsed = parse_pptx(
                    str(path), output_images_dir=str(extracted_images_root)
                )

            pages = [
                {"page": e.get("page", 1), "text": e.get("text", "")}
                for e in parsed.get("text_elements", [])
            ]
            tables = [
                {"page": e.get("page", 1), "rows": e["rows"]}
                for e in parsed.get("table_elements", [])
            ]

            images = []
            image_elements = parsed.get("image_elements", [])
            for n, img in enumerate(image_elements, 1):
                text, status = "", "ocr_not_run"
                if ocr_enabled:
                    try:
                        text, from_cache = ocr_image_cached(img["image_path"])
                        stats["ocr_from_cache"] += int(from_cache)
                        status = "text" if text.strip() else "no_text_found"
                    except OCRUnavailable as e:
                        ocr_enabled = False
                        stats["ocr_available"] = False
                        status = "ocr_unavailable"
                        print(
                            f"  WARNING: {e}. Remaining images are indexed without OCR text."
                        )
                    except Exception as e:
                        stats["ocr_failures"] += 1
                        status = "ocr_failed"
                        if stats["ocr_failures"] <= 3:
                            print(
                                f"  WARNING: OCR failed for {Path(img['image_path']).name}: "
                                f"{type(e).__name__}: {e}"
                            )
                elif run_ocr:
                    status = "ocr_unavailable"

                if text.strip():
                    stats["images_with_ocr_text"] += 1
                if status not in ("text", "ocr_not_run"):
                    images_without_ocr_text.append(
                        {
                            "document": path.stem,
                            "page": img.get("page", 1),
                            "width": img.get("width"),
                            "height": img.get("height"),
                            "image_path": img["image_path"],
                            "reason": status,
                        }
                    )
                images.append(
                    {
                        "page": img.get("page", 1),
                        "image_path": img["image_path"],
                        "ocr_text": text,
                        "width": img.get("width"),
                        "height": img.get("height"),
                        "ocr_status": status,
                    }
                )
                if n % 25 == 0:
                    print(f"    OCR {n}/{len(image_elements)} images", flush=True)

            for dropped in parsed.get("skipped_images", []):
                skipped_images.append({"document": path.stem, **dropped})
                by_reason = stats["images_dropped_at_extraction"]
                by_reason[dropped["reason"]] = by_reason.get(dropped["reason"], 0) + 1

            assets.append(
                {
                    "document_id": path.stem,
                    "document_title": path.stem,
                    "document_type": path.suffix.lower().lstrip("."),
                    "pages": pages,
                    "tables": tables,
                    "images": images,
                }
            )
            stats["pages_with_text"] += len(pages)
            stats["tables"] += len(tables)
            stats["images"] += len(images)
            print(
                f"  {len(pages)} pages with text, {len(tables)} tables, {len(images)} images "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )

        except Exception as e:
            failed.append({"document": path.name, "error": f"{type(e).__name__}: {e}"})
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)

    stats["documents_failed"] = len(failed)
    return {
        "documents": assets,
        "failed": failed,
        "images_without_ocr_text": images_without_ocr_text,
        "skipped_images": skipped_images,
        "stats": stats,
    }


def _make_pipeline_chunk(
    asset: Dict, index: int, page: int, modality: str, text: str, image_path=None
) -> Dict:
    # Lone surrogates from PDF extraction cannot be written as UTF-8
    clean = text.encode("utf-8", "ignore").decode("utf-8")
    return {
        "chunk_id": generate_chunk_id(asset["document_id"], index),
        "document_id": asset["document_id"],
        "document_title": asset["document_title"],
        "document_type": asset["document_type"],
        "topic": "unknown",
        "section": "",
        "page": page,
        "modality": modality,
        "text": clean,
        "table_path": None,
        "image_path": image_path,
        "sensitivity": "public",
    }


MIN_IMAGE_WORDS = 6  # OCR text shorter than this is a logo or badge, not a figure


def short_ocr_images(
    assets: List[Dict], min_words: int = MIN_IMAGE_WORDS
) -> List[Dict]:
    """Images whose OCR text is too short to index, so they can be listed in the stats."""
    return [
        {
            "document": asset["document_id"],
            "page": image["page"],
            "width": image.get("width"),
            "height": image.get("height"),
            "image_path": image["image_path"],
            "ocr_text": image["ocr_text"].strip(),
        }
        for asset in assets
        for image in asset["images"]
        if 0 < len(image["ocr_text"].split()) < min_words
    ]


def _table_chunk_texts(rows: List[str], chunk_size: int) -> List[str]:
    """Group table rows into chunks of about chunk_size characters, repeating the header row."""
    pieces, current, size, body = [], [], 0, 0
    for i, row in enumerate(rows):
        if body and size + len(row) + 1 > chunk_size:
            pieces.append("\n".join(current))
            current, size, body = [rows[0]], len(rows[0]) + 1, 0
        current.append(row)
        size += len(row) + 1
        body += 1 if i else 0
    if current:
        pieces.append("\n".join(current))
    return pieces


def build_chunks_from_assets(
    assets: List[Dict],
    chunk_size: int,
    overlap: int,
    min_chunk_chars: int = 50,
    min_image_words: int = MIN_IMAGE_WORDS,
) -> Tuple[List[Dict], Dict]:
    """Chunk extracted documents page by page, so every chunk keeps its page number.

    Page text always becomes modality='text' chunks. Each real table on a page also
    becomes modality='table' chunks built from its rows (header row repeated in each).
    Images become one chunk each from their OCR text; images with no OCR text, or fewer
    than min_image_words words (logos, badges), are skipped because such a chunk cannot
    be retrieved meaningfully.
    Within a document, each page's text chunks come first, then its table chunks,
    then its image chunks.

    Returns (chunks, stats).
    """
    chunks: List[Dict] = []
    stats = {
        "text": 0,
        "table": 0,
        "image": 0,
        "images_skipped_no_ocr_text": 0,
        "images_skipped_short_ocr_text": 0,
        "short_chunks_dropped": 0,
    }

    for asset in assets:
        index = 0
        page_text = {p["page"]: p["text"] for p in asset["pages"]}
        page_tables: Dict[int, List[List[str]]] = {}
        for table in asset.get("tables", []):
            page_tables.setdefault(table["page"], []).append(table["rows"])
        page_images: Dict[int, List[Dict]] = {}
        for image in asset["images"]:
            page_images.setdefault(image["page"], []).append(image)

        for page_no in sorted(set(page_text) | set(page_tables) | set(page_images)):
            pieces = [
                ("text", piece["text"])
                for piece in chunk_semantically(
                    page_text.get(page_no, ""), chunk_size, overlap
                )
            ]
            for rows in page_tables.get(page_no, []):
                pieces += [("table", t) for t in _table_chunk_texts(rows, chunk_size)]

            for modality, piece_text in pieces:
                if len(piece_text) < min_chunk_chars:
                    stats["short_chunks_dropped"] += 1
                    continue
                chunks.append(
                    _make_pipeline_chunk(asset, index, page_no, modality, piece_text)
                )
                stats[modality] += 1
                index += 1

            for image in page_images.get(page_no, []):
                ocr_text = image["ocr_text"].strip()
                if not ocr_text:
                    stats["images_skipped_no_ocr_text"] += 1
                    continue
                if len(ocr_text.split()) < min_image_words:
                    stats["images_skipped_short_ocr_text"] += 1
                    continue
                chunks.append(
                    _make_pipeline_chunk(
                        asset, index, page_no, "image", ocr_text, image["image_path"]
                    )
                )
                stats["image"] += 1
                index += 1

    return chunks, stats


def write_chunk_cache(chunks: List[Dict], path: str) -> None:
    """Write chunks as a JSON array with exactly one chunk per line (still plain JSON)."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", encoding="utf-8") as f:
        f.write("[\n")
        for i, chunk in enumerate(chunks):
            line = json.dumps(chunk, ensure_ascii=False)
            # Unicode line separators would otherwise split a chunk across editor lines
            line = (
                line.replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029")
                .replace("\u0085", "\\u0085")
            )
            f.write(line)
            f.write(",\n" if i < len(chunks) - 1 else "\n")
        f.write("]\n")


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) > 1:
        corpus_dir = sys.argv[1]
        output_cache = sys.argv[2]

        # Optional: limit to first N docs for testing
        limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

        stats = ingest_corpus(corpus_dir, output_cache, limit=limit)
        print(json.dumps(stats, indent=2))
    else:
        print("Usage: python ingest.py <corpus_dir> <output_cache> [limit]")
