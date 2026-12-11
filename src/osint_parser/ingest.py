"""Docling ingestion: any supported document -> ordered, paged evidence units.

One Docling conversion replaces the old PyMuPDF + PaddleOCR stages:

* text, headings, tables and pictures come out in reading order;
* Docling OCRs screenshots / scanned pages itself (PDF and image files); pictures
  inside DOCX / PPTX / HTML are read by a picture OCR (see ocr.py);
* text that sits inside a picture is kept together as one "image" unit, so a
  screenshot stays a single piece of evidence, like before;
* formats that have no page numbers (DOCX, HTML, Markdown, CSV...) are cut into
  "virtual pages" so every fact can still point at a page.

`docling_to_native` is a pure function over a DoclingDocument, so it can be
tested without running any model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from osint_parser.config import DoclingConfig
from osint_parser.geometry import (
    Box, Line, area, bbox_topleft, center_inside, group_rows, overlap_share,
)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Unit:
    """One piece of page content, in reading order."""
    kind: str
    text: str
    page: int = 0
    role: str = ""
    rows: list[list[str]] | None = None


@dataclass
class NativePage:
    number: int
    units: list[Unit] = field(default_factory=list)
    links: list[dict[str, str]] = field(default_factory=list)   # {"uri", "anchor"}
    image_count: int = 0

    @property
    def chars(self) -> int:
        return sum(len(u.text) for u in self.units if u.kind in ("text", "heading", "table"))


@dataclass
class NativeDocument:
    source_file: str
    source_format: str                   # pdf, docx, pptx, xlsx, html, md, csv, image...
    pagination: str                      # "native" or "virtual"
    pages: dict[int, NativePage]
    title: dict[str, Any] | None
    notes: list[str] = field(default_factory=list)   # ingestion warnings

    @property
    def total_pages(self) -> int:
        return len(self.pages)

    @property
    def scanned_pages(self) -> list[int]:
        return sorted(n for n, p in self.pages.items()
                      if any(u.kind == "scan" for u in p.units))


# --------------------------------------------------------------------------
# Docling conversion
# --------------------------------------------------------------------------

def supported_suffixes(cfg: DoclingConfig) -> set[str]:
    from docling.datamodel.base_models import FormatToExtensions, InputFormat

    wanted = {InputFormat(name) for name in cfg.formats}
    return {"." + ext.lower() for fmt, exts in FormatToExtensions.items()
            if fmt in wanted for ext in exts}


def make_converter(cfg: DoclingConfig) -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import (
        DocumentConverter, ImageFormatOption, PdfFormatOption,
    )
    from osint_parser.ocr import build_pdf_pipeline_options

    options = build_pdf_pipeline_options(cfg)
    return DocumentConverter(
        allowed_formats=[InputFormat(name) for name in cfg.formats],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
        },
    )


def load_document(
    path: str | Path,
    cfg: DoclingConfig,
    converter: Any | None = None,
    picture_ocr: Callable[[Any], list[Line]] | None | str = "auto",
) -> tuple[NativeDocument, Any]:
    """Convert a file with Docling. Returns (NativeDocument, DoclingDocument)."""
    from osint_parser.ocr import make_picture_ocr

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"File not found: {source}")
    allowed = supported_suffixes(cfg)
    if source.suffix.lower() not in allowed:
        raise ValueError(
            f"Unsupported file type '{source.suffix}'. Supported: {', '.join(sorted(allowed))}"
        )

    converter = converter or make_converter(cfg)
    result = converter.convert(source)

    status = getattr(result.status, "value", str(result.status))
    if status not in ("success", "partial_success"):
        errors = "; ".join(str(e.error_message) for e in getattr(result, "errors", [])[:3])
        raise RuntimeError(f"Docling could not convert {source.name} ({status}). {errors}")

    if picture_ocr == "auto":
        picture_ocr = make_picture_ocr(cfg)

    try:
        native = docling_to_native(
            result.document,
            source_file=source.name,
            source_format=result.input.format.value,
            cfg=cfg,
            picture_ocr=picture_ocr,          # type: ignore[arg-type]
            parsed_links=parsed_page_links(result),
        )
    finally:
        release = getattr(picture_ocr, "release", None)
        if callable(release):
            release()
    if status == "partial_success":
        native.notes.append("Docling reported a partial conversion; some pages may be missing.")
    return native, result.document


def parsed_page_links(result: Any) -> dict[int, list[tuple[Box | None, str]]]:
    """Every PDF link annotation per page: (box | None, uri).

    Docling attaches only one link to each paragraph; the parsed pages hold all of them.
    """
    doc = result.document
    out: dict[int, list[tuple[Box | None, str]]] = {}
    for page in getattr(result, "pages", None) or []:
        parsed = getattr(page, "parsed_page", None)
        links = getattr(parsed, "hyperlinks", None) or []
        if not links:
            continue
        raw = int(getattr(page, "page_no", 0))
        number = raw + 1 if (raw + 1) in doc.pages else raw
        height = getattr(getattr(page, "size", None), "height", None)
        for link in links:
            uri = str(getattr(link, "uri", "") or "").strip()
            if not uri:
                continue
            box = None
            try:
                bb = link.rect.to_bounding_box()
                if height is not None:
                    bb = bb.to_top_left_origin(height)
                box = [float(bb.l), float(bb.t), float(bb.r), float(bb.b)]
            except Exception:
                box = None
            out.setdefault(number, []).append((box, uri))
    return out


# --------------------------------------------------------------------------
# DoclingDocument -> NativeDocument
# --------------------------------------------------------------------------

_HEADING_LABELS = {"title", "section_header"}


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def _table_rows(item: Any) -> list[str]:
    rows: list[str] = []
    grid = getattr(getattr(item, "data", None), "grid", None) or []
    for r, row in enumerate(grid):
        cells = []
        for c, cell in enumerate(row):
            # A merged cell appears once per grid slot; keep its first slot only.
            if (getattr(cell, "start_col_offset_idx", c) != c
                    or getattr(cell, "start_row_offset_idx", r) != r):
                continue
            cells.append(_clean(getattr(cell, "text", "")))
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _picture_image(item: Any, doc: Any) -> Any | None:
    try:
        return item.get_image(doc)
    except Exception:
        return None


def _page_of(item: Any, fallback: int) -> int:
    prov = getattr(item, "prov", None)
    if prov:
        return int(prov[0].page_no)
    return fallback


def docling_to_native(
    doc: Any,
    *,
    source_file: str,
    source_format: str,
    cfg: DoclingConfig,
    picture_ocr: Callable[[Any], list[Line]] | None = None,
    parsed_links: dict[int, list[tuple[Box | None, str]]] | None = None,
) -> NativeDocument:
    from docling_core.types.doc import PictureItem, TableItem, TextItem

    notes: list[str] = []
    entries = [item for item, _ in doc.iterate_items(traverse_pictures=True)]
    paged = any(getattr(i, "prov", None) for i in entries
                if isinstance(i, (TextItem, TableItem, PictureItem)))
    pagination = "native" if paged else "virtual"
    whole_file_is_ocr = source_format == "image"

    def picture_ancestor(item: Any) -> str | None:
        node = item
        for _ in range(64):
            parent = getattr(node, "parent", None)
            if parent is None:
                return None
            try:
                node = parent.resolve(doc)
            except Exception:
                return None
            if isinstance(node, PictureItem):
                return node.self_ref
        return None

    def page_area(page: int) -> float:
        info = doc.pages.get(page)
        size = getattr(info, "size", None)
        return float(size.width * size.height) if size else 0.0

    # ---- pictures: which are scans, which texts belong to which picture ----
    pictures: list[Any] = [i for i in entries if isinstance(i, PictureItem)]
    scan_pages: set[int] = set()
    placed: dict[str, tuple[int, Box]] = {}      # picture ref -> (page, box)
    first_page = min(doc.pages) if getattr(doc, "pages", None) else 1

    for pic in pictures:
        if not pic.prov:
            continue
        box = bbox_topleft(doc, pic.prov[0])
        if not box:
            continue
        page = pic.prov[0].page_no
        total = page_area(page)
        if paged and total > 0 and area(box) / total >= cfg.scan_page_coverage:
            scan_pages.add(page)            # a page-sized picture = a scanned page
        else:
            placed[pic.self_ref] = (page, box)

    picture_text: dict[str, list[Line]] = {}
    captured: set[int] = set()

    last_page = first_page
    for item in entries:
        if not isinstance(item, TextItem):
            continue
        page = _page_of(item, last_page)
        last_page = page
        if not _clean(item.text) or page in scan_pages or whole_file_is_ocr:
            continue
        box = bbox_topleft(doc, item.prov[0]) if item.prov else None

        owner = picture_ancestor(item)
        if owner is None and box and paged:
            # OCR text that Docling left outside the picture node: use geometry.
            inside = [(area(pb), ref) for ref, (pg, pb) in placed.items()
                      if pg == page and center_inside(box, pb)]
            if inside:
                owner = min(inside)[1]
        if owner is not None:
            picture_text.setdefault(owner, []).append((box, _clean(item.text)))
            captured.add(id(item))

    # ---- walk the document in reading order --------------------------------
    flat: list[Unit] = []
    unit_links: list[tuple[int, dict[str, str]]] = []     # (unit index, link)
    image_counts: dict[int, int] = {}
    text_boxes: dict[int, list[tuple[Box, str]]] = {}
    last_page = first_page

    for item in entries:
        if id(item) in captured:
            continue
        page = _page_of(item, last_page)
        last_page = page
        scanned = whole_file_is_ocr or page in scan_pages

        if isinstance(item, PictureItem):
            image_counts[page] = image_counts.get(page, 0) + 1
            image = _picture_image(item, doc)

            # Prefer layout-aware table extraction when available.
            layout_reader = getattr(picture_ocr, "read_layout_regions", None)

            if (
                image is not None
                and min(image.size) >= cfg.min_picture_px
                and callable(layout_reader)
            ):
                try:
                    regions = layout_reader(image)
                except Exception as exc:
                    regions = None
                    notes.append(
                        f"Layout-aware OCR failed on page {page}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                if regions:
                    for region in regions:
                        if region["kind"] == "table":
                            rows = region["rows"]
                            text = "\n".join(
                                " | ".join(row) for row in rows
                            )
                            if text:
                                flat.append(Unit(
                                    "table",
                                    text,
                                    page,
                                    "paddleocr_layout_table",
                                    rows,
                                ))

                        elif region["kind"] == "image":
                            lines = region["lines"]
                            rows = group_rows(lines)
                            if rows:
                                flat.append(Unit(
                                    "image",
                                    "\n".join(rows),
                                    page,
                                    "paddleocr_picture",
                                ))

                    continue

            # Existing native picture text / whole-picture OCR fallback.
            lines = list(picture_text.get(item.self_ref, []))

            if picture_ocr and not lines and image is not None:
                if min(image.size) >= cfg.min_picture_px:
                    try:
                        lines = [(b, _clean(t)) for b, t in picture_ocr(image)]
                    except Exception as exc:
                        notes.append(
                            f"PaddleOCR failed on page {page}: "
                            f"{type(exc).__name__}: {exc}"
                        )

            rows = group_rows(lines)
            if rows:
                kind = "scan" if scanned else "image"
                role = (
                    "paddleocr_scanned_page"
                    if scanned
                    else "paddleocr_picture"
                )
                flat.append(Unit(kind, "\n".join(rows), page, role))
            continue

        if isinstance(item, TableItem):
            rows = _table_rows(item)
            if rows:
                flat.append(Unit("table", "\n".join(rows), page, "table"))
            continue

        if isinstance(item, TextItem):
            text = _clean(item.text)
            if not text:
                continue
            label = getattr(item.label, "value", str(item.label))
            if scanned:
                kind = "scan"
            elif label in _HEADING_LABELS:
                kind = "heading"
            else:
                kind = "text"
            flat.append(Unit(kind, text, page, label))

            box = bbox_topleft(doc, item.prov[0]) if item.prov else None
            if box:
                text_boxes.setdefault(page, []).append((box, text))

            link = getattr(item, "hyperlink", None)
            if link:
                unit_links.append((len(flat) - 1, {"uri": str(link), "anchor": text}))

    # ---- scanned-page fallback ---------------------------------------------
    # Some PDF backends expose the rendered page image without representing it
    # as a PictureItem. OCR that page only when it has virtually no native text
    # and no embedded picture (avoids re-OCR'ing mixed-content pages).
    if picture_ocr and (paged or whole_file_is_ocr):
        for number, page_info in getattr(doc, "pages", {}).items():
            if image_counts.get(number, 0):
                continue
            native_chars = sum(
                len(u.text) for u in flat
                if u.page == number and u.kind in ("text", "heading", "table")
            )
            if native_chars >= cfg.min_native_chars:
                continue

            page_image_ref = getattr(page_info, "image", None)
            page_image = getattr(page_image_ref, "pil_image", None)
            if callable(page_image):
                try:
                    page_image = page_image()
                except Exception:
                    page_image = None
            if page_image is None:
                continue
            if min(page_image.size) < cfg.min_picture_px:
                continue
            try:
                rows = group_rows(picture_ocr(page_image))
                if rows:
                    flat.append(Unit("scan", "\\n".join(rows), int(number),
                                     "paddleocr_scanned_page_fallback"))
            except Exception as exc:
                notes.append(
                    f"PaddleOCR full-page fallback failed on page {number}: "
                    f"{type(exc).__name__}: {exc}"
                )

    # ---- pages --------------------------------------------------------------
    pages: dict[int, NativePage] = {}
    if pagination == "native":
        for number in sorted(set(doc.pages) | {u.page for u in flat}):
            pages[number] = NativePage(number)
        for unit in flat:
            pages[unit.page].units.append(unit)
        for number, count in image_counts.items():
            pages.setdefault(number, NativePage(number)).image_count = count
        link_page = [flat[i].page for i, _ in unit_links]
    else:
        pages, page_of_unit = _virtual_pages(flat, cfg.virtual_page_chars)
        link_page = [page_of_unit[i] for i, _ in unit_links]
        total_images = sum(image_counts.values())
        if total_images:
            pages[min(pages)].image_count = total_images

    seen: dict[int, set[str]] = {n: set() for n in pages}

    def add_link(page: int, uri: str, anchor: str) -> None:
        key = _key(uri)
        if key and key not in seen[page]:
            seen[page].add(key)
            pages[page].links.append({"uri": uri, "anchor": anchor})

    for (_, link), page in zip(unit_links, link_page):
        if page in pages:
            add_link(page, link["uri"], link["anchor"] if _key(link["anchor"]) != _key(link["uri"]) else "")

    for page, entries_ in (parsed_links or {}).items():
        if page not in pages:
            continue
        for box, uri in entries_:
            add_link(page, uri, _link_anchor(box, text_boxes.get(page, []), uri))

    return NativeDocument(
        source_file=source_file,
        source_format=source_format,
        pagination=pagination,
        pages=pages,
        title=detect_title(pages),
        notes=notes,
    )


def _link_anchor(box: Box | None, boxes: list[tuple[Box, str]], uri: str) -> str:
    """Text of the paragraph a link annotation sits on (empty if it is just the URL)."""
    if not box:
        return ""
    best, best_share = "", 0.0
    for item_box, text in boxes:
        share = overlap_share(box, item_box)
        if share > best_share:
            best, best_share = text, share
    if best_share < 0.5:
        return ""
    if len(_key(best)) <= len(_key(uri)) + 10 and _key(uri) in _key(best):
        return ""                       # the visible text already is the URL
    return best[:160]


# --------------------------------------------------------------------------
# Virtual pages (formats without page numbers)
# --------------------------------------------------------------------------

def _split_table(unit: Unit, budget: int) -> list[Unit]:
    """Cut an oversized table into row groups; the header row repeats in each."""
    rows = unit.text.split("\n")
    if len(unit.text) <= budget or len(rows) < 3:
        return [unit]
    header, body = rows[0], rows[1:]
    parts: list[Unit] = []
    current: list[str] = []
    size = len(header)
    for row in body:
        if current and size + len(row) + 1 > budget:
            parts.append(Unit("table", "\n".join([header, *current]), unit.page, unit.role))
            current, size = [], len(header)
        current.append(row)
        size += len(row) + 1
    if current:
        parts.append(Unit("table", "\n".join([header, *current]), unit.page, unit.role))
    return parts


def _virtual_pages(
    units: list[Unit], budget: int
) -> tuple[dict[int, NativePage], dict[int, int]]:
    pages: dict[int, NativePage] = {}
    page_of_unit: dict[int, int] = {}
    number = 1
    current = NativePage(number)
    used = 0

    def flush() -> None:
        nonlocal number, current, used
        if current.units:
            pages[number] = current
            number += 1
            current, used = NativePage(number), 0

    for index, unit in enumerate(units):
        for piece in (_split_table(unit, budget) if unit.kind == "table" else [unit]):
            size = len(piece.text)
            starts_section = piece.kind == "heading" and used >= budget * 0.4
            if current.units and (used + size > budget or starts_section):
                flush()
            piece.page = number
            page_of_unit.setdefault(index, number)
            current.units.append(piece)
            used += size
    flush()

    if not pages:
        pages[1] = NativePage(1)
    return pages, page_of_unit


# --------------------------------------------------------------------------
# Title
# --------------------------------------------------------------------------

def detect_title(pages: dict[int, NativePage]) -> dict[str, Any] | None:
    """Document title from Docling's own labels (no font-size guessing needed)."""
    ordered = [u for n in sorted(pages) for u in pages[n].units
               if u.kind in ("text", "heading", "scan")]
    if not ordered:
        return None

    def result(unit: Unit, basis: str) -> dict[str, Any] | None:
        if len(unit.text) > 250:
            return None
        return {"text": unit.text, "basis": basis, "source_pages": [unit.page]}

    for unit in ordered:
        if unit.role == "title":
            return result(unit, "document_title")
    for unit in ordered:
        if unit.role == "section_header":
            return result(unit, "first_heading")
    return result(ordered[0], "first_text_block")
