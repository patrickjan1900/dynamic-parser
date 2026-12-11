#packets.py
"""Per-page evidence packets built from a NativeDocument.

A packet holds everything one page says, in reading order, as prompt text plus
the pieces ("sources") that every extracted value is later checked against.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from osint_parser.ingest import NativeDocument


def squash(value: Any) -> str:
    """Compare-key: drops spaces, punctuation, emoji and case."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"[\W_]+", "", text).casefold()


# Where a value was found, as written into the final JSON ("found_in").
FOUND_IN = {
    "text": "narrative",
    "table": "table",
    "image": "screenshot_ocr",
    "scan": "scanned_page_ocr",
}


def _normalise_rows(rows: Any) -> list[list[str]]:
    """Return table rows as clean strings, preserving row and cell positions."""
    if not rows:
        return []

    result: list[list[str]] = []

    for row in rows:
        if not isinstance(row, (list, tuple)):
            continue

        cells = [str(cell or "").strip() for cell in row]
        if any(cells):
            result.append(cells)

    return result


def _table_prompt(label: str, rows: list[list[str]], fallback: str) -> str:
    """Render table evidence without imposing a fixed output schema."""
    if not rows:
        return (
            f"[{label.upper()} - table evidence; "
            f"interpret its structure from the content]\n{fallback}"
        )

    rendered_rows = []

    for index, row in enumerate(rows, start=1):
        rendered_rows.append(
            f"ROW {index}: " + " | ".join(row)
        )

    return (
        f"[{label.upper()} - structured table evidence]\n"
        "The following cells are grouped by their original visual rows. "
        "Preserve their row and column relationships when interpreting them. "
        "Infer the meaning of the table from its headings and surrounding "
        "page context; do not reproduce the table as a fixed FIELD/VALUE "
        "output structure.\n"
        + "\n".join(rendered_rows)
    )


def build_page_packets(
    native: NativeDocument,
    mark_headings: bool = True,
) -> dict[int, dict[str, Any]]:
    link_prompt = (
        "PDF HYPERLINK"
        if native.source_format == "pdf"
        else "HYPERLINK"
    )
    link_found_in = (
        "pdf_hyperlink"
        if native.source_format == "pdf"
        else "hyperlink"
    )

    packets: dict[int, dict[str, Any]] = {}

    for number, page in sorted(native.pages.items()):
        counters = {
            "text": 0,
            "table": 0,
            "image": 0,
            "scan": 0,
            "link": 0,
        }

        sources: list[dict[str, Any]] = []
        lines = [f"PAGE {number}"]

        for unit in page.units:
            kind = "text" if unit.kind == "heading" else unit.kind

            if kind not in counters:
                continue

            counters[kind] += 1
            label = f"{kind}_{counters[kind]}"

            rows = (
                _normalise_rows(unit.rows)
                if kind == "table"
                else []
            )

            if kind == "text":
                marker = (
                    "HEADING"
                    if unit.kind == "heading" and mark_headings
                    else "TEXT"
                )
                prompt = f"[{marker}] {unit.text}"

            elif kind == "table":
                prompt = _table_prompt(
                    label=label,
                    rows=rows,
                    fallback=unit.text,
                )

            elif kind == "image":
                prompt = (
                    f"[{label.upper()} - OCR of a picture/screenshot; "
                    f"may contain OCR errors]\n"
                    f"{unit.text}"
                )

            else:  # scan
                prompt = (
                    f"[{label.upper()} - OCR of a scanned page; "
                    f"may contain OCR errors]\n"
                    f"{unit.text}"
                )

            source = {
                "label": label,
                "kind": kind,
                "found_in": FOUND_IN[kind],
                "text": unit.text,
                "prompt": prompt,
            }

            if kind == "table" and rows:
                # Preserve the original table structure for downstream
                # extraction and evidence verification.
                source["rows"] = rows
                source["row_cells"] = [
                    [squash(cell) for cell in row]
                    for row in rows
                ]

            sources.append(source)
            lines.append(prompt)

        for link in page.links:
            counters["link"] += 1
            text = f"{link['anchor']} {link['uri']}".strip()
            prompt = f"[{link_prompt}] {text}"

            sources.append({
                "label": f"link_{counters['link']}",
                "kind": "link",
                "found_in": link_found_in,
                "text": text,
                "prompt": prompt,
            })

            lines.append(prompt)

        # Build evidence lookup fields. Keep row-aware cells for tables;
        # retain the existing flattened representation for compatibility.
        for source in sources:
            source["squashed"] = squash(source["text"])

            source["lines"] = [
                squash(part)
                for part in source["text"].split("\n")
                if squash(part)
            ]

            if source.get("rows"):
                source["cells"] = [
                    squash(cell)
                    for row in source["rows"]
                    for cell in row
                    if squash(cell)
                ]
            else:
                source["cells"] = [
                    squash(part)
                    for part in re.split(
                        r"\n|\s+\|\s+",
                        source["text"],
                    )
                    if squash(part)
                ]

        packets[number] = {
            "page": number,
            "prompt_text": "\n".join(lines),
            "sources": sources,
            "narrative": [
                {
                    "text": source["text"],
                    "found_in": source["found_in"],
                }
                for source in sources
                if source["kind"] in ("text", "table")
            ],
        }

    return packets