#geometry.py
"""Small geometry helpers shared by ingestion and OCR (all boxes are [l, t, r, b], y grows down)."""
from __future__ import annotations

import statistics
from typing import Any, Iterable

Box = list[float]
Line = tuple["Box | None", str]


def bbox_topleft(doc: Any, prov: Any) -> Box | None:
    """Return a Docling provenance box as [l, t, r, b] with a top-left origin."""
    try:
        box = prov.bbox
        page = doc.pages.get(prov.page_no)
        if page is not None and getattr(page, "size", None) is not None:
            box = box.to_top_left_origin(page.size.height)
        elif "TOPLEFT" not in str(box.coord_origin).upper():
            return None
        return [float(box.l), float(box.t), float(box.r), float(box.b)]
    except Exception:
        return None


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def center_inside(inner: Box, outer: Box) -> bool:
    x, y = center(inner)
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def overlap_share(inner: Box, outer: Box) -> float:
    """Share of `inner` that lies inside `outer`."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    base = area(inner)
    return (w * h) / base if w > 0 and h > 0 and base > 0 else 0.0


def group_line_items(lines: Iterable[Line]) -> list[list[tuple[Box | None, str]]]:
    """Group OCR lines into visual rows, preserving each line's geometry."""
    placed: list[tuple[Box, str]] = []
    loose: list[tuple[None, str]] = []

    for box, text in lines:
        text = " ".join(str(text or "").split())
        if not text:
            continue
        if box and len(box) == 4:
            placed.append((box, text))
        else:
            loose.append((None, text))

    if not placed:
        return [[item] for item in loose]

    placed.sort(key=lambda item: (
        (item[0][1] + item[0][3]) / 2,
        item[0][0],
    ))

    height = statistics.median(
        max(box[3] - box[1], 1.0)
        for box, _ in placed
    )

    rows: list[list[tuple[Box | None, str]]] = []
    current = [placed[0]]
    centre = (placed[0][0][1] + placed[0][0][3]) / 2

    for item in placed[1:]:
        item_centre = (item[0][1] + item[0][3]) / 2

        if abs(item_centre - centre) <= 0.6 * height:
            current.append(item)
            centre = sum(
                (entry[0][1] + entry[0][3]) / 2
                for entry in current
            ) / len(current)
        else:
            rows.append(sorted(current, key=lambda entry: entry[0][0]))
            current = [item]
            centre = item_centre

    rows.append(sorted(current, key=lambda entry: entry[0][0]))

    return rows + [[item] for item in loose]


def group_table_rows(lines: Iterable[Line]) -> list[list[str]]:
    """Return table rows as individual OCR cells, ordered left-to-right."""
    return [
        [text for _, text in row]
        for row in group_line_items(lines)
        if row
    ]


def group_rows(lines: Iterable[Line]) -> list[str]:
    """Join OCR lines into visual rows, preserving the existing API."""
    return [
        "  |  ".join(text for _, text in row)
        for row in group_line_items(lines)
    ]