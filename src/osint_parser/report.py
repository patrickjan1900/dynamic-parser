"""Clean final intelligence data and render the deterministic Markdown report."""
from copy import deepcopy
from typing import Any, Callable
import json


_INTERNAL_KEYS = {
    "raw_ocr_records",
    "deduplicated_ocr_records",
    "raw_records",
    "deduplicated_records",
    "nearby_context_blocks",
    "source_metadata",
    "reconciliation",
    "extraction_rules",
    "engine_metadata",
    "processing_metadata",
    "bounding_boxes",
    "bbox",
    "bounding_box",
    "polygon",
    "confidence",
    "ocr_confidence",
    "recognition_confidence",
    "detection_confidence",
    "source_record_index",
    "source_record_indices",
    "record_index",
    "source_ref",
    "source_image",
    "source_image_kind",
    "source_engine",
    "coordinate_source",
    "bbox_coordinate_space",
    "section_id",
    "table_section_id",
}


def _is_internal_key(key: str) -> bool:
    key_lower = key.casefold()

    return (
        key_lower in _INTERNAL_KEYS
        or key_lower.startswith("_internal")
        or key_lower.endswith("_metadata")
    )


# Dictionaries whose keys come from the document itself (field labels). They are never
# filtered, otherwise a real field called e.g. "confidence" or "engine" would vanish.
_OPAQUE_KEYS = {"profile", "details", "attribute_sources", "profile_sources", "item", "attributes"}


def clean_report_evidence(value: Any) -> Any:
    """Remove internal extraction data recursively (structural keys only)."""

    if isinstance(value, dict):
        return {
            key: (deepcopy(item) if str(key) in _OPAQUE_KEYS else clean_report_evidence(item))
            for key, item in value.items()
            if not _is_internal_key(str(key))
        }

    if isinstance(value, list):
        return [clean_report_evidence(item) for item in value]

    if isinstance(value, tuple):
        return [clean_report_evidence(item) for item in value]

    return deepcopy(value)


def _pages(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple, set)):
        return []

    result = []

    for item in value:
        try:
            page = int(item)
        except (TypeError, ValueError):
            continue

        if page > 0 and page not in result:
            result.append(page)

    return result


def _display_value(value: Any) -> str:
    if value is None:
        return "Not available"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)

    return str(value)


def _format_pages(value: Any) -> str:
    pages = _pages(value)

    if not pages:
        return "Page not available"

    return "Page " + ", ".join(str(page) for page in pages)


def _append_section(
    lines: list[str],
    title: str,
    entries: list[Any],
    renderer: Callable[[list[str], dict[str, Any]], None],
) -> None:
    if not entries:
        return

    lines.extend([f"## {title}", ""])

    for entry in entries:
        if not isinstance(entry, dict):
            continue

        renderer(lines, entry)
        lines.append("")


def _render_value(lines: list[str], label: str, value: Any, indent: str = "") -> None:
    title = str(label).replace("_", " ").title()

    if isinstance(value, list) and value and not all(isinstance(v, dict) for v in value):
        if len(value) == 1:
            lines.append(f"{indent}- **{title}:** {_display_value(value[0])}")
        else:
            lines.append(f"{indent}- **{title}:**")
            for item in value:
                lines.append(f"{indent}  - {_display_value(item)}")
    else:
        lines.append(f"{indent}- **{title}:** {_display_value(value)}")


def render_report_markdown(report: dict[str, Any]) -> str:
    """Render the final report as Markdown (entity first, like the JSON)."""

    entity = report.get("entity") or {}
    entity_name = entity.get("name") or "Unknown entity"

    lines = [f"# {entity_name}", ""]

    if entity.get("type"):
        lines.extend([f"*{entity['type']}*", ""])
    elif entity.get("platform"):
        lines.extend([f"*{entity['platform']} account*", ""])

    lines.extend(["## Profile", ""])
    for key, value in (entity.get("profile") or {}).items():
        _render_value(lines, key, value)
    lines.append(f"- **Source:** {_format_pages(entity.get('source_pages'))}")
    lines.append("")

    if report.get("summary"):
        lines.extend(["## Executive Summary", "", str(report["summary"]), ""])

    for related in report.get("related_entities") or []:
        lines.extend([f"## Related Entity: {related.get('name', 'Unknown')}", ""])
        for key, value in (related.get("profile") or {}).items():
            _render_value(lines, key, value)
        lines.append(f"- **Source:** {_format_pages(related.get('source_pages'))}")
        lines.append("")

    for group in report.get("associated_accounts", []):
        platform = group.get("platform", "Unknown platform")
        lines.extend([f"## {platform} Accounts", ""])

        for account in group.get("accounts", []):
            lines.append(
                "### Account"
                + (" (primary subject)" if account.get("is_primary_subject") else "")
            )

            for key, value in (account.get("details") or {}).items():
                _render_value(lines, key, value)

            lines.append(
                f"- **Source:** {_format_pages(account.get('source_pages'))}"
            )
            lines.append("")

    def render_simple(target: list[str], item: dict[str, Any]) -> None:
        target.append(
            json.dumps(item, ensure_ascii=False, indent=2, default=str)
        )

    for key, title in (
        ("identifiers", "Identifiers"),
        ("key_findings", "Key Findings"),
        ("relationships", "Relationships"),
        ("links", "Source Links"),
        ("locations_mentioned", "Locations Mentioned"),
        ("timeline", "Timeline"),
        ("other_evidence", "Narrative Text (exact, from the document)"),
    ):
        _append_section(lines, title, report.get(key) or [], render_simple)

    return "\n".join(lines).rstrip() + "\n"