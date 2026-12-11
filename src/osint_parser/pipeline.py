#pipeline.py
"""Local OSINT pipeline: Docling (any document) + Ollama extraction + MongoDB.

    file --Docling--> ordered paged units --> page packets --> LLM extraction
         --> grounding --> consolidation --> final_response (one document)
         --> JSON file  ==  MongoDB document
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osint_parser.config import CONFIG, ParserConfig
from osint_parser.ingest import load_document, make_converter
from osint_parser.packets import build_page_packets
from osint_parser.report import clean_report_evidence, render_report_markdown
from osint_parser.storage import finalize_final_response, save_final_response

SCHEMA_VERSION = "3.1"


class OSINTPipeline:
    """Run Docling ingestion, evidence-grounded LLM analysis and output."""

    def __init__(self, config: ParserConfig | None = None) -> None:
        self.config = config or CONFIG
        self._converter: Any = None      # built once, models are reused between files

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")

    def converter(self) -> Any:
        if self._converter is None:
            self._converter = make_converter(self.config.docling)
        return self._converter

    def run(
        self,
        input_path: str | Path,
        output_dir: str | Path | None = None,
        entity_name: str | None = None,
        preserve_intermediate: bool = False,
        layout: str | None = None,
        llm: Any | None = None,
        mongo_client: Any | None = None,
    ) -> dict[str, Any]:
        from osint_parser.llm import LocalLLM
        from osint_parser.structure import build_structured_report

        cfg = self.config
        source = Path(input_path).expanduser().resolve()
        destination = Path(output_dir or cfg.project.output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)

        # 1. Docling: native text, headings, tables, pictures, links, titles and pages.
        #    PaddleOCR (inside ingestion) reads picture and scanned-page pixels.
        native, docling_doc = load_document(source, cfg.docling, converter=self.converter())

        # 2. One packet per page, in reading order.
        packets = build_page_packets(native, cfg.docling.mark_headings)

        # 3. Local LLM: subject -> layout -> page extraction -> grounding -> consolidation.
        report = build_structured_report(
            packets=packets,
            title=native.title,
            llm=llm or LocalLLM(),
            context_chars=cfg.llm.subject_context_chars,
            subject_override=entity_name,
            layout=layout or cfg.layout,
            page_prompt_chars=cfg.llm.page_prompt_chars,
            min_split_chars=cfg.llm.min_split_chars,
        )

        non_empty_pages = sum(1 for p in packets.values() if p["sources"])
        failed_pages = {e["page"] for e in report["processing_errors"] if "part" not in e}
        if non_empty_pages and len(failed_pages) >= non_empty_pages:
            raise RuntimeError(
                f"Every page failed LLM extraction: {report['processing_errors'][0]['error']}"
            )
        if not non_empty_pages:
            raise RuntimeError(
                f"No readable content was found in {source.name}. "
                "For images / scans make sure OCR is enabled."
            )

        document_type = report.pop("document_type", None)
        used_layout = report.pop("layout")
        final_response = clean_report_evidence(report)

        discovered_name = str(final_response["entity"].get("name") or "").strip()
        if not discovered_name:
            raise ValueError(
                "No subject could be detected and no document title was found. "
                "Pass --entity explicitly."
            )

        final_response["document"] = {
            "source_file": source.name,
            "source_format": native.source_format,
            "document_type": document_type,
            "title": native.title["text"] if native.title else None,
            "total_pages": native.total_pages,
            "pagination": native.pagination,
            "layout": used_layout,
            "entity_name": discovered_name,
        }
        final_response["schema_version"] = SCHEMA_VERSION

        # 4. THE document: this exact object goes to the JSON file and to MongoDB.
        final_document = finalize_final_response(final_response)

        final_response_path = destination / f"{source.stem}_final_response.json"
        self._write_json(final_response_path, final_document)

        markdown_path = destination / f"{source.stem}_final_report.md"
        markdown_path.write_text(render_report_markdown(final_document), encoding="utf-8")

        evidence_path = destination / f"{source.stem}_evidence.json"
        self._write_json(evidence_path, {
            "document_title": native.title,
            "source_format": native.source_format,
            "pagination": native.pagination,
            "page_packets": {str(n): p["prompt_text"] for n, p in packets.items()},
            "scanned_pages": native.scanned_pages,
            "pictures_per_page": {str(n): p.image_count for n, p in native.pages.items()},
            "ingestion_notes": native.notes,
            "ocr": {
                "engine": "paddleocr" if cfg.docling.ocr_enabled else None,
                "detection_model": cfg.docling.ocr_detection_model_name if cfg.docling.ocr_enabled else None,
                "recognition_model": cfg.docling.ocr_recognition_model_name if cfg.docling.ocr_enabled else None,
                "scanned_pages": native.scanned_pages,
            },
        })

        output_files = {
            "final_response": str(final_response_path),
            "markdown_report": str(markdown_path),
            "evidence": str(evidence_path),
        }
        if preserve_intermediate:
            docling_json = destination / f"{source.stem}_docling.json"
            docling_md = destination / f"{source.stem}_docling.md"
            docling_doc.save_as_json(docling_json)
            docling_doc.save_as_markdown(docling_md)
            output_files["docling_json"] = str(docling_json)
            output_files["docling_markdown"] = str(docling_md)

        # 5. Only the final response goes to MongoDB, unchanged, and is read back.
        mongo_result = save_final_response(final_document, cfg.mongo, client=mongo_client)

        return {
            "status": "completed",
            "source_file": str(source),
            "source_format": native.source_format,
            "layout": used_layout,
            "entity_name": discovered_name,
            "subject_detection": final_document["entity"].get("detection"),
            "pages": native.total_pages,
            "processing_errors": len(final_document["processing_errors"]),
            "ingestion_notes": native.notes,
            "mongo": mongo_result,
            "output_files": output_files,
        }


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    entity_name: str | None = None,
    preserve_intermediate: bool = False,
    layout: str | None = None,
) -> dict[str, Any]:
    return OSINTPipeline().run(
        input_path=input_path,
        output_dir=output_dir,
        entity_name=entity_name,
        preserve_intermediate=preserve_intermediate,
        layout=layout,
    )
