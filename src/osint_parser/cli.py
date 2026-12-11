#cli.py
"""Command-line interface for the OSINT document pipeline (Docling)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract evidence from a document (PDF, DOCX, PPTX, XLSX, HTML, Markdown, CSV, "
            "text or image), detect the subject, and save the final report to a JSON file "
            "and to MongoDB (the same document in both)."
        )
    )
    parser.add_argument("input", type=Path, nargs="?", help="Path to the source document.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory. Uses the configured directory when omitted.")
    parser.add_argument("--entity", default=None,
                        help="Optional explicit entity name. Otherwise it is detected from the first page.")
    parser.add_argument(
        "--layout", choices=("auto", "account", "dossier"), default=None,
        help=("Output structure. 'account' = report on one online account (entity with "
              "platform/username, no related_entities, only real accounts). 'dossier' = "
              "everything else. 'auto' (default) decides from the first page."),
    )
    parser.add_argument("--preserve-intermediate", action="store_true",
                        help="Also save Docling's own JSON and Markdown of the document.")
    parser.add_argument("--no-mongo", action="store_true",
                        help="Write the JSON file only; do not touch MongoDB.")
    parser.add_argument("--no-ocr", action="store_true",
                        help="Disable PaddleOCR for embedded images and scanned pages.")
    parser.add_argument("--verify", type=Path, default=None, metavar="FINAL_RESPONSE_JSON",
                        help="Do not run the pipeline: check that this saved JSON equals the "
                             "document stored in MongoDB.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        from osint_parser.config import CONFIG

        if args.verify:
            from osint_parser.storage import verify_json_file

            result = verify_json_file(args.verify, CONFIG.mongo)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["identical"] else 2

        if not args.input:
            parser.error("Give an input document (or use --verify).")
        input_path = args.input.expanduser().resolve()
        if not input_path.is_file():
            parser.error(f"Input file does not exist: {input_path}")

        if args.no_mongo:
            CONFIG.mongo.enabled = False
        if args.no_ocr:
            CONFIG.docling.ocr_enabled = False

        entity_name = args.entity.strip() if args.entity and args.entity.strip() else None

        from osint_parser.pipeline import OSINTPipeline

        result = OSINTPipeline().run(
            input_path=input_path,
            output_dir=args.output,
            entity_name=entity_name,
            preserve_intermediate=args.preserve_intermediate,
            layout=args.layout,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    except Exception as exc:
        print(f"Pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
