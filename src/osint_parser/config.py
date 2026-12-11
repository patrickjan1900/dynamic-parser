#config.py
"""Configuration for the Docling + Ollama OSINT document pipeline."""
from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()


def _env_path(name: str) -> Path | None:
    value = os.getenv(name)
    return Path(value).expanduser() if value else None


@dataclass(slots=True)
class ProjectConfig:
    output_dir: Path = Path("outputs")
    log_level: str = "INFO"


@dataclass(slots=True)
class DoclingConfig:
    """Everything Docling does: parsing, OCR, pictures, pagination."""

    # Formats handed to Docling. ".txt" is read as Markdown by Docling.
    formats: tuple[str, ...] = (
        "pdf", "image", "docx", "pptx", "xlsx", "html", "md", "csv", "asciidoc",
    )
    # Directory holding Docling's model files (offline use). Env: DOCLING_ARTIFACTS_PATH
    artifacts_path: Path | None = field(
        default_factory=lambda: _env_path("DOCLING_ARTIFACTS_PATH")
    )
    device: str = "auto"            # auto | cpu | cuda | mps
    num_threads: int = 4

    # --- OCR: Docling OCR is deliberately disabled; PaddleOCR handles pixels. ---
    ocr_enabled: bool = True
    ocr_use_gpu: bool = True
    ocr_min_confidence: float = 0.35
    ocr_model_directory: Path = field(
        default_factory=lambda: Path.home() / ".paddlex" / "official_models"
    )
    ocr_detection_model_name: str = "PP-OCRv6_medium_det"
    ocr_recognition_model_name: str = "PP-OCRv6_medium_rec"
    # Kept as rendering / image-quality controls, not OCR-engine selectors.
    ocr_scale: float = 2.0
    min_native_chars: int = 40
    # --- Layout detection for picture-contained tables ---------------------
    layout_enabled: bool = True
    layout_use_gpu: bool = False
    layout_model_name: str = "PP-DocLayoutV3"
    layout_min_confidence: float = 0.35

    do_table_structure: bool = True

    # --- Pictures (screenshots) ---------------------------------------------
    picture_scale: float = 3.0      # crop resolution for picture images
    use_embedded_picture_images: bool = True   # original image bytes when possible
    min_picture_px: int = 48        # ignore icons smaller than this (both sides)
    # Every eligible picture is OCR'd with the same PaddleOCR detector/recognizer.
    ocr_unread_pictures: bool = True
    scan_page_coverage: float = 0.70      # picture >= this share of a page = scanned page

    # --- Pages ---------------------------------------------------------------
    # Formats without page numbers (DOCX, HTML, Markdown, CSV...) are cut into
    # "virtual pages" of about this many characters, at heading boundaries.
    virtual_page_chars: int = 3500
    mark_headings: bool = True      # prompt marker [HEADING] for titles / section headers


@dataclass(slots=True)
class LLMConfig:
    enabled: bool = True
    host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    model: str = field(
        default_factory=lambda: os.getenv("OSINT_LLM_MODEL", "qwen2.5:7b-instruct")
    )
    num_ctx: int = 8192
    max_new_tokens: int = 4096
    temperature: float = 0.0
    timeout_seconds: int = 600
    min_native_chars: int = 40
    subject_context_chars: int = 4000
    # A page whose prompt is longer than this is sent in several requests.
    page_prompt_chars: int = 6000
    # Smallest piece a failing request is split into before giving up.
    min_split_chars: int = 400


@dataclass(slots=True)
class MongoConfig:
    enabled: bool = True
    uri: str = field(
        default_factory=lambda: (
            os.getenv("MONGODB_URI")
            or os.getenv("MONGO_URI")
            or "mongodb://127.0.0.1:27017"
        )
    )
    database: str = field(default_factory=lambda: os.getenv("MONGO_DB", "osint_db"))
    collection: str = field(default_factory=lambda: os.getenv("MONGO_COLLECTION", "documents"))
    # Read the stored document back and require it to equal the JSON file.
    verify_after_save: bool = True


@dataclass(slots=True)
class ParserConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    docling: DoclingConfig = field(default_factory=DoclingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    mongo: MongoConfig = field(default_factory=MongoConfig)
    # auto | account | dossier  (see structure.resolve_layout)
    layout: str = "auto"


CONFIG = ParserConfig()
