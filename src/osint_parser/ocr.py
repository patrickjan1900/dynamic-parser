"""PaddleOCR adapter for image pixels; Docling is intentionally not used for OCR.

Docling remains responsible for document parsing, layout, tables and image extraction.
This module only recognises text in image pixels using the same independent
PP-OCRv6 detector/recognizer pair used by SRC(1).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from osint_parser.config import DoclingConfig
from osint_parser.geometry import Line


class PaddleOCRReader:
    """Lazy, reusable PP-OCRv6 detector + recognizer for PIL images."""

    def __init__(self, cfg: DoclingConfig) -> None:
        self.cfg = cfg
        self.detector: Any = None
        self.recognizer: Any = None
        self.paddle: Any = None
        self.layout_detector: Any = None

    def _model_path(self, name: str) -> Path:
        path = Path(self.cfg.ocr_model_directory).expanduser() / name
        if not path.is_dir():
            raise FileNotFoundError(f"PaddleOCR model directory not found: {path}")
        return path

    @staticmethod
    def _supported_kwargs(callable_object: Any, values: dict[str, Any]) -> dict[str, Any]:
        import inspect
        try:
            params = inspect.signature(callable_object).parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return values
            return {k: v for k, v in values.items() if k in params}
        except (TypeError, ValueError):
            return {}

    def _initialize(self) -> None:
        if self.detector is not None and self.recognizer is not None:
            return
        try:
            import paddle
            from paddleocr import TextDetection, TextRecognition
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR 3.x with TextDetection and TextRecognition is required."
            ) from exc

        self.paddle = paddle
        try:
            device = "cpu"
            if self.cfg.ocr_use_gpu and paddle.device.is_compiled_with_cuda():
                device = "gpu:0"

            det_name = self.cfg.ocr_detection_model_name
            rec_name = self.cfg.ocr_recognition_model_name
            self.detector = TextDetection(**self._supported_kwargs(TextDetection, {
                "model_name": det_name,
                "model_dir": str(self._model_path(det_name)),
                "device": device,
            }))
            self.recognizer = TextRecognition(**self._supported_kwargs(TextRecognition, {
                "model_name": rec_name,
                "model_dir": str(self._model_path(rec_name)),
                "device": device,
            }))
        except Exception as exc:
            self.detector = self.recognizer = None
            raise RuntimeError(f"Could not initialize PP-OCRv6: {exc}") from exc

    @staticmethod
    def _data(result: Any) -> dict[str, Any]:
        if isinstance(result, dict):
            data = result
        else:
            data = getattr(result, "json", None)
            data = data() if callable(data) else data
            if not isinstance(data, dict):
                data = {}
        nested = data.get("res", data)
        return nested if isinstance(nested, dict) else {}

    @staticmethod
    def _polygon(value: Any) -> list[list[float]]:
        if hasattr(value, "tolist"):
            value = value.tolist()
        points = []
        for point in value or []:
            if hasattr(point, "tolist"):
                point = point.tolist()
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    points.append([float(point[0]), float(point[1])])
                except (TypeError, ValueError):
                    pass
        return points

    @staticmethod
    def _crop(image: Any, polygon: list[list[float]]) -> Any | None:
        if not polygon:
            return None
        width, height = image.size
        left = max(0, int(min(p[0] for p in polygon)))
        top = max(0, int(min(p[1] for p in polygon)))
        right = min(width, int(max(p[0] for p in polygon)) + 1)
        bottom = min(height, int(max(p[1] for p in polygon)) + 1)
        return image.crop((left, top, right, bottom)) if right > left and bottom > top else None

    def _recognize(self, crop: Any) -> tuple[str, float]:
        if crop is None:
            return "", 0.0
        import numpy as np
        results = self.recognizer.predict(np.asarray(crop.convert("RGB")), batch_size=1)
        for result in results or []:
            data = self._data(result)
            texts = data.get("rec_texts", data.get("rec_text", []))
            scores = data.get("rec_scores", data.get("rec_score", []))
            if isinstance(texts, str):
                texts = [texts]
            elif hasattr(texts, "tolist"):
                texts = texts.tolist()
            if isinstance(scores, (int, float)):
                scores = [scores]
            elif hasattr(scores, "tolist"):
                scores = scores.tolist()
            if texts:
                try:
                    score = float(scores[0]) if scores else 0.0
                except (TypeError, ValueError):
                    score = 0.0
                return str(texts[0]).strip(), score
        return "", 0.0

    def __call__(self, image: Any) -> list[Line]:
        """Return OCR lines with boxes in the input image's pixel coordinates."""
        if not self.cfg.ocr_enabled:
            return []
        self._initialize()
        import numpy as np

        rgb = image.convert("RGB")
        image_array = np.asarray(rgb)
        results = self.detector.predict(image_array, batch_size=1)
        lines: list[Line] = []

        for result in results or []:
            data = self._data(result)
            polygons = data.get("dt_polys", [])
            det_scores = data.get("dt_scores", [])
            if hasattr(polygons, "tolist"):
                polygons = polygons.tolist()
            if hasattr(det_scores, "tolist"):
                det_scores = det_scores.tolist()

            for index, raw_polygon in enumerate(polygons or []):
                polygon = self._polygon(raw_polygon)
                if len(polygon) < 4:
                    continue
                text, rec_score = self._recognize(self._crop(rgb, polygon))
                if not text:
                    continue
                det_score = None
                try:
                    if index < len(det_scores):
                        det_score = float(det_scores[index])
                except (TypeError, ValueError):
                    pass
                threshold = self.cfg.ocr_min_confidence
                if rec_score < threshold or (det_score is not None and det_score < threshold):
                    continue
                box = [
                    min(p[0] for p in polygon), min(p[1] for p in polygon),
                    max(p[0] for p in polygon), max(p[1] for p in polygon),
                ]
                lines.append((box, text))
        return lines

    def _initialize_layout(self) -> None:
        if not self.cfg.layout_enabled or self.layout_detector is not None:
            return

        from paddleocr import LayoutDetection

        model_dir = (
            Path(self.cfg.ocr_model_directory).expanduser()
            / self.cfg.layout_model_name
        )
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Layout model directory not found: {model_dir}"
            )

        device = (
            "gpu:0"
            if self.cfg.layout_use_gpu
            and self.paddle is not None
            and self.paddle.device.is_compiled_with_cuda()
            else "cpu"
        )

        self.layout_detector = LayoutDetection(
            **self._supported_kwargs(LayoutDetection, {
                "model_name": self.cfg.layout_model_name,
                "model_dir": str(model_dir),
                "device": device,
            })
        )

    @staticmethod
    def _extract_field_value_tables(
        lines: list[Line],
    ) -> tuple[list[dict[str, Any]], list[Line]]:
        """Extract geometrically aligned FIELD | VALUE tables from OCR lines.

        Detects repeated FIELD/VALUE headers, associates labels and values by
        column position, preserves multiple OCR fragments within a value cell,
        and joins wrapped value lines.
        """
        indexed = []

        for index, (box, text) in enumerate(lines):
            text = " ".join(str(text or "").split())
            if not text or box is None or len(box) != 4:
                continue

            left, top, right, bottom = map(float, box)

            indexed.append({
                "index": index,
                "box": [left, top, right, bottom],
                "text": text,
                "cx": (left + right) / 2,
                "cy": (top + bottom) / 2,
                "height": max(1.0, bottom - top),
            })

        if len(indexed) < 4:
            return [], lines

        indexed.sort(key=lambda item: (item["cy"], item["cx"]))

        heights = sorted(item["height"] for item in indexed)
        median_height = heights[len(heights) // 2]

        row_tolerance = max(5.0, median_height * 0.65)
        max_row_gap = max(45.0, median_height * 2.5)

        # Group OCR detections into visual rows.
        visual_rows: list[list[dict[str, Any]]] = []

        for item in indexed:
            if (
                visual_rows
                and abs(
                    item["cy"]
                    - sum(entry["cy"] for entry in visual_rows[-1])
                    / len(visual_rows[-1])
                ) <= row_tolerance
            ):
                visual_rows[-1].append(item)
            else:
                visual_rows.append([item])

        for row in visual_rows:
            row.sort(key=lambda item: item["box"][0])

        def normalize(text: str) -> str:
            return "".join(
                ch for ch in text.upper()
                if ch.isalnum()
            )

        def join_value_parts(items: list[dict[str, Any]]) -> str:
            """Join OCR fragments belonging to the same value cell."""
            items = sorted(
                items,
                key=lambda item: (
                    item["box"][1],
                    item["box"][0],
                ),
            )

            parts = [item["text"] for item in items]

            if not parts:
                return ""

            # OCR may split a URL into overlapping text detections.
            if parts[0].lower().startswith(("http://", "https://")):
                return "".join(parts)

            return " ".join(parts)

        def append_continuation(current: str, continuation: str) -> str:
            """Join a wrapped OCR value without corrupting URLs."""
            current = current.rstrip()
            continuation = continuation.strip()

            if not current:
                return continuation

            if (
                current.lower().startswith(("http://", "https://"))
                and current.endswith("/")
            ):
                return current + continuation

            return current + " " + continuation

        # Find FIELD/VALUE headers.
        headers = []

        for row_index, row in enumerate(visual_rows):
            field_item = next(
                (
                    item for item in row
                    if normalize(item["text"]) == "FIELD"
                ),
                None,
            )

            value_item = next(
                (
                    item for item in row
                    if normalize(item["text"]) == "VALUE"
                ),
                None,
            )

            if (
                field_item is not None
                and value_item is not None
                and field_item["cx"] < value_item["cx"]
            ):
                headers.append({
                    "row_index": row_index,
                    "field_x": field_item["cx"],
                    "value_x": value_item["cx"],
                    "split_x": (
                        field_item["cx"] + value_item["cx"]
                    ) / 2,
                    # Only actual header cells belong to the table.
                    "header_cells": [field_item, value_item],
                })

        if not headers:
            return [], lines

        extracted: list[dict[str, Any]] = []
        consumed: set[int] = set()

        for header_index, header in enumerate(headers):
            start = header["row_index"]

            end = (
                headers[header_index + 1]["row_index"]
                if header_index + 1 < len(headers)
                else len(visual_rows)
            )

            rows: list[list[str]] = [["FIELD", "VALUE"]]

            table_items = list(header["header_cells"])

            consumed.update(
                item["index"]
                for item in header["header_cells"]
            )

            previous_y = sum(
                item["cy"]
                for item in header["header_cells"]
            ) / len(header["header_cells"])

            for visual_row in visual_rows[start + 1:end]:
                row_y = sum(
                    item["cy"] for item in visual_row
                ) / len(visual_row)

                if row_y - previous_y > max_row_gap:
                    break

                # A platform heading terminates the current table.
                if any(
                    normalize(item["text"]).startswith("PLATFORM")
                    for item in visual_row
                ):
                    break

                left_candidates = [
                    item for item in visual_row
                    if (
                        item["cx"] < header["split_x"]
                        and abs(
                            item["cx"] - header["field_x"]
                        ) <= 100
                    )
                ]

                right_candidates = [
                    item for item in visual_row
                    if (
                        item["cx"] >= header["split_x"]
                        and abs(
                            item["cx"] - header["value_x"]
                        ) <= 180
                    )
                ]

                left = min(
                    left_candidates,
                    key=lambda item: abs(
                        item["cx"] - header["field_x"]
                    ),
                    default=None,
                )

                # Preserve every matching right-column fragment.
                right_candidates.sort(
                    key=lambda item: (
                        item["box"][1],
                        item["box"][0],
                    )
                )

                if left is not None and right_candidates:
                    value = join_value_parts(right_candidates)

                    rows.append([left["text"], value])

                    table_items.append(left)
                    table_items.extend(right_candidates)

                    consumed.add(left["index"])
                    consumed.update(
                        item["index"]
                        for item in right_candidates
                    )

                    previous_y = row_y

                elif right_candidates and len(rows) > 1:
                    # Value-only detections continue the preceding value.
                    continuation = join_value_parts(right_candidates)

                    rows[-1][1] = append_continuation(
                        rows[-1][1],
                        continuation,
                    )

                    table_items.extend(right_candidates)

                    consumed.update(
                        item["index"]
                        for item in right_candidates
                    )

                    previous_y = row_y

            if len(rows) > 1:
                bounds = [
                    min(item["box"][0] for item in table_items),
                    min(item["box"][1] for item in table_items),
                    max(item["box"][2] for item in table_items),
                    max(item["box"][3] for item in table_items),
                ]

                extracted.append({
                    "kind": "table",
                    "index": len(extracted) + 1,
                    "box": bounds,
                    "score": 1.0,
                    "rows": rows,
                })

        residual = [
            (box, text)
            for index, (box, text) in enumerate(lines)
            if index not in consumed
        ]

        return extracted, residual

    def read_layout_regions(self, image: Any) -> list[dict[str, Any]] | None:
        """OCR detected table regions separately and OCR the remaining image.

        Returns None when layout detection is unavailable, fails, or finds no
        sufficiently confident table regions. In those cases the caller can
        use the normal whole-picture OCR path.
        """
        if not self.cfg.layout_enabled or not self.cfg.ocr_enabled:
            return None

        import numpy as np
        from PIL import Image, ImageDraw
        from osint_parser.geometry import group_table_rows

        try:
            self._initialize()
            self._initialize_layout()

            rgb = image.convert("RGB")
            array = np.asarray(rgb)
            results = self.layout_detector.predict(array, batch_size=1)

            boxes = []
            for result in results or []:
                data = self._data(result)
                for entry in data.get("boxes", []):
                    if not isinstance(entry, dict):
                        continue
                    if entry.get("label") != "table":
                        continue

                    try:
                        score = float(entry.get("score", 0.0))
                        coords = [float(v) for v in entry["coordinate"]]
                    except (TypeError, ValueError, KeyError):
                        continue

                    if score < self.cfg.layout_min_confidence or len(coords) != 4:
                        continue

                    left, top, right, bottom = coords
                    left = max(0, min(rgb.width, int(left)))
                    top = max(0, min(rgb.height, int(top)))
                    right = max(0, min(rgb.width, int(right)))
                    bottom = max(0, min(rgb.height, int(bottom)))

                    if right <= left or bottom <= top:
                        continue

                    boxes.append({
                        "box": [left, top, right, bottom],
                        "score": score,
                        "order": entry.get("order"),
                    })

            if not boxes:
                return None

            # Stable reading order. Layout model order may be null for tables.
            boxes.sort(key=lambda item: (
                item["box"][1],
                item["box"][0],
            ))

            output: list[dict[str, Any]] = []
            mask = Image.new("L", rgb.size, 0)
            draw = ImageDraw.Draw(mask)

            for index, entry in enumerate(boxes, 1):
                left, top, right, bottom = entry["box"]

                # Small padding prevents clipping border-adjacent characters.
                pad = 4
                crop_box = (
                    max(0, left - pad),
                    max(0, top - pad),
                    min(rgb.width, right + pad),
                    min(rgb.height, bottom + pad),
                )

                crop = rgb.crop(crop_box)
                ocr_lines = self(crop)
                rows = group_table_rows(ocr_lines)

                if rows:
                    output.append({
                        "kind": "table",
                        "index": index,
                        "box": list(crop_box),
                        "score": entry["score"],
                        "rows": rows,
                    })

                # Mask even if OCR returned no text: avoid duplicating the
                # table's pixels in the remaining-picture OCR.
                draw.rectangle(crop_box, fill=255)

            # OCR everything outside detected table regions.
            remaining = rgb.copy()
            remaining.paste((255, 255, 255), mask=mask)

            remaining_lines = self(remaining)

            # Second-stage extraction of tables missed by PP-DocLayoutV3.
            residual_tables, remaining_lines = (
                self._extract_field_value_tables(remaining_lines)
            )

            output.extend(residual_tables)

            # Preserve everything not assigned to a detected table.
            if remaining_lines:
                output.append({
                    "kind": "image",
                    "index": 0,
                    "box": [0, 0, rgb.width, rgb.height],
                    "score": 1.0,
                    "rows": None,
                    "lines": remaining_lines,
                })

            return output

        except Exception:
            # Caller records the failure and uses the existing OCR fallback.
            raise

    def release(self) -> None:
        self.layout_detector = None
        self.detector = None
        self.recognizer = None
        if self.paddle is not None:
            try:
                self.paddle.device.cuda.empty_cache()
            except Exception:
                pass


def build_pdf_pipeline_options(cfg: DoclingConfig) -> Any:
    """Docling parses PDF layout and tables; its OCR is always switched off."""
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions

    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=cfg.do_table_structure,
        generate_picture_images=True,
        images_scale=cfg.picture_scale,
        use_embedded_picture_images=cfg.use_embedded_picture_images,
        generate_parsed_pages=True,
        accelerator_options=AcceleratorOptions(
            device=cfg.device, num_threads=cfg.num_threads
        ),
    )
    if cfg.artifacts_path:
        options.artifacts_path = str(cfg.artifacts_path)
    return options


def make_picture_ocr(cfg: DoclingConfig) -> PaddleOCRReader | None:
    return PaddleOCRReader(cfg) if cfg.ocr_enabled and cfg.ocr_unread_pictures else None
