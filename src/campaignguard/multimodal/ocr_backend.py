"""Genuine local ONNX OCR backend (RapidOCR) replacing hardcoded pixel-box heuristics."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class RapidOcrEngine:
    """Thread-safe wrapper around rapidocr-onnxruntime for genuine multi-orientation image OCR."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine: Any = None

    def _get_engine(self) -> Any:
        with self._lock:
            if self._engine is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]
                except ImportError as exc:
                    raise RuntimeError(
                        "rapidocr-onnxruntime is required for local genuine OCR inspection."
                    ) from exc
                self._engine = RapidOCR()
            return self._engine

    def extract_text(self, image: Image.Image) -> dict[str, Any]:
        """Run detection + recognition across the entire image and return recognized lines & confidences."""
        rgb = image.convert("RGB")
        # RapidOCR consumes numpy BGR/RGB arrays cleanly; convert RGB -> BGR for OpenCV compatibility
        arr = np.asarray(rgb)[:, :, ::-1].copy()
        engine = self._get_engine()
        with self._lock:
            result, elapsed = engine(arr)
        lines: list[dict[str, Any]] = []
        texts: list[str] = []
        if result:
            for item in result:
                box, txt, conf = item[0], str(item[1]).strip(), float(item[2])
                if txt:
                    texts.append(txt)
                    lines.append({"text": txt, "confidence": round(conf, 4), "box": box})
        return {
            "text": " ".join(texts),
            "lines": lines,
            "engine": "rapidocr_onnxruntime",
            "elapsed_sec": elapsed,
        }

    def extract_text_from_path(self, image_path: Path) -> dict[str, Any]:
        with Image.open(image_path) as im:
            return self.extract_text(im)


_DEFAULT_OCR: RapidOcrEngine | None = None


def get_default_ocr_callback():
    """Return a reusable callable matching MultimodalVerifier.ocr_callback signature."""
    global _DEFAULT_OCR
    if _DEFAULT_OCR is None:
        _DEFAULT_OCR = RapidOcrEngine()
    return _DEFAULT_OCR.extract_text
