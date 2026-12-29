"""사진 한 장 → 판정까지의 전체 흐름. 앱(app.py)과 평가 스크립트(eval/evaluate.py)가 함께 쓴다."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from PIL import Image

from .barcode import clean_code, read_barcodes
from .classifier import load_classifier
from .extract import build_ocr_label, split_segments
from .judge import judge
from .models import LabelInfo, Profile, Verdict
from .ocr import OCRResult, run_ocr
from .rules import get_rule


@dataclass
class Extraction:
    """사진에서 뽑은 결과 (건강 정보와 무관하므로 프로필을 바꿔도 다시 계산할 필요가 없다)."""

    ocr: OCRResult
    segments: list[str]
    confidences: list[float]
    labels: list[str]
    classifier: str
    barcodes: list[str] = field(default_factory=list)


def segment_ocr(ocr: OCRResult) -> tuple[list[str], list[float]]:
    segs, confs = [], []
    for line in ocr.lines:
        for s in split_segments(line.text):
            segs.append(s)
            confs.append(line.confidence)
    return segs, confs


def extract_from_image(img: Image.Image, country: str, engine: str | None = None,
                       prefer_ml: bool | None = None) -> Extraction:
    ocr = run_ocr(img, get_rule(country).ocr_langs, engine)
    segs, confs = segment_ocr(ocr)
    clf = load_classifier(prefer_ml)
    labels = clf.predict(segs)
    try:
        codes = read_barcodes(img)
    except Exception:
        codes = []
    return Extraction(ocr=ocr, segments=segs, confidences=confs, labels=labels,
                      classifier=clf.name, barcodes=codes)


def classify_text(text: str, prefer_ml: bool | None = None) -> tuple[list[str], list[str], str]:
    """붙여넣은 글자(사진 없이)를 줄 단위로 나누어 분류한다."""
    segs = [s for line in text.splitlines() for s in split_segments(line)]
    clf = load_classifier(prefer_ml)
    return segs, clf.predict(segs), clf.name


def ocr_label(segments: list[str], labels: list[str], confidence: float, country: str,
              user_verified: bool = False) -> LabelInfo:
    return build_ocr_label(segments, labels, confidence, country, user_verified)


def lookup(barcode: str, country: str, lookup_fn: Callable[[str, str], list[LabelInfo]]) -> list[LabelInfo]:
    code = clean_code(barcode)
    if not code:
        return []
    return lookup_fn(code, country)


def decide(profile: Profile, ocr_info: LabelInfo | None, officials: list[LabelInfo]) -> Verdict:
    return judge(profile, ocr_info, officials)
