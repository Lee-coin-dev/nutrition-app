"""글자 인식 엔진 세 가지. 환경변수/secrets의 OCR_ENGINE으로 고른다.

- paddle (기본): PaddleOCR PP-OCRv5 모바일 모델. 실제 매장 사진 비교에서 한국어 인식이 가장 좋았다.
- easyocr: 기획서의 원래 선택. 한국어 인식이 약하지만 설치가 쉽다.
- tesseract: 가장 가볍다 (메모리가 작은 배포 환경용).
한 엔진이 실패하면 다음 엔진으로 넘어간다.

사진은 메모리에서만 다루고 디스크에 저장하지 않는다.
"""
from __future__ import annotations

import io
import logging
import os
import threading
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

try:  # 아이폰 HEIC 사진 지원
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # pragma: no cover
    pass

log = logging.getLogger(__name__)

MAX_SIDE = 1920  # 긴 변을 이 크기로 줄인다. 2560은 메모리를 2.9GB까지 써서 무료 서버 한도(2.7GB)를 넘는다. OCR_MAX_SIDE로 바꿀 수 있다
LOW_CONFIDENCE = 0.45  # 평균 신뢰도가 이보다 낮으면 '읽지 못함'으로 본다


@dataclass
class OCRLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1


@dataclass
class OCRResult:
    lines: list[OCRLine] = field(default_factory=list)
    engine: str = ""
    error: str = ""

    @property
    def mean_confidence(self) -> float:
        if not self.lines:
            return 0.0
        total = sum(len(l.text) for l in self.lines) or 1
        return sum(l.confidence * len(l.text) for l in self.lines) / total

    @property
    def texts(self) -> list[str]:
        return [l.text for l in self.lines]


def load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)  # 휴대폰 사진 회전 정보 반영
    return img.convert("RGB")


def max_side_setting() -> int:
    try:
        return max(960, min(2560, int(os.environ.get("OCR_MAX_SIDE", MAX_SIDE))))
    except ValueError:
        return MAX_SIDE


def shrink(img: Image.Image, max_side: int | None = None) -> Image.Image:
    max_side = max_side or max_side_setting()
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


def group_lines(items: list[tuple[str, float, tuple[int, int, int, int]]]) -> list[OCRLine]:
    """글자 상자들을 같은 높이끼리 묶어 한 줄로 만든다 (표 형태의 영양정보를 한 줄로 읽기 위해)."""
    items = sorted(items, key=lambda it: (it[2][1] + it[2][3]) / 2)
    rows: list[list] = []
    for it in items:
        y0, y1 = it[2][1], it[2][3]
        placed = False
        for row in rows:
            ry0 = sum(r[2][1] for r in row) / len(row)
            ry1 = sum(r[2][3] for r in row) / len(row)
            overlap = min(y1, ry1) - max(y0, ry0)
            if overlap > 0.5 * min(y1 - y0, ry1 - ry0):
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])
    out = []
    for row in rows:
        row.sort(key=lambda r: r[2][0])
        # 같은 높이라도 사이가 크게 벌어져 있으면 다른 칸(예: 영양정보 표 | 원재료)이므로 나눈다
        heights = sorted(r[2][3] - r[2][1] for r in row)
        gap_limit = 2.0 * heights[len(heights) // 2]
        pieces: list[list] = [[row[0]]]
        for r in row[1:]:
            if r[2][0] - pieces[-1][-1][2][2] > gap_limit:
                pieces.append([r])
            else:
                pieces[-1].append(r)
        for piece in pieces:
            text = " ".join(r[0] for r in piece).strip()
            if not text:
                continue
            n = sum(len(r[0]) for r in piece) or 1
            conf = sum(r[1] * len(r[0]) for r in piece) / n
            box = (min(r[2][0] for r in piece), min(r[2][1] for r in piece),
                   max(r[2][2] for r in piece), max(r[2][3] for r in piece))
            out.append(OCRLine(text, conf, box))
    # 칸을 나눴으므로 읽는 순서를 왼쪽 칸 → 오른쪽 칸, 위 → 아래로 다시 맞춘다
    return _reading_order(out)


def _reading_order(lines: list[OCRLine]) -> list[OCRLine]:
    """줄들을 세로 칸(column)으로 묶어 칸마다 위에서 아래로 읽는다."""
    if not lines:
        return lines
    cols: list[list[OCRLine]] = []
    for ln in sorted(lines, key=lambda l: l.box[0]):
        for col in cols:
            cx0 = min(l.box[0] for l in col)
            cx1 = max(l.box[2] for l in col)
            overlap = min(ln.box[2], cx1) - max(ln.box[0], cx0)
            if overlap > 0.5 * (ln.box[2] - ln.box[0]):
                col.append(ln)
                break
        else:
            cols.append([ln])
    cols.sort(key=lambda c: min(l.box[0] for l in c))
    return [l for c in cols for l in sorted(c, key=lambda l: l.box[1])]


_readers: dict = {}
_ocr_lock = threading.Lock()  # 여러 사람이 동시에 올려도 한 장씩 읽어 메모리가 넘치지 않게 한다


def _easyocr_reader(langs: tuple[str, ...]):
    key = tuple(langs)
    if key not in _readers:
        import easyocr

        _readers[key] = easyocr.Reader(list(langs), gpu=False, verbose=False)
    return _readers[key]


def _run_easyocr(img: Image.Image, langs: tuple[str, ...]) -> OCRResult:
    reader = _easyocr_reader(langs)
    raw = reader.readtext(np.array(img), detail=1, paragraph=False)
    items = []
    for box, text, conf in raw:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((text, float(conf), (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))))
    return OCRResult(lines=group_lines(items), engine="EasyOCR")


def _paddle(langs: tuple[str, ...]):
    key = ("paddle",) + tuple(langs)
    if key not in _readers:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        rec = "korean_PP-OCRv5_mobile_rec" if "ko" in langs else "en_PP-OCRv5_mobile_rec"
        _readers[key] = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name=rec,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=os.environ.get("OCR_MKLDNN", "0") == "1",  # 리눅스 CPU에서 오류가 나는 가속 기능은 끈다
        )
    return _readers[key]


def _run_paddle(img: Image.Image, langs: tuple[str, ...]) -> OCRResult:
    reader = _paddle(langs)
    res = reader.predict(np.array(img)[:, :, ::-1])  # RGB → BGR
    r = res[0]
    items = []
    for text, conf, box in zip(r["rec_texts"], r["rec_scores"], r["rec_boxes"]):
        x0, y0, x1, y1 = (int(v) for v in box)
        items.append((text, float(conf), (x0, y0, x1, y1)))
    return OCRResult(lines=group_lines(items), engine="PaddleOCR")


def _run_tesseract(img: Image.Image, langs: tuple[str, ...]) -> OCRResult:
    import pytesseract

    lang = "+".join({"ko": "kor", "en": "eng"}[l] for l in langs)
    d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
    items = []
    for i, text in enumerate(d["text"]):
        text = (text or "").strip()
        conf = float(d["conf"][i])
        if not text or conf < 0:
            continue
        items.append((text, conf / 100, (d["left"][i], d["top"][i],
                                         d["left"][i] + d["width"][i], d["top"][i] + d["height"][i])))
    return OCRResult(lines=group_lines(items), engine="Tesseract")


def engine_name() -> str:
    return os.environ.get("OCR_ENGINE", "paddle").lower()


def run_ocr(img: Image.Image, langs: tuple[str, ...] = ("ko", "en"), engine: str | None = None) -> OCRResult:
    engine = (engine or engine_name()).lower()
    img = shrink(img)
    runners = {"paddle": _run_paddle, "easyocr": _run_easyocr, "tesseract": _run_tesseract}
    order = [engine] + [e for e in ("paddle", "easyocr", "tesseract") if e != engine]
    errors = []
    for name in order:
        if name not in runners:
            continue
        try:
            with _ocr_lock:
                return runners[name](img, langs)
        except Exception as e:  # 한 엔진이 없거나 실패하면 다른 엔진으로
            log.warning("OCR engine %s failed: %s: %s", name, type(e).__name__, str(e)[:600])
            errors.append(f"{name}: {e}")
    return OCRResult(engine="없음", error=" / ".join(errors))
