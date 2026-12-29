"""바코드 인식 (pyzbar → OpenCV 순서로 시도). 실패하면 화면에서 숫자를 직접 입력한다."""
from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageOps


def clean_code(text: str | float | int | None) -> str:
    """'8 801045 383767', 4901330651688.0 같은 값을 숫자만 남긴 문자열로."""
    if text is None:
        return ""
    if isinstance(text, float):
        text = f"{text:.0f}"
    return re.sub(r"\D", "", str(text))


def gtin_valid(code: str) -> bool:
    """EAN-8, UPC-A(12), EAN-13, GTIN-14 검증 숫자 확인."""
    if not code.isdigit() or len(code) not in (8, 12, 13, 14):
        return False
    digits = [int(c) for c in code]
    check = digits.pop()
    total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(digits)))
    return (10 - total % 10) % 10 == check


def variants(code: str) -> list[str]:
    """API마다 자릿수 표기가 달라서 함께 조회할 후보. UPC-A 12자리 ↔ EAN-13 앞자리 0."""
    code = clean_code(code)
    out = [code]
    if len(code) == 12:
        out.append("0" + code)
    if len(code) == 13 and code.startswith("0"):
        out.append(code[1:])
    if len(code) == 14 and code.startswith("0"):
        out.append(code[1:])
    return list(dict.fromkeys(out))


def _pyzbar(img: Image.Image) -> list[str]:
    from pyzbar.pyzbar import ZBarSymbol, decode

    symbols = [ZBarSymbol.EAN13, ZBarSymbol.EAN8, ZBarSymbol.UPCA, ZBarSymbol.UPCE, ZBarSymbol.CODE128]
    return [r.data.decode("ascii", "ignore") for r in decode(img, symbols=symbols)]


def _opencv(img: Image.Image) -> list[str]:
    import cv2

    det = cv2.barcode.BarcodeDetector()
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    res = det.detectAndDecode(arr)
    texts = res[0] if isinstance(res[0], (list, tuple)) else [res[0]]
    return [t for t in texts if t]


def read_barcodes(img: Image.Image) -> list[str]:
    """사진에서 바코드 번호들을 읽는다. 검증 숫자가 맞는 것만 돌려준다."""
    gray = ImageOps.grayscale(img)
    w, h = gray.size
    tries = [gray]
    if max(w, h) > 2000:
        s = 2000 / max(w, h)
        tries.append(gray.resize((int(w * s), int(h * s))))
    tries.append(ImageOps.autocontrast(gray))
    tries += [gray.rotate(a, expand=True) for a in (90, 270, 180)]
    found: list[str] = []
    for engine in (_pyzbar, _opencv):
        for t in tries:
            try:
                for code in engine(t):
                    code = clean_code(code)
                    if gtin_valid(code) and code not in found:
                        found.append(code)
            except Exception:
                break  # 이 엔진은 설치되지 않음
            if found:
                return found
    return found
