"""화면 언어(한국어/영어). 판정 계산은 언어와 무관하고, 사람이 읽는 문구만 바뀐다.

- t(ko, en): 코드 안의 문구
- loc(text): 데이터(성분 사전 설명, 기준량, 오류)에 들어 있는 한국어 문구
언어는 접속자마다 따로 두어야 하므로 전역 변수가 아니라 ContextVar를 쓴다.
"""
from __future__ import annotations

import json
import re
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

LANGS = ("ko", "en")
_lang: ContextVar[str] = ContextVar("lang", default="ko")
_EN_FILE = Path(__file__).resolve().parent.parent / "data" / "explanations_en.json"

_REPORTED = re.compile(r"^(.+?)에서 보고된 식품 알레르겐: (.+?) \(([^()]+)\)\.$")
_PROTEINS = re.compile(r"\s*\(알레르겐 단백질: (.+)\)\s*$")
_VARIES = "정제 과정에서 단백질이 남는지는 제품마다 다르다."

# 앞에서부터 차례로 바꾼다
_PHRASES = [
    (r"1회 제공량", "per serving"), (r"총 내용량", "whole package"), (r"단위 내용량", "per unit"),
    (r"표시 기준 확인 필요", "check the basis on the label"),
    (r"Open Food Facts 오류", "Open Food Facts error"), (r"Open Food Facts 연결 실패", "Could not reach Open Food Facts"),
    (r"USDA API 키 없음", "No USDA API key"), (r"USDA 연결 실패", "Could not reach USDA"),
    (r"식약처 조회 실패: 연결 실패", "Could not reach the MFDS database"),
    (r"식약처 조회 실패: (\S+).*", r"MFDS database error: \1"),
    (r"규칙 기반", "word rules"), (r"머신러닝 \(TF-IDF \+ 로지스틱 회귀\)", "machine learning (TF-IDF + logistic regression)"),
    (r"직접 입력", "typed text"), (r"^없음$", "none"),
    (r"(\S)\(", r"\1 ("),
]


def set_lang(code: str) -> None:
    _lang.set(code if code in LANGS else "ko")


def lang() -> str:
    return _lang.get()


def t(ko: str, en: str) -> str:
    return en if _lang.get() == "en" else ko


@lru_cache(maxsize=1)
def _data() -> dict:
    with open(_EN_FILE, encoding="utf-8") as f:
        return json.load(f)


def loc(text: str) -> str:
    """짧은 데이터 문구(기준량, 엔진 이름, 오류). 모르는 문구는 원문 그대로 둔다."""
    if _lang.get() == "ko" or not text:
        return text
    for pat, en in _PHRASES:
        text = re.sub(pat, en, text)
    return text


def loc_basis(text: str) -> str:
    """성분 사전의 화학적 근거."""
    if _lang.get() == "ko" or not text:
        return text
    d = _data()
    m = _PROTEINS.search(text)
    proteins = f"(Allergen proteins: {m[1]})" if m else ""
    body = _PROTEINS.sub("", text)
    varies = _VARIES in body
    body = body.replace(_VARIES, "").strip()
    r = _REPORTED.match(body)
    if r:
        body = f"Food allergen reported in {r[1]}: {d['proteins'].get(r[2], r[2])} ({r[3]})."
    else:
        body = d["basis"].get(body, body)
    return " ".join(x for x in (body, d["varies"] if varies else "", proteins) if x)


def loc_reference(text: str) -> str:
    """성분 사전의 출처."""
    if _lang.get() == "ko" or not text:
        return text
    for ko, en in _data()["references"].items():
        text = text.replace(ko, en)
    return text
