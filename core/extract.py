"""분류된 줄에서 원재료 목록, 알레르기 표시, 교차오염 문장, 나트륨·당류 수치를 뽑는다."""
from __future__ import annotations

import re

from .matcher import ko_compact, normalize
from .models import SOURCE_OCR, LabelInfo, Nutrients

# 문장 나누기: 숫자 뒤가 아닌 마침표, 또는 '이 제품은'/'본 제품은'/'this product' 앞
_SENT_SPLIT = re.compile(r"(?<=[^\d\s][.。])\s*|(?=(?:이|본)\s*제품은)|(?=\bthis product\b)|(?=\bmay contain\b)", re.I)

_ING_HEAD = re.compile(
    r"^\s*(원\s*재\s*료\s*명?(\s*및\s*(함\s*량|원\s*산\s*지))*|원\s*료\s*명?(\s*및\s*함\s*량)?|ingredients?)\s*[:：\-]?\s*",
    re.I,
)
_ALG_HEAD = re.compile(
    r"^\s*(알\s*레\s*르\s*기\s*(유\s*발\s*물\s*질)?(\s*표\s*시)?|알\s*러\s*지|contains|allergens?|allergy\s+information)\s*[:：\-]?\s*",
    re.I,
)


def split_segments(line: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(line) if p and p.strip()]
    return parts or ([line.strip()] if line.strip() else [])


def fix_ocr_numbers(text: str) -> str:
    """수치 주변의 흔한 OCR 오류를 고친다: 85O mg → 850 mg, 850m9 → 850mg, 850rng → 850mg."""
    t = re.sub(r"(?<=\d)[oO](?=\d|\s*m?g\b)", "0", text)
    t = re.sub(r"(?<=[\dO])[oO](?=\d)", "0", t)
    t = re.sub(r"(?<=\d)\s*(m9|rng|mq|mj)(?![a-zA-Z])", "mg", t)
    t = re.sub(r"(?<=\d)q(?![a-zA-Z])", "g", t)  # 54.09q → 54.09g
    t = re.sub(r"(?<=\d)\s*9(?=\s*\d{1,3}\s*%)", "g ", t)  # '4 9 4%' → '4g 4%' (g를 9로 읽음)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)  # 1,200mg → 1200mg
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)  # 1,5g → 1.5g (유럽식 소수점)
    return t


# OCR이 '나트륨'을 '나트름', '나를', '나투륨'처럼 읽는 경우까지 받는다
_U = r"(?![a-zA-Z])"
_SODIUM = re.compile(r"(나\s*[트투드]?\s*[륨름룸를륭]|(?<![칼가-힣])[트투드]\s*[륨름룸]|sodium|soduim|sod1um)\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(mg|g)" + _U, re.I)
_SUGAR_KO = re.compile(r"(?<!첨가)[당땅탕]\s*류\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(g|mg)" + _U)
_SUGAR_EN_TOTAL = re.compile(r"total\s+sugars?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(g|mg)" + _U, re.I)
_SUGAR_EN = re.compile(r"(?<!added )(?<!add )\bsugars?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(g|mg)" + _U, re.I)

_BASIS_KO = [
    (re.compile(r"1\s*회\s*제\s*공\s*량\s*(?:\(?\s*(\d+(?:\.\d+)?\s*(?:g|ml|mL))\s*\)?)?"), "1회 제공량"),
    (re.compile(r"총\s*내\s*용\s*량\s*(?:\(?\s*(\d+(?:\.\d+)?\s*(?:g|ml|mL))\s*\)?)?\s*당?"), "총 내용량"),
    (re.compile(r"단\s*위\s*내\s*용\s*량\s*(?:\(?\s*(\d+(?:\.\d+)?\s*(?:g|ml|mL))\s*\)?)?\s*당?"), "단위 내용량"),
    (re.compile(r"(100\s*(?:g|ml|mL))\s*당"), "100g(ml)"),
]
_SERVING_EN = re.compile(r"serving\s+size\s*[:：]?\s*(.{1,30}?)(?:$|servings|calories|amount)", re.I)


def _to_mg(value: float, unit: str) -> float:
    return value * 1000 if unit.lower() == "g" else value


def _to_g(value: float, unit: str) -> float:
    return value / 1000 if unit.lower() == "mg" else value


def parse_nutrients(text: str, country: str = "KR") -> Nutrients:
    t = fix_ocr_numbers(text)
    n = Nutrients()
    m = _SODIUM.search(t)
    if m:
        n.sodium_mg = _to_mg(float(m.group(2)), m.group(3))
    m = _SUGAR_KO.search(t) or _SUGAR_EN_TOTAL.search(t) or _SUGAR_EN.search(t)
    if m:
        n.sugar_g = _to_g(float(m.group(1)), m.group(2))
    for pat, label in _BASIS_KO:
        bm = pat.search(t)
        if bm:
            amount = (bm.group(1) or "").replace(" ", "")
            if label == "100g(ml)":
                n.basis = amount
            else:
                n.basis = f"{label}({amount})" if amount else label
            break
    sm = _SERVING_EN.search(t)
    if sm:
        n.serving = sm.group(1).strip(" :")
        if not n.basis:
            n.basis = f"1회 제공량({n.serving})"
    if not n.basis and n.has_any():
        n.basis = "1회 제공량" if country == "US" else "표시 기준 확인 필요"
    return n


def strip_header(text: str, pattern: re.Pattern) -> str:
    return pattern.sub("", text, count=1).strip(" :：-")


def build_ocr_label(lines: list[str], labels: list[str], confidence: float, country: str,
                    user_verified: bool = False) -> LabelInfo:
    ing, alg, cross, nut, other = [], [], [], [], []
    for text, lab in zip(lines, labels):
        if lab == "ingredients":
            ing.append(strip_header(text, _ING_HEAD))
        elif lab == "allergen":
            alg.append(strip_header(text, _ALG_HEAD))
        elif lab == "cross_contamination":
            cross.append(text)
        elif lab == "nutrition":
            nut.append(text)
        else:
            other.append(text)
    nutrients = parse_nutrients("\n".join(nut), country)
    if not nutrients.has_any():  # 분류가 틀렸을 때를 대비해 전체 글자에서도 찾아본다
        nutrients = parse_nutrients("\n".join(lines), country)
    info = LabelInfo(
        source=SOURCE_OCR,
        found=bool(lines),
        ingredients_text=", ".join(x for x in ing if x),
        allergen_text=" ".join(x for x in alg if x),
        cross_texts=cross,
        nutrients=nutrients,
        confidence=confidence,
        user_verified=user_verified,
        other_text="\n".join(other),
    )
    return info


def ingredient_tokens(text: str) -> set[str]:
    """원재료 일치율 계산용 토큰: 괄호 속 원산지·함량은 빼고 원재료 이름만."""
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", normalize(text))
    parts = re.split(r"[,，、;/]+", t)
    out = set()
    for p in parts:
        p = re.sub(r"[\d.%]+", "", p)
        p = ko_compact(p).strip(" .:")
        if len(p) >= 2:
            out.add(p)
    return out


def script_of(text: str) -> str:
    hangul = len(re.findall(r"[가-힣]", text))
    latin = len(re.findall(r"[a-zA-Z]", text))
    if hangul == 0 and latin == 0:
        return "none"
    return "ko" if hangul >= latin else "en"
