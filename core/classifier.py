"""OCR 줄 분류: 영양성분 / 원재료 / 알레르기 표시 / 교차오염 / 기타.

규칙 기반 분류기(RuleClassifier)와 scikit-learn 모델(MLClassifier)이 있다.
둘 다 마지막에 같은 '문맥 보정'을 거친다. 원재료 목록은 여러 줄에 걸쳐 이어지기 때문에,
'원재료명' 제목 다음 줄들은 다음 제목이 나올 때까지 원재료로 본다.
"""
from __future__ import annotations

import re
from pathlib import Path

from .matcher import ko_compact, normalize
from .rules import CROSS_PHRASES_EN, CROSS_PHRASES_KO

LABELS = ("nutrition", "ingredients", "allergen", "cross_contamination", "other")
LABEL_KO = {
    "nutrition": "영양성분",
    "ingredients": "원재료",
    "allergen": "알레르기 표시",
    "cross_contamination": "교차오염",
    "other": "기타",
}

MODEL_PATH = Path(__file__).resolve().parent.parent / "ml" / "line_classifier.joblib"

_NUTRI_KO = ["영양정보", "영양성분", "나트륨", "탄수화물", "당류", "지방", "트랜스", "포화", "콜레스테롤",
             "단백질", "열량", "칼로리", "kcal", "기준치", "1일영양", "총내용량", "1회제공량", "식이섬유", "칼슘"]
_NUTRI_EN = ["nutrition facts", "serving size", "servings per", "calories", "total fat", "saturated fat",
             "trans fat", "cholesterol", "sodium", "carbohydrate", "dietary fiber", "total sugars",
             "added sugars", "protein", "vitamin", "calcium", "iron", "potassium", "daily value", "% dv", "amount per serving"]
_ING_HEAD_KO = ["원재료명", "원재료", "원료명", "원료및함량", "재료명"]
_ING_HEAD_EN = ["ingredients", "ingredient"]
_ALG_KO = ["알레르기", "알러지", "알레르겐", "유발물질"]
_ALG_EN_RE = re.compile(r"^\s*(contains|allergens?|allergy (information|advice))\b", re.I)
_OTHER_HEAD_KO = ["제조원", "판매원", "유통기한", "소비기한", "보관방법", "품목보고", "내용량", "식품유형",
                  "제조사", "수입원", "원산지표시", "반품", "교환", "소비자상담", "포장재질", "분리배출", "주의사항"]
_OTHER_HEAD_EN = ["distributed by", "manufactured by", "best by", "best before", "keep refrigerated",
                  "store in", "net wt", "net weight", "product of", "www.", "questions", "call "]

_NUM_UNIT = re.compile(r"\d+(?:[.,]\d+)?\s*(mg|g|kcal|%|mcg|ml)(?![a-zA-Z])", re.I)
# 원재료 목록에 자주 나오는 말 (첨가물·원산지 표시)
_ING_WORDS_KO = ["설탕", "정제소금", "소금", "색소", "향료", "유화제", "감미료", "보존료", "산도조절제", "추출물", "분말",
                 "엑기스", "시럽", "가루", "전분", "물엿", "과당", "포도당", "덱스트린", "국산", "외국산", "미국산", "중국산",
                 "호주산", "농축액", "페이스트", "팜유", "대두유", "식물성유지", "가공유지", "쇼트닝", "효소", "정제수",
                 "글루탐산", "나트륨(", "산나트륨", "칼슘", "검", "시즈닝", "조미", "혼합제제", "유지", "버터", "분유"]
_ING_WORDS_EN = ["sugar", "salt", "flour", "oil", "starch", "syrup", "natural flavor", "artificial flavor", "lecithin",
                 "color", "extract", "powder", "vitamin", "niacin", "riboflavin", "folic acid", "thiamin", "water", "corn"]
# 영양성분 이름 뒤에 바로 수치가 오는 경우만 영양성분으로 본다 ('메타인산나트륨'은 첨가물)
_NUTRI_VALUE = re.compile(r"(?<![가-힣])(나\s*트\s*륨|탄\s*수\s*화\s*물|당\s*류|지\s*방|단\s*백\s*질|콜\s*레\s*스\s*테\s*롤|칼\s*슘|열\s*량)\s*[:：]?\s*\d", re.I)


def list_commas(text: str) -> int:
    """목록을 나누는 쉼표 수 (5,000 같은 숫자 속 쉼표는 빼고)."""
    return len(re.findall(r"(?<!\d)[,，、]|[,，、](?!\d)", text))


def ingredient_score(text: str) -> int:
    k = ko_compact(text)
    e = normalize(text)
    return sum(w in k for w in _ING_WORDS_KO) + sum(w in e for w in _ING_WORDS_EN)


def is_cross_contamination(text: str) -> bool:
    k = ko_compact(text)
    e = normalize(text)
    return any(p in k for p in CROSS_PHRASES_KO) or any(p in e for p in CROSS_PHRASES_EN)


def _starts_with_any(compact: str, heads: list[str]) -> bool:
    return any(compact.startswith(h) for h in heads)


def allergen_name_ratio(text: str) -> tuple[int, int]:
    """(줄에서 찾은 알레르기 이름 수, 이름을 빼고 남은 한글 글자 수). '계란우유밀다' → (3, 1)"""
    from .rules import allergen_defs

    k = re.sub(r"[^가-힣]", "", ko_compact(text))
    names = sorted({kw for d in allergen_defs().values() for kw in d.get("keywords_ko", []) + d.get("tokens_ko", [])
                    if len(kw) >= 1}, key=len, reverse=True)
    found = 0
    for n in names:
        if n in k:
            found += k.count(n)
            k = k.replace(n, "")
    return found, len(k)


def rule_label(text: str) -> str:
    """한 줄만 보고 정하는 규칙 분류."""
    k = ko_compact(text)
    e = normalize(text).strip()
    if not k:
        return "other"
    if is_cross_contamination(text):
        return "cross_contamination"
    if re.match(r"^[^가-힣]*(이|본)제품은", k) and re.search(r"사용한|가능성|혼입|같은|동일", k):
        return "cross_contamination"  # '이 제품은 (알레르기 발생 가능성이 있는) ○○를 사용한 제품과 …'
    if any(h in k for h in _ALG_KO) or _ALG_EN_RE.search(e):
        return "allergen"
    if re.search(r"(함유|합유|함요|포함)(하고있|되어있|합니다|됨|$)", k) and len(k) <= 80 and not _starts_with_any(k, _ING_HEAD_KO):
        return "allergen"  # 한국 라벨: '밀, 대두, 계란 함유'
    if _starts_with_any(k, _ING_HEAD_KO) or any(e.startswith(h) for h in _ING_HEAD_EN):
        return "ingredients"
    if "원재료명" in k or re.search(r"\bingredients?\s*:", e):
        return "ingredients"  # 제목이 줄 중간에 있는 경우 (칸이 섞여 읽힘)
    found, rest = allergen_name_ratio(text)
    if found >= 2 and rest <= 2 and list_commas(text) <= found:
        return "allergen"  # '계란우유밀다'처럼 '함유'가 잘린 알레르기 표시
    if _starts_with_any(k, _OTHER_HEAD_KO) or any(e.startswith(h) for h in _OTHER_HEAD_EN):
        return "other"
    commas = list_commas(text)
    score = ingredient_score(text)
    if commas >= 2 and score >= 1 or score >= 3 or (commas >= 1 and score >= 2):
        return "ingredients"
    nutri_header = any(w in k for w in ("영양정보", "영양성분", "기준치", "kcal", "총내용량", "1회제공량")) or any(
        w in e for w in _NUTRI_EN)
    if _NUTRI_VALUE.search(text) or nutri_header:
        return "nutrition"
    if len(_NUM_UNIT.findall(text)) >= 2 and len(k) < 30:
        return "nutrition"
    if commas >= 2:
        return "ingredients"
    return "other"


def is_section_header(text: str) -> bool:
    k = ko_compact(text)
    e = normalize(text).strip()
    return (
        _starts_with_any(k, _ING_HEAD_KO + _OTHER_HEAD_KO)
        or any(e.startswith(h) for h in _ING_HEAD_EN + _OTHER_HEAD_EN)
        or any(h in k for h in _ALG_KO)
        or bool(_ALG_EN_RE.search(e))
        or "영양정보" in k
        or "nutrition facts" in e
    )


_NOTICE_START = re.compile(r"(이|본)제품은|thisproduct|thisfood")


def apply_context(lines: list[str], labels: list[str]) -> list[str]:
    """원재료 제목 다음에 이어지는 줄을 원재료로 묶고,
    여러 줄에 걸친 교차오염 문장('이 제품은 … 같은 제조시설에서 제조')을 한 덩어리로 묶는다."""
    out = list(labels)
    for i, lab in enumerate(labels):
        if lab != "cross_contamination" or _NOTICE_START.search(ko_compact(lines[i])):
            continue
        # 위로 4줄 안에 '이 제품은'이 있으면 그 사이 줄도 교차오염 문장이다
        for j in range(i - 1, max(-1, i - 5), -1):
            kj = ko_compact(lines[j])
            if out[j] == "cross_contamination" or (is_section_header(lines[j]) and not _NOTICE_START.search(kj)):
                break
            if _NOTICE_START.search(kj):
                for t in range(j, i):
                    out[t] = "cross_contamination"
                break
    in_ingredients = False
    for i, (text, lab) in enumerate(zip(lines, out)):
        if lab == "ingredients" and is_section_header(text):
            in_ingredients = True
            continue
        if is_section_header(text) or lab in ("cross_contamination", "allergen"):
            in_ingredients = False
            continue
        if in_ingredients:
            if lab == "nutrition" and _NUM_UNIT.search(text) and "," not in text:
                in_ingredients = False  # 영양성분표가 시작됨
                continue
            out[i] = "ingredients"
    # 한국 라벨은 '원재료명 → ○○ 함유 → 교차오염 문장' 순서다. '함유' 문장보다 뒤에 있고
    # 원재료 제목 블록에 속하지 않는 쉼표 목록은 원재료가 아니라 잘린 교차오염 목록일 가능성이 크다.
    # 이런 줄은 '기타'로 돌려, 거기서 찾은 성분은 ⛔가 아니라 ⚠️(직접 확인)로 알린다.
    seen_statement = False
    in_block = False
    for i, text in enumerate(lines):
        if out[i] == "allergen":
            seen_statement = True
            in_block = False
            continue
        if out[i] == "ingredients" and is_section_header(text):
            in_block = True
            continue
        if out[i] != "ingredients":
            if is_section_header(text):
                in_block = False
            continue
        if seen_statement and not in_block:
            found, _ = allergen_name_ratio(text)
            # 알레르기 이름이 많고 첨가물 같은 말이 없으면 잘린 교차오염 목록으로 본다
            out[i] = "cross_contamination" if found >= 3 and ingredient_score(text) == 0 else "other"
    return out


class RuleClassifier:
    name = "규칙 기반"

    def predict(self, lines: list[str]) -> list[str]:
        return apply_context(lines, [rule_label(t) for t in lines])


class MLClassifier:
    """scikit-learn 파이프라인 (TF-IDF 글자 n-gram + 로지스틱 회귀). ml/train.py로 만든다.
    교차오염 문구는 안전을 위해 규칙이 항상 우선한다 (놓치면 안 되는 경고)."""

    name = "머신러닝 (TF-IDF + 로지스틱 회귀)"

    def __init__(self, model):
        self.model = model

    def predict(self, lines: list[str]) -> list[str]:
        if not lines:
            return []
        preds = list(self.model.predict([normalize(t) for t in lines]))
        for i, t in enumerate(lines):
            r = rule_label(t)
            if r in ("cross_contamination", "allergen"):
                preds[i] = r
            elif r == "ingredients" and is_section_header(t):
                preds[i] = "ingredients"
        return apply_context(lines, preds)


def load_classifier(prefer_ml: bool | None = None):
    """줄 분류기를 고른다. 기본은 환경변수 LINE_CLASSIFIER (rule / ml, 기본 rule).
    씨앗 데이터로만 학습한 모델은 실제 사진에서 규칙보다 못했기 때문에(eval/results 참고),
    사람이 라벨을 붙인 진짜 데이터로 다시 학습해 평가가 좋아지면 ml로 바꾼다."""
    import os

    if prefer_ml is None:
        prefer_ml = os.environ.get("LINE_CLASSIFIER", "rule").lower() == "ml"
    if prefer_ml and MODEL_PATH.exists():
        try:
            import joblib

            return MLClassifier(joblib.load(MODEL_PATH))
        except Exception:  # 모델 파일이 깨졌거나 버전이 다르면 규칙으로 되돌아간다
            pass
    return RuleClassifier()
