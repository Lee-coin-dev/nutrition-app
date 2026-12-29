"""앱 전체에서 주고받는 데이터 구조."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from .i18n import t


class Level(IntEnum):
    """판정 단계. 숫자가 클수록 우선한다 (먹으면 안 됨 > 판단 불가 > 주의 > 먹어도 됨)."""

    SAFE = 0
    CAUTION = 1
    UNKNOWN = 2
    BLOCK = 3

    @property
    def emoji(self) -> str:
        return {Level.SAFE: "✅", Level.CAUTION: "⚠️", Level.UNKNOWN: "❓", Level.BLOCK: "⛔"}[self]

    @property
    def label(self) -> str:
        return {
            Level.SAFE: t("먹어도 됨", "OK to eat"),
            Level.CAUTION: t("주의", "Caution"),
            Level.UNKNOWN: t("판단 불가", "Can't tell"),
            Level.BLOCK: t("먹으면 안 됨", "Do not eat"),
        }[self]


# 정보 출처
SOURCE_OCR = "ocr"
SOURCE_OFF = "off"
SOURCE_MFDS = "mfds"
SOURCE_USDA = "usda"


def source_label(source: str) -> str:
    return {
        SOURCE_OCR: t("사진 인식", "Photo"),
        SOURCE_OFF: t("공식 DB · Open Food Facts", "Database · Open Food Facts"),
        SOURCE_MFDS: t("공식 DB · 식약처", "Database · Korea MFDS"),
        SOURCE_USDA: t("공식 DB · USDA FoodData Central", "Database · USDA FoodData Central"),
    }.get(source, source)


@dataclass
class Profile:
    """사용자 건강 정보. 세션에만 두고 저장하거나 외부로 보내지 않는다."""

    country: str = "KR"
    allergens: list[str] = field(default_factory=list)
    custom_terms: list[str] = field(default_factory=list)
    sugar_limit_g: float | None = None
    sodium_limit_mg: float | None = None


@dataclass
class Nutrients:
    sodium_mg: float | None = None
    sugar_g: float | None = None
    basis: str = ""  # 예: "1회 제공량(30g)", "100g", "총 내용량(300g)"
    serving: str = ""

    def has_any(self) -> bool:
        return self.sodium_mg is not None or self.sugar_g is not None


@dataclass
class LabelInfo:
    """한 정보 출처(사진 인식 또는 API 하나)에서 얻은 식품 정보."""

    source: str
    found: bool = False
    product_name: str = ""
    maker: str = ""
    category: str = ""  # 식품유형
    ingredients_text: str = ""
    allergen_text: str = ""  # 알레르기 표시 문장 / "Contains:" 문장
    allergen_tags: list[str] = field(default_factory=list)  # API가 준 알레르기 태그 (원문)
    cross_texts: list[str] = field(default_factory=list)  # 교차오염 문장 / traces 태그
    other_text: str = ""  # 분류상 '기타'인 글자 (제품명, 주소 등)
    nutrients: Nutrients = field(default_factory=Nutrients)
    confidence: float = 1.0  # OCR 평균 신뢰도 (API는 1.0)
    user_verified: bool = False  # 사용자가 인식 결과를 확인·수정함
    error: str = ""
    url: str = ""

    @property
    def source_label(self) -> str:
        return source_label(self.source)

    @property
    def is_official(self) -> bool:
        return self.source != SOURCE_OCR

    def has_ingredients(self) -> bool:
        return bool(self.ingredients_text.strip())

    def has_full_ingredients(self) -> bool:
        """'성분이 없다'의 근거로 쓸 수 있는 원재료 목록인지.
        식약처 품목제조보고는 '양파맛씨즈닝', '복합조미식품'처럼 세부 원료 없이 적혀 있어 해당하지 않는다."""
        return self.has_ingredients() and self.source != SOURCE_MFDS


@dataclass
class Match:
    """원문에서 찾은 알레르기 성분 하나."""

    allergen: str  # 알레르기 ID (예: "milk")
    word: str  # 원문에 있던 단어
    via: str  # "direct" (성분명 그대로) / "hidden" (숨은 성분 사전) / "tag" (API 태그) / "custom" (사용자 입력)
    certainty: str = "definite"  # definite / possible
    basis: str = ""  # 숨은 성분의 화학적 근거
    reference: str = ""  # 사전 출처
    source: str = ""  # 정보 출처 (SOURCE_*)


@dataclass
class Reason:
    level: Level
    message: str
    source: str = ""  # 정보 출처 라벨 (사람이 읽는 문구)
    words: list[str] = field(default_factory=list)  # 원문 단어
    detail: str = ""  # 화학적 근거 등


@dataclass
class Verdict:
    level: Level
    reasons: list[Reason]
    cross_warnings: list[Reason]
    sources_used: list[str]
    comparison: dict
    nutrients_used: Nutrients | None = None
    nutrients_source: str = ""

    @property
    def headline(self) -> str:
        return f"{self.level.emoji} {self.level.label}"
