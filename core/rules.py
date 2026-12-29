"""국가별 규칙: 알레르기 표시 대상, 나트륨·당류 기준치, 교차오염 문구, OCR 언어."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .i18n import lang, t

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 교차오염 문구 (공백을 뺀 한국어 / 소문자 영어로 비교)
CROSS_PHRASES_KO = [
    "같은제조시설", "동일한제조시설", "동일제조시설", "같은시설", "동일시설", "동일한시설",
    "같은제조라인", "동일라인", "동일한라인", "같은생산라인", "혼입될수", "혼입가능", "혼입되어",
    "제조시설에서제조", "시설에서제조하고", "함께제조", "같은공장",
]
CROSS_PHRASES_EN = [
    "may contain", "may also contain", "processed in a facility", "manufactured in a facility",
    "produced in a facility", "made in a facility", "packed in a facility", "packaged in a facility",
    "shared equipment", "same equipment", "shared facility", "same facility", "also processes",
    "also handles", "traces of", "may be present", "cross-contact", "cross contact",
]


KR_NOTE_EN = (
    "The 22 allergens in Annex 2 of the Enforcement Rule of Korea's Act on Labeling and Advertising of Foods "
    "(oyster, abalone and mussel are grouped under shellfish here). The amendment of 2026-11-26 added sesame, perilla, "
    "almond and cashew for a total of 26, in force from 2028-01-01 with early adoption allowed. "
    "Products made before then may not declare the 4 new ones, so always check the ingredient list."
)
US_NOTE_EN = "The 9 major food allergens under FALCPA and the FASTER Act (sesame since 2023-01-01)."


@dataclass(frozen=True)
class CountryRule:
    code: str
    label: str
    allergens: tuple[str, ...]
    new_2028: tuple[str, ...]
    list_note: str
    sodium_daily_mg: int
    sugar_daily_g: int
    sugar_daily_note: str
    ocr_langs: tuple[str, ...]
    label_format: str
    cross_example: str
    apis: tuple[str, ...]


@lru_cache(maxsize=1)
def load_allergen_data() -> dict:
    with open(DATA_DIR / "allergens.json", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_hidden_dictionary() -> list[dict]:
    with open(DATA_DIR / "hidden_ingredients.json", encoding="utf-8") as f:
        return json.load(f)["entries"]


@lru_cache(maxsize=1)
def load_allergen_db() -> list[dict]:
    """요환이가 만든 사전(data/source/Allergen_DB.py)을 변환한 파일. 없으면 빈 목록."""
    p = DATA_DIR / "allergen_db.json"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)["entries"]


def allergen_defs() -> dict:
    return load_allergen_data()["allergens"]


def allergen_name(aid: str) -> str:
    d = allergen_defs().get(aid)
    if not d:
        return aid
    return t(d["ko"], d["en"])


def expand_allergens(selected: list[str]) -> set[str]:
    """상위 분류를 하위 성분까지 펼친다. 예: 'fish' 선택 → {'fish', 'mackerel'}."""
    defs = allergen_defs()
    out: set[str] = set()
    stack = list(selected)
    while stack:
        a = stack.pop()
        if a in out:
            continue
        out.add(a)
        stack.extend(defs.get(a, {}).get("includes", []))
    return out


def parents_of(aid: str) -> set[str]:
    """이 성분을 포함하는 상위 분류. 예: 'mackerel' → {'fish'}."""
    return {k for k, v in allergen_defs().items() if aid in v.get("includes", [])}


def get_rule(country: str) -> CountryRule:
    return _rule(country, lang())


@lru_cache(maxsize=4)
def _rule(country: str, _lang: str) -> CountryRule:  # 문구가 언어마다 달라 언어별로 캐시한다
    data = load_allergen_data()["countries"][country]
    if country == "KR":
        return CountryRule(
            code="KR",
            label=t(data["label"], "Korea"),
            allergens=tuple(data["allergens"]),
            new_2028=tuple(data["new_2028"]),
            list_note=t(data["list_note"], KR_NOTE_EN),
            sodium_daily_mg=2000,
            sugar_daily_g=100,
            sugar_daily_note=t("한국 영양성분 기준치: 당류 1일 100g", "Korean daily value for sugars: 100g"),
            ocr_langs=("ko", "en"),
            label_format=t("영양정보 · 원재료명 · 알레르기 유발물질 표시",
                           "영양정보 (nutrition facts) · 원재료명 (ingredients) · 알레르기 유발물질 (allergens)"),
            cross_example="이 제품은 ○○를 사용한 제품과 같은 제조시설에서 제조하고 있습니다",
            apis=("off", "mfds"),
        )
    return CountryRule(
        code="US",
        label=t(data["label"], "US"),
        allergens=tuple(data["allergens"]),
        new_2028=tuple(data["new_2028"]),
        list_note=t(data["list_note"], US_NOTE_EN),
        sodium_daily_mg=2300,
        sugar_daily_g=50,
        sugar_daily_note=t("미국 첨가당 1일 기준(%DV) 50g", "US daily value for added sugars: 50g"),
        ocr_langs=("en",),
        label_format=t("Nutrition Facts · Ingredients · 'Contains:' 문구",
                       "Nutrition Facts · Ingredients · 'Contains:' statement"),
        cross_example="May contain ○○ / Processed in a facility that also processes ○○",
        apis=("off", "usda"),
    )


COUNTRIES = ("KR", "US")
