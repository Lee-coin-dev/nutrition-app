"""원재료·알레르기 문장에서 알레르기 성분(직접 표기 + 숨은 성분)을 찾는다."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .models import Match
from .rules import allergen_defs, load_allergen_db, load_hidden_dictionary

# 한 단어로 나누는 구분자: 쉼표, 괄호, 가운뎃점, 슬래시, 콜론, 숫자·퍼센트, 공백
_TOKEN_SPLIT = re.compile(r"[,，、·•/()\[\]{}<>:;：；\.\s%0-9]+")
_FREE_PHRASE = re.compile(r"\b[a-z]+(?:[- ][a-z]+)?[- ]free\b")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return text


def ko_compact(text: str) -> str:
    """한국어 비교용: 공백을 모두 뺀다 (OCR이 '대두 레시틴'처럼 띄어 읽어도 찾도록)."""
    return re.sub(r"\s+", "", normalize(text))


def en_clean(text: str) -> str:
    t = normalize(text)
    t = _FREE_PHRASE.sub(" ", t)  # gluten-free, dairy free 등은 지운다
    return re.sub(r"\s+", " ", t)


def tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_SPLIT.split(normalize(text)) if t}


@lru_cache(maxsize=2048)
def _en_pattern(word: str) -> re.Pattern:
    w = re.escape(word).replace(r"\ ", r"[\s-]+")
    return re.compile(rf"(?<![a-z]){w}(?:e?s)?(?![a-z])")


def _blank(text: str, word: str) -> str:
    return text.replace(word, "|" * len(word))


def _find_direct(text: str) -> list[Match]:
    out: list[Match] = []
    ko = ko_compact(text)
    en = en_clean(text)
    toks = tokens(text)
    for aid, d in allergen_defs().items():
        ko_t = ko
        for ex in d.get("exclude_ko", []):
            ko_t = _blank(ko_t, ex)
        en_t = en
        for ex in d.get("exclude_en", []):
            en_t = _en_pattern(ex).sub(lambda m: "|" * len(m.group(0)), en_t)
        found: list[str] = []
        for kw in d.get("keywords_ko", []):
            if kw in ko_t:
                found.append(kw)
        for kw in d.get("tokens_ko", []):
            if kw in toks:
                found.append(kw)
        for kw in d.get("keywords_en", []):
            m = _en_pattern(kw).search(en_t)
            if m:
                found.append(m.group(0))
        for w in dict.fromkeys(found):
            out.append(Match(allergen=aid, word=w, via="direct"))
    return out


def _all_entries() -> list[dict]:
    """숨은 성분 사전 두 개를 합친다: hidden_ingredients.json(앱 기본) + allergen_db.json(요환이 사전)."""
    return load_hidden_dictionary() + load_allergen_db()


@lru_cache(maxsize=1)
def _hidden_names() -> list[tuple[str, str, dict]]:
    """(언어, 이름, 사전 항목)을 긴 이름부터 정렬한다. 긴 이름이 먼저 소비되어
    '대두레시틴'이 일반 '레시틴'(대두/달걀 가능성)으로 다시 잡히지 않게 한다."""
    names: list[tuple[str, str, dict]] = []
    for e in _all_entries():
        if not e.get("allergens"):
            continue  # 알레르기 표시 대상과 연결되지 않은 식품은 '직접 입력'에서만 쓴다
        for n in e.get("ko", []):
            names.append(("ko", ko_compact(n), e))
        for n in e.get("en", []):
            names.append(("en", normalize(n), e))
    names.sort(key=lambda x: len(x[1]), reverse=True)
    return names


def _excluded_view(text_ko: str, text_en: str, e: dict) -> tuple[str, str]:
    """사전 항목이 가리키는 알레르기의 제외 단어(예: 우유 → '코코아버터')를 지운 글자."""
    defs = allergen_defs()
    for aid in e.get("allergens", []):
        for ex in defs.get(aid, {}).get("exclude_ko", []):
            text_ko = _blank(text_ko, ex)
        for ex in defs.get(aid, {}).get("exclude_en", []):
            text_en = _en_pattern(ex).sub(lambda m: "|" * len(m.group(0)), text_en)
    for ex in e.get("exclude", []):
        text_ko = _blank(text_ko, ko_compact(ex))
    return text_ko, text_en


def _match_entry_name(lang: str, name: str, e: dict, ko: str, en: str, toks: set[str]):
    """이름 하나가 글자에 있으면 (찾은 단어, 시작, 끝)을 돌려준다."""
    ko_v, en_v = _excluded_view(ko, en, e)
    if lang == "ko":
        if len(name) <= 1 or e.get("token_only"):
            return (name, -1, -1) if name in toks else None
        i = ko_v.find(name)
        return (name, i, i + len(name)) if i >= 0 else None
    m = _en_pattern(name).search(en_v)
    return (m.group(0), m.start(), m.end()) if m else None


def _find_hidden(text: str) -> list[Match]:
    out: list[Match] = []
    ko = ko_compact(text)
    en = en_clean(text)
    toks = tokens(text)
    for lang, name, e in _hidden_names():
        hit = _match_entry_name(lang, name, e, ko, en, toks)
        if not hit:
            continue
        word, a, b = hit
        if a >= 0:  # 찾은 자리를 지워 더 짧은 이름이 같은 자리에서 다시 잡히지 않게 한다
            if lang == "ko":
                ko = ko[:a] + "|" * (b - a) + ko[b:]
            else:
                en = en[:a] + "|" * (b - a) + en[b:]
        for aid in e["allergens"]:
            out.append(
                Match(
                    allergen=aid,
                    word=word,
                    via="hidden",
                    certainty=e.get("certainty", "definite"),
                    basis=e.get("basis", ""),
                    reference=e.get("source", ""),
                )
            )
    return out


def find_allergens(text: str, source: str = "") -> list[Match]:
    """문장에서 찾은 모든 알레르기 성분 (사용자 조건과 상관없이 전부)."""
    if not text or not text.strip():
        return []
    matches = _find_direct(text) + _find_hidden(text)
    seen: set[tuple[str, str, str]] = set()
    out = []
    for m in matches:
        key = (m.allergen, m.word, m.via)
        if key in seen:
            continue
        seen.add(key)
        m.source = source
        out.append(m)
    return out


def expand_custom_term(term: str) -> list[str]:
    """직접 입력한 식품을 사전의 다른 이름까지 넓힌다. 예: '키위' → 골드키위, Gold kiwifruit, Actinidia chinensis ..."""
    t = ko_compact(term)
    names = [term]
    for e in _all_entries():
        food = ko_compact(e.get("food", ""))
        if t and (t == food or t == ko_compact(e.get("name", "")) or t in (ko_compact(n) for n in e.get("en", []))):
            names += e.get("ko", []) + e.get("en", [])
    return list(dict.fromkeys(names))


def find_custom_terms(text: str, terms: list[str], source: str = "") -> list[Match]:
    """사용자가 직접 입력한 피해야 할 성분 (예: '키위', 'mango')."""
    out = []
    ko = ko_compact(text)
    en = en_clean(text)
    toks = tokens(text)
    for t in terms:
        t = t.strip()
        if not t:
            continue
        for name in expand_custom_term(t):
            word = None
            if re.search(r"[a-zA-Z]", name) and not re.search(r"[가-힣]", name):
                m = _en_pattern(normalize(name)).search(en)
                word = m.group(0) if m else None
            else:
                n = ko_compact(name)
                excl = next((e.get("exclude", []) for e in _all_entries() if e.get("name") == name), [])
                ko_v = ko
                for ex in excl:
                    ko_v = _blank(ko_v, ko_compact(ex))
                token_only = len(n) <= 1 or any(e.get("token_only") and e.get("name") == name for e in _all_entries())
                if (n in toks) if token_only else (n in ko_v):
                    word = name
            if word:
                out.append(Match(allergen=f"custom:{t}", word=word, via="custom", source=source))
                break
    return out


def allergen_ids(matches: list[Match], include_possible: bool = True) -> set[str]:
    return {m.allergen for m in matches if include_possible or m.certainty == "definite"}
