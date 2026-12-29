"""판정 엔진.

결합 원칙
- 알레르기: 공식 DB와 사진 인식 중 '하나라도' 해당 성분이 있으면 해당 (안전 쪽).
- 수치: 공식 DB 우선, 없으면 사진 인식 값.
- 우선순위: ⛔ 먹으면 안 됨 > ❓ 판단 불가 > ⚠️ 주의 > ✅ 먹어도 됨.
- 확신이 없으면 '먹어도 됨'을 내지 않는다.
"""
from __future__ import annotations

import re
from contextvars import ContextVar

from .extract import ingredient_tokens, script_of
from .i18n import lang, loc, loc_basis, loc_reference, t
from .matcher import allergen_ids, find_allergens, find_custom_terms
from .models import (SOURCE_MFDS, SOURCE_OCR, SOURCE_USDA, LabelInfo, Level, Match, Nutrients, Profile,
                     Reason, Verdict, source_label)
from .ocr import LOW_CONFIDENCE

from .rules import allergen_defs, allergen_name, expand_allergens, get_rule


# 여러 사람이 동시에 판정하므로 전역 목록이 아니라 실행 흐름마다 따로 둔다
_SELECTED: ContextVar[tuple[str, ...]] = ContextVar("selected", default=())


def _as_selected(aid: str) -> str:
    """사용자가 고른 이름으로 보고한다 (예: 미국에서 Fish를 고르고 연어가 나오면 'other_fish'가 아니라 'fish')."""
    if aid in _SELECTED.get():
        return aid
    for a in _SELECTED.get():
        if aid in expand_allergens([a]):
            return a
    return aid


def _target_hit(m: Match, targets: set[str]) -> tuple[bool, str]:
    """이 일치가 사용자 알레르기에 해당하는지. 상위 분류(예: '견과류')만 적혀 있고
    사용자가 하위 성분(예: 호두)을 골랐다면 '가능성'으로 해당 처리한다."""
    if m.allergen.startswith("custom:"):
        return True, m.allergen
    if m.allergen in targets:
        return True, _as_selected(m.allergen)
    children = set(allergen_defs().get(m.allergen, {}).get("includes", []))
    hit = children & targets
    if hit:
        m.certainty = "possible"
        return True, _as_selected(sorted(hit)[0])
    return False, ""


def _name(aid: str) -> str:
    if aid.startswith("custom:"):
        return aid.split(":", 1)[1]
    return allergen_name(aid).lower() if lang() == "en" else allergen_name(aid)  # 영어는 문장 중간에 들어간다


def _core_text(info: LabelInfo) -> str:
    return "\n".join(x for x in (info.ingredients_text, info.allergen_text) if x)


def _matches_for(info: LabelInfo, profile: Profile) -> tuple[list[Match], list[Match]]:
    """(원재료·알레르기 표시에서 찾은 것, 그 밖의 글자에서 찾은 것)"""
    core = find_allergens(_core_text(info), info.source)
    core += find_custom_terms(_core_text(info), profile.custom_terms, info.source)
    if info.allergen_tags:
        tag_text = ", ".join(info.allergen_tags)
        for m in find_allergens(tag_text, info.source) + find_custom_terms(tag_text, profile.custom_terms, info.source):
            m.via = "tag"
            core.append(m)
    other_text = "\n".join(x for x in (info.product_name, info.other_text) if x)
    other = find_allergens(other_text, info.source) + find_custom_terms(other_text, profile.custom_terms, info.source)
    return core, other


def _nutrient_pick(ocr: LabelInfo | None, officials: list[LabelInfo]) -> tuple[Nutrients, str, Nutrients, str]:
    """나트륨과 당류를 각각 공식 DB 우선으로 고른다. (나트륨 정보, 출처, 당류 정보, 출처)"""
    order = sorted([o for o in officials if o.found],
                   key=lambda o: 0 if o.source in (SOURCE_MFDS, SOURCE_USDA) else 1)
    if ocr is not None:
        order.append(ocr)
    na = su = None
    for src in order:
        if na is None and src.nutrients.sodium_mg is not None:
            na = src
        if su is None and src.nutrients.sugar_g is not None:
            su = src
    return (na.nutrients if na else Nutrients(), na.source_label if na else "",
            su.nutrients if su else Nutrients(), su.source_label if su else "")


def _basis_kind(b: str) -> str:
    if "100" in b and "1회" not in b:
        return "100g"
    if "1회" in b:
        return "serving"
    if "총" in b:
        return "total"
    return b


def compare(ocr: LabelInfo, officials: list[LabelInfo], country: str) -> dict:
    """사진 인식과 공식 DB가 서로 다른지 본다 (F15)."""
    result = {"compared": False, "allergen_only_ocr": [], "allergen_only_official": [],
              "ingredient_overlap": None, "same_script": None, "nutrient_diffs": [], "differs": False}
    offs = [o for o in officials if o.found and (o.has_full_ingredients() or o.allergen_tags)]
    if not offs or not ocr or not ocr.has_ingredients():
        return result
    result["compared"] = True
    scope = expand_allergens(list(get_rule(country).allergens))
    ocr_ids = allergen_ids(find_allergens(_core_text(ocr)), include_possible=False) & scope
    off_ids: set[str] = set()
    off_text = ""
    for o in offs:
        off_ids |= allergen_ids(find_allergens(_core_text(o)), include_possible=False)
        off_ids |= allergen_ids(find_allergens(", ".join(o.allergen_tags)), include_possible=False)
        off_text += " " + o.ingredients_text
    off_ids &= scope
    result["allergen_only_ocr"] = sorted(ocr_ids - off_ids)
    result["allergen_only_official"] = sorted(off_ids - ocr_ids)
    a, b = ingredient_tokens(ocr.ingredients_text), ingredient_tokens(off_text)
    same = script_of(ocr.ingredients_text) == script_of(off_text)
    result["same_script"] = same
    if a and b:
        result["ingredient_overlap"] = round(len(a & b) / min(len(a), len(b)), 2)
    for o in officials:
        if not o.found:
            continue
        if _basis_kind(o.nutrients.basis) != _basis_kind(ocr.nutrients.basis):
            continue
        for key, label in (("sodium_mg", t("나트륨", "Sodium")), ("sugar_g", t("당류", "Sugars"))):
            x, y = getattr(ocr.nutrients, key), getattr(o.nutrients, key)
            if x is None or y is None:
                continue
            if abs(x - y) > max(0.2 * max(x, y), 1.0 if key == "sugar_g" else 20):
                result["nutrient_diffs"].append((label, x, y, o.source_label))
    low_overlap = (same and len(a) >= 3 and len(b) >= 3
                   and result["ingredient_overlap"] is not None and result["ingredient_overlap"] < 0.3)
    result["differs"] = bool(result["allergen_only_ocr"] or result["allergen_only_official"]
                             or result["nutrient_diffs"] or low_overlap)
    result["low_overlap"] = low_overlap
    return result


def judge(profile: Profile, ocr: LabelInfo | None, officials: list[LabelInfo]) -> Verdict:
    rule = get_rule(profile.country)
    targets = expand_allergens(profile.allergens)
    _SELECTED.set(tuple(profile.allergens))
    sources = [s for s in ([ocr] if ocr and ocr.found else []) + [o for o in officials if o.found]]
    reasons: list[Reason] = []
    cross: list[Reason] = []

    # 1) 알레르기: 하나라도 있으면 먹으면 안 됨
    hits: dict[str, list[Match]] = {}
    other_hits: dict[str, list[Match]] = {}
    for s in sources:
        core, other = _matches_for(s, profile)
        for m in core:
            ok, key = _target_hit(m, targets)
            if ok:
                hits.setdefault(key, []).append(m)
        for m in other:
            ok, key = _target_hit(m, targets)
            if ok:
                other_hits.setdefault(key, []).append(m)
    # 알레르기 표시 문장이 잘려 '유 함유'처럼 이름 일부만 읽힌 경우: 내 알레르기 이름의 끝과 같으면 가능성으로 본다
    # 또 한 글자만 다르게 읽힌 경우('내두' ← 대두)도 가능성으로 본다
    for s in sources:
        if s.source != SOURCE_OCR or s.user_verified:
            continue
        for aid, word in near_miss_names(s.allergen_text, targets):
            if aid not in hits:
                hits.setdefault(aid, []).append(Match(allergen=aid, word=t(f"{word}(으)로 읽힘", f"read as {word}"), via="fragment",
                                                      certainty="possible", source=s.source))
        for frag in truncated_fragments(s.allergen_text):
            for aid in targets:
                name = allergen_defs().get(aid, {}).get("ko", "")
                base = name.split("(")[0]
                if aid not in hits and len(base) > len(frag) and base.endswith(frag):
                    hits.setdefault(aid, []).append(Match(allergen=aid, word=t(f"…{frag} 함유", f"…{frag} 함유 (contains)"), via="fragment",
                                                          certainty="possible", source=s.source))
    for aid, ms in hits.items():
        words = list(dict.fromkeys(m.word for m in ms))
        srcs = list(dict.fromkeys(_src_label(m.source) for m in ms))
        possible_only = all(m.certainty == "possible" for m in ms)
        hidden = [m for m in ms if m.via == "hidden" and m.basis]
        detail = ""
        if hidden:
            h = hidden[0]
            detail = (t(f"숨은 성분 '{h.word}' → {_name(aid)}: ", f"Hidden ingredient '{h.word}' → {_name(aid)}: ") + loc_basis(h.basis)
                      + (t(" (출처: ", " (Source: ") + loc_reference(h.reference) + ")" if h.reference else ""))
        msg = (t(f"{_name(aid)} 성분이 들어 있을 수 있습니다 (원료가 분명하지 않아 안전 쪽으로 판정)",
                 f"May contain {_name(aid)} (the source is unclear, so this is judged on the safe side)")
               if possible_only else t(f"{_name(aid)} 성분이 들어 있습니다", f"Contains {_name(aid)}"))
        reasons.append(Reason(Level.BLOCK, msg, ", ".join(srcs), words, detail))

    # 2) 판단 불가: 원재료를 읽지 못했고 API에도 원재료가 없음
    # 식약처 원재료는 세부 원료가 빠져 있어 위험을 찾는 데만 쓰고, 안전하다는 근거로는 쓰지 않는다
    official_ing = any(o.found and o.has_full_ingredients() for o in officials)
    # 원재료를 '읽었다'고 보려면 원재료 이름이 3개 이상 있어야 한다 (가격·숫자 조각을 원재료로 착각하지 않게)
    ocr_ing = bool(ocr and ocr.has_ingredients()
                   and (ocr.user_verified or len(ingredient_tokens(ocr.ingredients_text)) >= 3))
    ocr_ok = bool(ocr and (ocr.confidence >= LOW_CONFIDENCE or ocr.user_verified))
    ingredients_known = official_ing or (ocr_ing and ocr_ok)
    if not ingredients_known:
        why = []
        if ocr is None or not ocr.found:
            why.append(t("사진에서 글자를 읽지 못했습니다", "No text could be read from the photo"))
        elif not ocr_ing:
            why.append(t("사진에서 원재료명을 찾지 못했습니다", "No ingredient list was found in the photo"))
        elif not ocr_ok:
            why.append(t(f"글자 인식 신뢰도가 낮습니다 ({ocr.confidence:.0%})",
                         f"Text recognition confidence is low ({ocr.confidence:.0%})"))
        if not any(o.found for o in officials):
            why.append(t("식품 DB에서도 이 제품을 찾지 못했습니다", "This product was not found in the food databases"))
        elif any(o.found and o.has_ingredients() for o in officials):
            why.append(t("식약처 원재료 정보에는 씨즈닝 같은 복합원재료의 세부 성분과 알레르기 표시가 없어 안전하다고 판단할 수 없습니다",
                         "Korea MFDS ingredient data leaves out allergen statements and what is inside compound ingredients such as seasonings, so it cannot show that a product is safe"))
        else:
            why.append(t("식품 DB에 원재료 정보가 없습니다", "The food databases have no ingredient list for it"))
        reasons.append(Reason(Level.UNKNOWN, t(" / ", ". ").join(why)
                              + t(". 포장의 원재료명을 직접 확인하세요.", ". Check the ingredient list on the package yourself.")))

    # 3) 주의: 기준치 초과, 교차오염, 정보 불일치, 원재료 외 부분에서 발견
    na, na_src, su, su_src = _nutrient_pick(ocr, officials)
    if profile.sodium_limit_mg is not None:
        if na.sodium_mg is None:
            reasons.append(Reason(Level.CAUTION, t("나트륨 수치를 찾지 못해 기준치와 비교하지 못했습니다",
                                                    "No sodium value was found, so it could not be compared with your limit")))
        elif na.sodium_mg > profile.sodium_limit_mg:
            pct = na.sodium_mg / rule.sodium_daily_mg
            reasons.append(Reason(Level.CAUTION,
                                  t(f"나트륨 {na.sodium_mg:g}mg ({na.basis or '기준 미상'}) — 내 기준 {profile.sodium_limit_mg:g}mg 초과 "
                                    f"(1일 기준치 {rule.sodium_daily_mg:,}mg의 {pct:.0%})",
                                    f"Sodium {na.sodium_mg:g}mg ({loc(na.basis) or 'basis unknown'}) is over your limit of "
                                    f"{profile.sodium_limit_mg:g}mg ({pct:.0%} of the {rule.sodium_daily_mg:,}mg daily value)"), na_src, [f"{na.sodium_mg:g}mg"]))
    if profile.sugar_limit_g is not None:
        if su.sugar_g is None:
            reasons.append(Reason(Level.CAUTION, t("당류 수치를 찾지 못해 기준치와 비교하지 못했습니다",
                                                    "No sugars value was found, so it could not be compared with your limit")))
        elif su.sugar_g > profile.sugar_limit_g:
            reasons.append(Reason(Level.CAUTION,
                                  t(f"당류 {su.sugar_g:g}g ({su.basis or '기준 미상'}) — 내 기준 {profile.sugar_limit_g:g}g 초과",
                                    f"Sugars {su.sugar_g:g}g ({loc(su.basis) or 'basis unknown'}) is over your limit of {profile.sugar_limit_g:g}g"),
                                  su_src, [f"{su.sugar_g:g}g"]))

    for s in sources:
        for text in s.cross_texts:
            ms = find_allergens(text) + find_custom_terms(text, profile.custom_terms)
            mine = sorted({_name(k) for m in ms for ok, k in [_target_hit(m, targets)] if ok})
            msg = (t(f"교차오염 경고: 내 알레르기 성분({', '.join(mine)})과 같은 시설·설비에서 만들어집니다",
                     f"Cross-contact warning: made in the same facility or on the same equipment as your allergens ({', '.join(mine)})")
                   if mine else t("교차오염 경고: 다른 알레르기 성분과 같은 시설·설비에서 만들어집니다",
                                  "Cross-contact warning: made in the same facility or on the same equipment as other allergens"))
            cross.append(Reason(Level.CAUTION, msg, s.source_label, [text]))

    comparison = compare(ocr, officials, profile.country) if ocr else {"compared": False, "differs": False}
    if comparison.get("differs"):
        parts = []
        if comparison["allergen_only_official"]:
            parts.append(t("공식 DB에만 있는 알레르기 성분: ", "Allergens only in the database: ") + ", ".join(_name(a) for a in comparison["allergen_only_official"]))
        if comparison["allergen_only_ocr"]:
            parts.append(t("사진에만 있는 알레르기 성분: ", "Allergens only in the photo: ") + ", ".join(_name(a) for a in comparison["allergen_only_ocr"]))
        for label, x, y, src in comparison["nutrient_diffs"]:
            parts.append(t(f"{label}: 사진 {x:g} / {src} {y:g}", f"{label}: Photo {x:g} / {src} {y:g}"))
        if comparison.get("low_overlap"):
            parts.append(t(f"원재료 목록 일치율 {comparison['ingredient_overlap']:.0%}",
                           f"Ingredient list match {comparison['ingredient_overlap']:.0%}"))
        reasons.append(Reason(Level.CAUTION,
                              t("사진 정보와 공식 DB 정보가 다릅니다 (제품 리뉴얼이나 인식 오류일 수 있음). ",
                                "The photo and the database disagree (the recipe may have changed, or the text was misread). ") + " · ".join(parts)))

    for aid, ms in other_hits.items():
        if aid in hits:
            continue
        words = list(dict.fromkeys(m.word for m in ms))
        reasons.append(Reason(Level.CAUTION,
                              t(f"원재료 목록 밖(제품명·기타 문구)에서 '{', '.join(words)}'를 발견했습니다 — {_name(aid)} 포함 여부를 직접 확인하세요",
                                f"Found '{', '.join(words)}' outside the ingredient list (product name or other text). Check the package for {_name(aid)}"),
                              ", ".join(dict.fromkeys(_src_label(m.source) for m in ms)), words))

    # 사진만으로 판정할 때 알레르기 표시 문구를 못 찾았다면 '먹어도 됨'을 내지 않는다
    only_ocr = not any(o.found and (o.has_full_ingredients() or o.allergen_tags) for o in officials)
    statement_read = bool(ocr and (find_allergens(ocr.allergen_text) or re.search(r"없음|none|free", ocr.allergen_text, re.I)))
    if (only_ocr and ingredients_known and ocr and not statement_read
            and not ocr.user_verified and targets):
        reasons.append(Reason(Level.CAUTION,
                              t("사진에서 알레르기 표시 문구(예: '○○ 함유', 'Contains:')를 찾지 못했거나 제대로 읽지 못했습니다. "
                                "원재료를 일부만 읽었을 수 있으니 포장을 직접 확인하세요",
                                "The allergen statement ('○○ 함유' or 'Contains:') was not found in the photo or could not be read properly. "
                                "Only part of the ingredients may have been read, so check the package yourself")))

    # 알레르기 표시 문장 일부를 읽지 못했으면(남은 조각이 있으면) 내 알레르기가 빠졌을 수 있다
    if ocr and statement_read and not ocr.user_verified and targets and not hits:
        residue = [p for p in statement_residue(ocr.allergen_text) if len(p) <= 4]
        if residue:
            reasons.append(Reason(Level.CAUTION,
                                  t("알레르기 표시 문구 일부를 읽지 못했습니다 (", "Part of the allergen statement could not be read (")
                                  + ", ".join(f"'{p}'" for p in residue[:3])
                                  + t("). 포장의 알레르기 표시를 직접 확인하세요", "). Check the allergen statement on the package yourself"),
                                  source_label(SOURCE_OCR), residue[:3]))

    levels = [r.level for r in reasons] + [c.level for c in cross]
    level = max(levels) if levels else Level.SAFE
    if level == Level.SAFE and not ingredients_known:
        level = Level.UNKNOWN
    reasons.sort(key=lambda r: -int(r.level))
    na_or_su = na if na.has_any() else su
    return Verdict(level=level, reasons=reasons, cross_warnings=cross,
                   sources_used=[s.source_label for s in sources], comparison=comparison,
                   nutrients_used=Nutrients(sodium_mg=na.sodium_mg, sugar_g=su.sugar_g,
                                            basis=na.basis or su.basis, serving=na_or_su.serving),
                   nutrients_source=" / ".join(x for x in dict.fromkeys([na_src, su_src]) if x))


_STATEMENT_STOP = ["알레르기유발물질", "알레르기", "유발물질", "함유", "합유", "함요", "포함", "표시", "원재료", "일부", "및"]


def statement_residue(statement: str) -> list[str]:
    """알레르기 표시 문장에서 알레르기 이름·상투어를 빼고 남은 한글 조각 (잘리거나 잘못 읽힌 부분)."""
    from .matcher import ko_compact

    if not statement:
        return []
    rest = ko_compact(statement)
    for m in find_allergens(statement):
        rest = rest.replace(ko_compact(m.word), "|")
    for w in _STATEMENT_STOP:
        rest = rest.replace(w, "|")
    return [p for p in re.split(r"[^가-힣]+", rest) if p]


def near_miss_names(statement: str, targets: set[str]) -> list[tuple[str, str]]:
    """알레르기 표시 문장에서, 알레르기 이름으로 인식된 부분을 지운 나머지 글자 중
    내 알레르기 이름과 길이가 같고 한 글자만 다른 조각을 찾는다. 예: '우유내두함유' → ('soy', '내두')"""
    import re

    from .matcher import ko_compact

    pieces = statement_residue(statement)
    out = []
    for aid in targets:
        d = allergen_defs().get(aid, {})
        for name in d.get("keywords_ko", [])[:3]:
            if len(name) < 2:
                continue
            for p in pieces:
                for i in range(0, len(p) - len(name) + 1):
                    w = p[i:i + len(name)]
                    if sum(a != b for a, b in zip(w, name)) == 1:
                        out.append((aid, w))
    return list(dict.fromkeys(out))


def truncated_fragments(statement: str) -> list[str]:
    """'유함유', '…두, 밀 함유'에서 알레르기 이름으로 인식되지 않은 1~2글자 조각."""
    import re

    from .matcher import find_allergens as _fa

    out = []
    body = re.split(r"함\s*유|합\s*유|함\s*요", statement)[0] if statement else ""
    for part in re.split(r"[,，、·\s]+", body):
        part = re.sub(r"[^가-힣]", "", part)
        if 1 <= len(part) <= 2 and not _fa(part):
            out.append(part)
    return out


def _src_label(source: str) -> str:
    return source_label(source or SOURCE_OCR)
