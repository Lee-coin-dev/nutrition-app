"""화면 조각: 판정·라벨을 그리는 HTML. 라벨 글자는 외부 입력이므로 반드시 esc()를 거친다."""
from __future__ import annotations

import re
from html import escape as esc

from core.models import SOURCE_MFDS, LabelInfo, Level, Nutrients, Profile, Reason, Verdict
from core.rules import allergen_name, get_rule

LEVEL_CLASS = {Level.BLOCK: "block", Level.UNKNOWN: "unknown", Level.CAUTION: "caution", Level.SAFE: "safe"}
LEVEL_ICON = {Level.BLOCK: "block", Level.UNKNOWN: "help", Level.CAUTION: "warning", Level.SAFE: "check_circle"}
LEVEL_NOTE = {
    Level.BLOCK: "피해야 할 성분이 들어 있거나 들어 있을 수 있습니다.",
    Level.UNKNOWN: "판정에 필요한 정보가 부족합니다. 포장의 원재료명을 직접 확인하세요.",
    Level.CAUTION: "먹기 전에 아래 내용을 확인하세요.",
    Level.SAFE: "원재료와 알레르기 정보에서 내 조건에 맞지 않는 것을 찾지 못했습니다.",
}


def icon(name: str) -> str:
    return f"<span class='ic' aria-hidden='true' translate='no'>{name}</span>"


def highlight(text: str, words: list[str]) -> tuple[str, bool]:
    """원문에서 판정에 쓰인 단어에 형광펜을 긋는다. (HTML, 하나라도 그었는지)"""
    words = sorted({w for w in words if w.strip()}, key=len, reverse=True)
    if not words:
        return esc(text), False
    parts = re.split("(" + "|".join(re.escape(w) for w in words) + ")", text, flags=re.IGNORECASE)
    return "".join(f"<mark>{esc(p)}</mark>" if i % 2 else esc(p) for i, p in enumerate(parts)), len(parts) > 1


def conditions(p: Profile) -> list[str]:
    out = [allergen_name(a) for a in p.allergens] + list(p.custom_terms)
    if p.sodium_limit_mg is not None:
        out.append(f"나트륨 {p.sodium_limit_mg:,.0f}mg 이하")
    if p.sugar_limit_g is not None:
        out.append(f"당류 {p.sugar_limit_g:g}g 이하")
    return out


def product_html(officials: list[LabelInfo]) -> str:
    """바코드로 찾은 제품. 손에 든 제품과 같은지 사용자가 바로 확인하게 한다."""
    o = next((o for o in sorted(officials, key=lambda o: o.source != SOURCE_MFDS) if o.found and o.product_name), None)
    if o is None:
        return ""
    name = f"{o.product_name} ({o.maker})" if o.maker else o.product_name
    return f"<p class='conditions'><b>바코드 제품</b><span>{esc(name)}</span></p>"


def conditions_html(p: Profile) -> str:
    return (f"<p class='conditions'><b>내 조건</b><span>{esc(', '.join(conditions(p)))} "
            f"({esc(get_rule(p.country).label)} 제품)</span></p>")


def verdict_html(v: Verdict, p: Profile) -> str:
    if v.level == Level.SAFE and not conditions(p):  # 비교할 조건이 없는데 초록색 '먹어도 됨'을 보이지 않는다
        return (f"<div class='verdict unknown' role='status'>{icon('help')}<div><h1>비교할 조건 없음</h1>"
                "<p>건강 정보를 입력하면 이 제품을 바로 다시 판정합니다.</p></div></div>")
    return (f"<div class='verdict {LEVEL_CLASS[v.level]}' role='status'>{icon(LEVEL_ICON[v.level])}"
            f"<div><h1>{v.level.label}</h1><p>{LEVEL_NOTE[v.level]}</p></div></div>")


def _reason(r: Reason, quote: bool = False) -> str:
    body = f"<p class='msg'>{esc(r.message)}</p>"
    # 다른 단어에 포함된 조각(카제인 ⊂ 카제인나트륨)과 문장에 이미 있는 말은 되풀이하지 않는다
    words = [w for w in r.words if w not in r.message and not any(w != o and w in o for o in r.words)]
    if r.words and quote:
        body += f"<p class='detail'>“{esc(r.words[0])}”</p>"
    elif words:
        body += "<p class='words'>" + "".join(f"<mark>{esc(w)}</mark>" for w in words) + "</p>"
    if r.detail:
        body += f"<p class='detail'>{esc(r.detail)}</p>"
    if r.source:
        body += f"<p class='muted'>출처: {esc(r.source)}</p>"
    return f"<li class='{LEVEL_CLASS[r.level]}'>{icon(LEVEL_ICON[r.level])}<div>{body}</div></li>"


def reasons_html(v: Verdict) -> str:
    return ("<ul class='reasons'>" + "".join(_reason(r) for r in v.reasons)
            + "".join(_reason(c, quote=True) for c in v.cross_warnings) + "</ul>")


def label_html(info: LabelInfo | None, v: Verdict) -> str:
    """라벨 원문에서 피해야 할 단어의 위치. 표시할 것이 없으면 빈 문자열."""
    if info is None:
        return ""
    words = [w for r in v.reasons if r.level == Level.BLOCK for w in r.words]
    out, any_hit = "", False
    for title, text in (("원재료명", info.ingredients_text), ("알레르기 표시", info.allergen_text)):
        if text.strip():
            marked, hit = highlight(text, words)
            any_hit = any_hit or hit
            out += f"<p class='label-text'><b>{title}</b> {marked}</p>"
    return f"<div class='label block'>{out}</div>" if any_hit else ""


def nutrients_html(n: Nutrients, source: str, p: Profile) -> str:
    rule = get_rule(p.country)

    def row(name: str, value: float | None, unit: str, limit: float | None, daily: int | None) -> str:
        notes = []
        if value is not None and daily:
            notes.append(f"1일 기준치의 {value / daily:.0%}")
        if limit is not None:
            notes.append(f"내 기준 {limit:,g}{unit}")
        shown = f"{value:,g}{unit}" if value is not None else "읽지 못함"
        if value is not None and limit is not None and value > limit:
            shown = f"<mark class='caution'>{shown}</mark>"
        return (f"<div class='label-row'><span>{name}</span><span class='muted'>{' · '.join(notes)}</span>"
                f"<b>{shown}</b></div>")

    # 미국의 1일 기준은 '첨가당'이라 총 당류와 비교하지 않는다
    sugar_daily = rule.sugar_daily_g if p.country == "KR" else None
    return ("<div class='label table'>"
            + row("나트륨", n.sodium_mg, "mg", p.sodium_limit_mg, rule.sodium_daily_mg)
            + row("당류", n.sugar_g, "g", p.sugar_limit_g, sugar_daily)
            + f"<div class='label-row'><span>표시 기준</span><span>{esc(n.basis or '알 수 없음')}</span></div></div>"
            + f"<p class='muted' style='margin-top:8px'>출처: {esc(source)}</p>")


HERO = """<div class='hero'><h1>식품 뒷면에서 내가 피해야 할 성분을 찾습니다</h1>
<p class='lead'>사진 한 장으로 내 알레르기와 건강 조건에 맞지 않는 성분과 수치를 찾아 이유와 정보 출처를 함께 보여줍니다. 한국과 미국 제품을 지원합니다.</p></div>"""

SAMPLE = f"""<div class='label block' role='img' aria-label='예시: 우유 알레르기가 있을 때 원재료명에서 탈지분유와 카제인나트륨을 찾아 표시한 모습'>
<div class='label-title'>원재료명</div>
<p class='label-text'>밀가루(밀: 미국산), 설탕, 대두유, <mark>탈지분유</mark>, 정제소금, <mark>카제인나트륨</mark>, 합성향료</p>
<div class='sample-note'>{icon('block')}<span><b>우유 알레르기라면 먹으면 안 됨</b><br>카제인나트륨은 우유 단백질로 만듭니다.</span></div>
</div><p class='muted' style='margin-top:8px'>설명을 위한 예시 라벨입니다.</p>"""

STEPS = ("<ol class='steps'>"
         "<li><span class='n'>1</span><b>건강 정보</b><span>피해야 할 알레르기 성분, 당류·나트륨 기준치, 국가를 고릅니다.</span></li>"
         "<li><span class='n'>2</span><b>사진</b><span>영양정보, 원재료, 바코드가 보이게 찍거나 첨부합니다.</span></li>"
         "<li><span class='n'>3</span><b>결과</b><span>네 단계 중 하나로 알려 줍니다."
         "<span class='legend'>"
         + "".join(f"<span class='{LEVEL_CLASS[l]}'>{icon(LEVEL_ICON[l])}{l.label}</span>"
                   for l in (Level.BLOCK, Level.UNKNOWN, Level.CAUTION, Level.SAFE))
         + "</span></span></li></ol>")
