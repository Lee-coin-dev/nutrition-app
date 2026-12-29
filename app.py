"""Nutrition health info — 식품 뒷면 사진 한 장으로 내 조건에 맞지 않는 성분과 수치를 찾는 웹앱.

실행: streamlit run app.py
건강 정보와 사진은 이 브라우저 세션에만 두고 저장하거나 외부로 보내지 않는다.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

import ui
from core.api import APP_NAME, lookup_all
from core.barcode import clean_code, gtin_valid
from core.classifier import LABEL_KO, LABELS
from core.models import Profile
from core.ocr import LOW_CONFIDENCE, load_image
from core.pipeline import classify_text, decide, extract_from_image, ocr_label
from core.rules import COUNTRIES, allergen_name, get_rule

st.set_page_config(page_title=APP_NAME, page_icon=str(Path(__file__).parent / "assets" / "icon.svg"), layout="centered")

DISCLAIMER = (
    "이 앱은 식품 라벨 확인을 돕는 도구이며 의료 판단을 대신하지 않습니다. "
    "사진 인식과 식품 DB는 틀릴 수 있으니, 먹기 전에 포장의 원재료명과 알레르기 표시를 직접 확인하고 "
    "필요하면 의사·약사와 상의하세요."
)
STYLE = Path(__file__).parent / "assets" / "style.css"


def secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "") or os.environ.get(name, ""))
    except Exception:  # secrets.toml이 없을 때
        return os.environ.get(name, "")


for _k in ("OCR_ENGINE", "OCR_MAX_SIDE", "LINE_CLASSIFIER"):
    if secret(_k):
        os.environ[_k] = secret(_k)

ss = st.session_state
ss.setdefault("profile", Profile())


# ---------------------------------------------------------------- 공통 조각

def disclaimer() -> None:
    st.html(f"<p class='muted notice'>{DISCLAIMER}</p>")


@st.cache_data(ttl=3600, show_spinner=False, max_entries=500)
def cached_lookup(barcode: str, country: str, has_mfds: bool, has_usda: bool):
    """바코드 번호와 국가만으로 조회한다 (건강 정보는 들어가지 않는다)."""
    return lookup_all(barcode, country, secret("MFDS_API_KEY") if has_mfds else "",
                      secret("USDA_API_KEY") if has_usda else "")


def reset_photo() -> None:
    for k in ("image_bytes", "image_hash", "extraction", "edit_df", "user_verified", "barcode",
              "officials", "officials_for", "pasted"):
        ss.pop(k, None)


# ---------------------------------------------------------------- 페이지: 홈

def page_home() -> None:
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with left:
        st.html(ui.HERO)
        if st.button("건강 정보 입력하기", type="primary"):
            st.switch_page(PAGES["profile"])
    right.html(ui.SAMPLE)
    st.html(ui.STEPS)
    st.caption("건강 정보와 사진은 이 브라우저 창(세션)에만 있고, 저장하거나 다른 곳으로 보내지 않습니다. "
               "식품 DB에는 바코드 번호만 보냅니다.")
    disclaimer()


# ---------------------------------------------------------------- 페이지: 건강 정보

def split_terms(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def save_custom() -> None:
    """입력 직후 메뉴를 눌러 페이지가 바뀌어도 적은 성분을 잃지 않게, 페이지보다 먼저 저장한다."""
    ss.profile = replace(ss.profile, custom_terms=split_terms(ss.get("f_custom", "")))


def page_profile() -> None:
    st.title("건강 정보")
    p: Profile = ss.profile
    ss.setdefault("f_country", p.country)
    country = st.radio("제품을 산 나라", COUNTRIES, horizontal=True, key="f_country",
                       format_func=lambda c: get_rule(c).label,
                       help="나라마다 알레르기 표시 대상, 나트륨 기준치, 라벨 형식이 다릅니다.")
    rule = get_rule(country)

    st.header("피해야 할 알레르기 성분")
    alg_key = f"f_allergens_{country}"
    ss.setdefault(alg_key, [a for a in rule.allergens if a in p.allergens])
    chosen = st.pills("피해야 할 알레르기 성분", rule.allergens, selection_mode="multi", key=alg_key,
                      format_func=lambda a: allergen_name(a) + (" (2028)" if a in rule.new_2028 else ""),
                      label_visibility="collapsed")
    if rule.new_2028:
        st.caption("(2028)은 2028년부터 표시 의무인 성분입니다. 그 전 제품은 알레르기 표시란에 없을 수 있어 원재료명에서 찾습니다.")
    ss.setdefault("f_custom", ", ".join(p.custom_terms))
    custom = st.text_input("목록에 없는 성분 (쉼표로 구분)", key="f_custom", on_change=save_custom, placeholder="예: 키위, 망고, mustard",
                           help="성분 사전에 있는 식품이면 다른 이름(예: 키위 → kiwifruit)까지 함께 찾습니다.")
    with st.expander("이 목록의 기준"):
        st.caption(rule.list_note)

    st.header("한 번에 먹는 양의 수치 기준")
    ss.setdefault("f_use_na", p.sodium_limit_mg is not None)
    ss.setdefault("f_use_su", p.sugar_limit_g is not None)
    na_key = f"f_na_{country}"
    ss.setdefault(na_key, int(p.sodium_limit_mg or rule.sodium_daily_mg // 3))
    ss.setdefault("f_su", float(p.sugar_limit_g or 10.0))
    c1, c2 = st.columns(2)
    with c1:
        use_na = st.toggle("나트륨 제한", key="f_use_na")
        na = st.number_input("나트륨 상한 (mg)", 0, 5000, step=50, disabled=not use_na, key=na_key,
                             help=f"{rule.label} 1일 기준치 {rule.sodium_daily_mg:,}mg. 한 끼로 1/3을 기본값으로 둡니다.")
    with c2:
        use_su = st.toggle("당류 제한", key="f_use_su")
        su = st.number_input("당류 상한 (g)", 0.0, 200.0, step=1.0, format="%.1f",
                             disabled=not use_su, key="f_su", help=rule.sugar_daily_note)

    # 바꾸는 즉시 반영한다. 버튼을 누르지 않고 메뉴로 이동해도 예전 조건으로 판정하지 않게.
    new = Profile(
        country=country,
        allergens=list(chosen),
        custom_terms=split_terms(custom),
        sodium_limit_mg=float(na) if use_na else None,
        sugar_limit_g=float(su) if use_su else None,
    )
    if new != p:
        if country != p.country:
            reset_photo()
        ss.profile = new

    if st.button("다음: 사진 찍기", type="primary"):
        st.switch_page(PAGES["photo"])
    st.caption("바꾼 내용은 바로 적용됩니다. 이 세션에만 있고 창을 닫으면 사라집니다.")
    disclaimer()


# ---------------------------------------------------------------- 페이지: 사진

def need_conditions() -> None:
    """조건이 비어 있으면 어떤 제품이든 걸리는 것이 없으므로, 판정을 믿기 전에 알린다."""
    if not ui.conditions(ss.profile):
        st.warning("아직 고른 건강 조건이 없습니다. 조건이 없으면 내게 맞지 않는 성분을 찾을 수 없습니다.",
                   icon=":material/warning:")
        st.page_link(PAGES["profile"], label="건강 정보 입력하기", icon=":material/arrow_forward:")


def page_photo() -> None:
    st.title("사진")
    p: Profile = ss.profile
    need_conditions()
    rule = get_rule(p.country)
    mode = st.segmented_control("입력 방법", ["카메라", "사진 첨부", "글자 입력"], default="카메라", required=True,
                                label_visibility="collapsed")
    data, pasted = None, ""
    if mode == "카메라":
        shot = st.camera_input("영양정보, 원재료명, 바코드가 한 장에 들어오게 찍으세요")
        data = shot.getvalue() if shot is not None else None
    elif mode == "사진 첨부":
        up = st.file_uploader("식품 뒷면 사진 (JPG, PNG, HEIC, WebP)", type=["jpg", "jpeg", "png", "heic", "heif", "webp"])
        if up is not None:
            data = up.getvalue()
            st.image(data, width=260)
    else:
        pasted = st.text_area("라벨의 원재료명, 알레르기 표시, 영양정보", height=180,
                              placeholder="원재료명: 밀가루(밀:미국산), 설탕, 대두유, 탈지분유(우유)...\n"
                                          "밀, 대두, 우유 함유\n이 제품은 땅콩을 사용한 제품과 같은 제조시설에서 제조하고 있습니다.\n"
                                          "나트륨 450mg  당류 12g")

    if mode != "글자 입력":
        with st.expander("잘 찍는 방법"):
            st.markdown(
                f"- {rule.label} 라벨에서 볼 곳: {rule.label_format}\n"
                "- 빛 반사가 없게 비스듬히, 글씨가 선명하게 찍으세요. 구겨진 봉지는 펴서 찍으세요.\n"
                "- 한 장에 다 안 들어오면 원재료가 보이는 면을 우선 찍고, 바코드는 아래에 숫자로 입력하세요."
            )
    # 이전 제품의 번호를 미리 채우지 않는다 (다른 제품의 DB 정보로 판정하게 된다)
    barcode = st.text_input("바코드 숫자 (선택)", max_chars=14, placeholder="예: 8801045383767",
                            help="사진에서 자동으로 읽습니다. 바코드가 사진에 없을 때만 입력하세요.")
    if st.button("분석하기", type="primary"):
        if data is None and not pasted.strip() and not barcode.strip():
            st.error("사진, 라벨 글자, 바코드 숫자 중 하나가 필요합니다.", icon=":material/error:")
        else:
            h = hashlib.sha256(data).hexdigest() if data else ""
            if not h or h != ss.get("image_hash"):
                reset_photo()
                ss.image_hash = h
                ss.image_bytes = data
            if pasted.strip():
                ss.pasted = pasted
            if barcode.strip():
                ss.barcode = clean_code(barcode)
            st.switch_page(PAGES["result"])
    disclaimer()


# ---------------------------------------------------------------- 페이지: 결과

def run_extraction():
    p: Profile = ss.profile
    if "extraction" in ss and ss.extraction.get("country") == p.country:
        return ss.extraction
    if ss.get("pasted"):
        segs, labels, clf = classify_text(ss.pasted)
        ex = {"country": p.country, "segments": segs, "labels": labels, "confs": [1.0] * len(segs),
              "mean_conf": 1.0, "engine": "직접 입력", "classifier": clf, "barcodes": [], "error": ""}
    elif ss.get("image_bytes"):
        with st.spinner("글자를 읽고 있습니다 (처음에는 1분 정도 걸릴 수 있어요)…"):
            img = load_image(ss.image_bytes)
            e = extract_from_image(img, p.country)
        ex = {"country": p.country, "segments": e.segments, "labels": e.labels, "confs": e.confidences,
              "mean_conf": e.ocr.mean_confidence, "engine": e.ocr.engine, "classifier": e.classifier,
              "barcodes": e.barcodes, "error": e.ocr.error}
        ss.pop("image_bytes", None)  # 분석이 끝나면 사진은 바로 버린다
    else:
        ex = {"country": p.country, "segments": [], "labels": [], "confs": [], "mean_conf": 0.0,
              "engine": "", "classifier": "", "barcodes": [], "error": ""}
    ss.extraction = ex
    ss.edit_df = pd.DataFrame({"글자": ex["segments"], "분류": [LABEL_KO[l] for l in ex["labels"]]}, dtype=object)
    if not ss.get("barcode") and ex["barcodes"]:
        ss.barcode = ex["barcodes"][0]
    return ex


def render_verdict(v, ocr_info, officials) -> None:
    st.html(ui.verdict_html(v, ss.profile))
    product = ui.product_html(officials)
    if product:
        st.html(product)
    if ui.conditions(ss.profile):
        st.html(ui.conditions_html(ss.profile))
    else:
        need_conditions()
    if v.reasons or v.cross_warnings:
        st.header("판정 이유")
        st.html(ui.reasons_html(v))
    label = ui.label_html(ocr_info, v)
    if label:
        st.header("라벨에서 찾은 위치")
        st.html(label)
    n = v.nutrients_used
    if n and n.has_any():
        st.header("영양정보")
        st.html(ui.nutrients_html(n, v.nutrients_source, ss.profile))
    elif v.sources_used:
        st.caption("정보 출처: " + " · ".join(v.sources_used))


def page_result() -> None:
    p: Profile = ss.profile
    if not ss.get("image_hash") and not ss.get("pasted") and not ss.get("barcode"):
        st.title("결과")
        st.markdown("아직 분석한 제품이 없습니다. 식품 뒷면 사진을 찍으면 여기에 판정이 나옵니다.")
        if st.button("사진 찍기", type="primary"):
            st.switch_page(PAGES["photo"])
        disclaimer()
        return
    verdict_slot = st.container()  # 판정을 맨 위에 두고, 계산에 필요한 입력은 아래에 둔다
    with verdict_slot:
        ex = run_extraction()
        if ex["error"]:
            st.error("글자 인식 엔진을 실행하지 못했습니다: " + ex["error"], icon=":material/error:")

    # 바코드 → 식품 DB
    st.header("정보가 맞는지 확인하기")
    col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
    code = col1.text_input("바코드", ss.get("barcode", ""), max_chars=14,
                           help="사진에서 읽은 번호입니다. 틀렸으면 고치세요.")
    code = clean_code(code)
    if code and not gtin_valid(code):
        verdict_slot.warning("바코드 검증 숫자가 맞지 않습니다. 아래에서 숫자를 확인하세요.", icon=":material/warning:")
    use_api = col2.toggle("DB 조회", value=True, help="바코드 번호만 식품 DB로 보냅니다.")
    officials = []
    if code and use_api:
        ss.barcode = code
        with verdict_slot, st.spinner("식품 DB에서 찾는 중…"):
            officials = cached_lookup(code, p.country, bool(secret("MFDS_API_KEY")), bool(secret("USDA_API_KEY")))

    # 인식 결과 (사용자 수정 반영)
    df = ss.edit_df
    ko_to_label = {v: k for k, v in LABEL_KO.items()}
    segs = df["글자"].fillna("").astype(str).tolist()
    labels = [ko_to_label.get(x, "other") for x in df["분류"].tolist()]
    verified = ss.get("user_verified", False) or bool(ss.get("pasted"))
    conf = 1.0 if verified else ex["mean_conf"]
    ocr_info = ocr_label(segs, labels, conf, p.country, verified) if segs else None
    if ocr_info is not None and not ocr_info.found:
        ocr_info = None

    v = decide(p, ocr_info, officials)
    with verdict_slot:
        render_verdict(v, ocr_info, officials)

    # 정보 출처별 상세
    with st.expander("정보 출처별 내용"):
        if ex["engine"]:
            st.markdown(f"**사진 인식**: {ex['engine']}, 줄 분류: {ex['classifier']}, "
                        f"평균 신뢰도 {ex['mean_conf']:.0%}" + (" (낮음)" if ex["mean_conf"] < LOW_CONFIDENCE and not verified else ""))
            if ocr_info:
                st.markdown(f"- 원재료: {ocr_info.ingredients_text or '—'}\n- 알레르기 표시: {ocr_info.allergen_text or '—'}")
        for o in officials:
            if o.found:
                st.markdown(f"**{o.source_label}**: {o.product_name or '(제품명 없음)'}" + (f" · [원본]({o.url})" if o.url else ""))
                if o.maker or o.category:
                    st.markdown(f"- 제조사: {o.maker or '—'}\n- 식품유형: {o.category or '—'}")
                st.markdown(f"- 원재료: {o.ingredients_text or '정보 없음'}\n- 알레르기 태그: {', '.join(o.allergen_tags) or '정보 없음'}")
            else:
                st.markdown(f"**{o.source_label}**: " + (o.error or "이 바코드의 제품이 없습니다"))
        if any(o.source == "mfds" and o.has_ingredients() for o in officials):
            st.caption("식약처 원재료는 제조사가 보고한 이름 그대로라 복합원재료의 세부 성분이 빠져 있습니다. 위험을 찾는 데만 씁니다.")
        cmp = v.comparison
        if cmp.get("compared"):
            st.markdown(f"**사진 ↔ 공식 DB 비교**: 원재료 일치율: "
                        f"{cmp['ingredient_overlap']:.0%}" if cmp.get("ingredient_overlap") is not None else "**사진 ↔ 공식 DB 비교**")
        if officials and any(o.source == "off" and o.found for o in officials):
            st.caption("Open Food Facts 데이터: ODbL 라이선스, 사용자 참여형이라 정확도에 편차가 있습니다.")

    # 인식 결과 확인·수정 (F16)
    with st.expander("인식된 글자 확인·수정", expanded=ex["mean_conf"] < LOW_CONFIDENCE and not verified and bool(segs)):
        st.caption("잘못 읽은 글자를 고치거나 분류를 바꾼 뒤 [다시 판정]을 누르세요. 줄을 추가할 수도 있습니다.")
        edited = st.data_editor(
            df, num_rows="dynamic", width="stretch", hide_index=True, key="editor",
            column_config={
                "글자": st.column_config.TextColumn(width="large"),
                "분류": st.column_config.SelectboxColumn(options=[LABEL_KO[l] for l in LABELS], required=True),
            },
        )
        if st.button("다시 판정"):
            ss.edit_df = edited.reset_index(drop=True)
            ss.user_verified = True
            st.rerun()

    with st.container(key="actions", horizontal=True):
        if st.button("다른 제품 찍기", type="primary"):
            reset_photo()
            st.switch_page(PAGES["photo"])
        if st.button("건강 정보 바꾸기"):
            st.switch_page(PAGES["profile"])
    disclaimer()


# ---------------------------------------------------------------- 페이지: 소개

def page_about() -> None:
    st.title("소개")
    st.markdown("""
## 만든 이유
알레르기나 당뇨·고혈압이 있는 사람은 식품을 고를 때마다 작은 글씨의 원재료명과 영양정보를 읽어야 합니다.
알레르기 성분은 '카제인나트륨'처럼 화학 이름으로 숨어 있고, 해외 제품은 표시 방식과 언어도 다릅니다.

## 작동 원리
1. **글자 인식(AI)**: PaddleOCR로 한국어·영어를 읽고, 글자 상자를 줄과 칸으로 묶습니다.
2. **줄 분류**: 단어 규칙으로 각 줄을 영양성분 / 원재료 / 알레르기 표시 / 교차오염 / 기타로 나눕니다. 머신러닝 모델(scikit-learn)도 만들어 비교했고, 실제 사진에서는 규칙이 더 정확해 규칙을 기본으로 씁니다.
3. **바코드 → 식품 DB**: 바코드 번호만 Open Food Facts(및 식약처·USDA)로 보내 공식 정보를 가져옵니다.
4. **숨은 성분 사전**: 화학 이름을 원인 식품과 연결합니다 (예: 카제인나트륨 → 우유, 대두레시틴 → 대두). 각 항목에 화학적 근거와 출처가 있습니다.
5. **판정**: 알레르기는 사진과 DB 중 하나라도 있으면 해당으로 봅니다. 우선순위는 먹으면 안 됨, 판단 불가, 주의, 먹어도 됨 순서이며, 확신이 없으면 '먹어도 됨'을 내지 않습니다.

## 한계
- 반사·곡면·작은 글씨가 있는 사진은 잘못 읽을 수 있습니다. 신뢰도가 낮으면 '판단 불가'로 알립니다.
- Open Food Facts는 사용자 참여형 데이터라 실제 포장과 다를 수 있습니다. 다르면 '주의'로 알립니다.
- 원료가 분명하지 않은 성분(예: 출처 없는 레시틴, 젤라틴)은 안전 쪽으로 '해당 가능'으로 봅니다.

## 데이터 출처
식품의약품안전처 알레르기 유발물질 표시 기준(2026-11-26 개정, 26종), 미국 FDA 주요 식품 알레르기 9종,
Open Food Facts (ODbL), 식품안전나라 OpenAPI, USDA FoodData Central, WHO/IUIS Allergen Nomenclature, FARE.
""")
    disclaimer()


PAGES = {
    "home": st.Page(page_home, title="홈", icon=":material/home:", url_path="home", default=True),
    "profile": st.Page(page_profile, title="건강 정보", icon=":material/checklist:", url_path="profile"),
    "photo": st.Page(page_photo, title="사진", icon=":material/photo_camera:", url_path="photo"),
    "result": st.Page(page_result, title="결과", icon=":material/fact_check:", url_path="result"),
    "about": st.Page(page_about, title="소개", icon=":material/info:", url_path="about"),
}
current = st.navigation(list(PAGES.values()), position="hidden")
st.html(STYLE)
with st.container(key="nav", horizontal=True):
    for page in PAGES.values():
        st.page_link(page)
_n = [pg.title for pg in PAGES.values()].index(current.title) + 1
st.html(f"<style>.st-key-nav > :nth-child({_n}) a {{ background: rgba(29, 29, 27, .1); }}"
        f".st-key-nav > :nth-child({_n}) a p {{ font-weight: 700; }}</style>")
current.run()
