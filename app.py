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
from core.i18n import lang, loc, set_lang, t
from core.models import Profile
from core.ocr import LOW_CONFIDENCE, load_image
from core.pipeline import classify_text, decide, extract_from_image, ocr_label
from core.rules import COUNTRIES, allergen_name, get_rule

st.set_page_config(page_title=APP_NAME, page_icon=str(Path(__file__).parent / "assets" / "icon.svg"), layout="centered")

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
ss.setdefault("lang", "en" if st.query_params.get("lang") == "en" else "ko")  # 주소 끝에 ?lang=en을 붙이면 영어로 시작
set_lang(ss.lang)
LABEL_EN = {"nutrition": "Nutrition", "ingredients": "Ingredients", "allergen": "Allergen statement",
            "cross_contamination": "Cross-contact", "other": "Other"}


def change_lang() -> None:
    """언어를 바꾸면 위젯 문구가 달라져 새 위젯으로 취급된다. 이미 고르고 적은 값을 옮겨 준다."""
    ss.lang = ss.w_lang
    for k in [k for k in ss if str(k).startswith("f_")]:
        ss[k] = ss[k]
    if "editor_out" in ss:  # [다시 판정]을 누르기 전의 수정은 초안으로만 남기고 판정에는 쓰지 않는다
        ss.draft_df = ss.editor_out


def segment_label(label: str) -> str:
    return t(LABEL_KO[label], LABEL_EN[label])


# ---------------------------------------------------------------- 공통 조각

def disclaimer() -> None:
    text = t("이 앱은 식품 라벨 확인을 돕는 도구이며 의료 판단을 대신하지 않습니다. "
             "사진 인식과 식품 DB는 틀릴 수 있으니, 먹기 전에 포장의 원재료명과 알레르기 표시를 직접 확인하고 "
             "필요하면 의사·약사와 상의하세요.",
             "This app helps you check food labels and does not replace medical judgment. "
             "Photo recognition and food databases can be wrong, so check the ingredients and allergen statement on the "
             "package before you eat, and ask a doctor or pharmacist when needed.")
    st.html(f"<p class='muted notice'>{text}</p>")


@st.cache_data(ttl=3600, show_spinner=False, max_entries=500)
def cached_lookup(barcode: str, country: str, has_mfds: bool, has_usda: bool):
    """바코드 번호와 국가만으로 조회한다 (건강 정보는 들어가지 않는다)."""
    return lookup_all(barcode, country, secret("MFDS_API_KEY") if has_mfds else "",
                      secret("USDA_API_KEY") if has_usda else "")


def reset_photo() -> None:
    for k in ("image_bytes", "image_hash", "extraction", "edit_df", "user_verified", "barcode",
              "officials", "officials_for", "pasted", "draft_df", "editor_out"):
        ss.pop(k, None)


# ---------------------------------------------------------------- 페이지: 홈

def page_home() -> None:
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with left:
        st.html(ui.hero_html())
        if st.button(t("건강 정보 입력하기", "Add health info"), type="primary"):
            st.switch_page(PAGES["profile"])
    right.html(ui.sample_html())
    st.html(ui.steps_html())
    st.caption(t("건강 정보와 사진은 이 브라우저 창(세션)에만 있고, 저장하거나 다른 곳으로 보내지 않습니다. "
                 "식품 DB에는 바코드 번호만 보냅니다.",
                 "Your health info and photos stay in this browser session. They are not saved or shared. "
                 "Only the barcode number is sent to food databases."))
    disclaimer()


# ---------------------------------------------------------------- 페이지: 건강 정보

def split_terms(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def save_custom() -> None:
    """입력 직후 메뉴를 눌러 페이지가 바뀌어도 적은 성분을 잃지 않게, 페이지보다 먼저 저장한다."""
    ss.profile = replace(ss.profile, custom_terms=split_terms(ss.get("f_custom", "")))


def page_profile() -> None:
    st.title(t("건강 정보", "Health info"))
    p: Profile = ss.profile
    ss.setdefault("f_country", p.country)
    country = st.radio(t("제품을 산 나라", "Country where you bought it"), COUNTRIES, horizontal=True, key="f_country",
                       format_func=lambda c: get_rule(c).label,
                       help=t("나라마다 알레르기 표시 대상, 나트륨 기준치, 라벨 형식이 다릅니다.",
                              "Declared allergens, sodium daily values and label formats differ by country."))
    rule = get_rule(country)

    st.header(t("피해야 할 알레르기 성분", "Allergens to avoid"))
    alg_key = f"f_allergens_{country}"
    ss.setdefault(alg_key, [a for a in rule.allergens if a in p.allergens])
    chosen = st.pills(t("피해야 할 알레르기 성분", "Allergens to avoid"), rule.allergens, selection_mode="multi", key=alg_key,
                      format_func=lambda a: allergen_name(a) + (" (2028)" if a in rule.new_2028 else ""),
                      label_visibility="collapsed")
    if rule.new_2028:
        st.caption(t("(2028)은 2028년부터 표시 의무인 성분입니다. 그 전 제품은 알레르기 표시란에 없을 수 있어 원재료명에서 찾습니다.",
                     "(2028) marks allergens that must be declared from 2028. Earlier products may leave them out of the "
                     "allergen statement, so the ingredient list is searched instead."))
    ss.setdefault("f_custom", ", ".join(p.custom_terms))
    custom = st.text_input(t("목록에 없는 성분 (쉼표로 구분)", "Not on the list (separate with commas)"), key="f_custom", on_change=save_custom, placeholder=t("예: 키위, 망고, mustard", "e.g. kiwifruit, mango, mustard"),
                           help=t("성분 사전에 있는 식품이면 다른 이름(예: 키위 → kiwifruit)까지 함께 찾습니다.",
                                  "If the food is in the ingredient dictionary, its other names are searched too, "
                                  "including Korean ones."))
    with st.expander(t("이 목록의 기준", "Where this list comes from")):
        st.caption(rule.list_note)

    st.header(t("한 번에 먹는 양의 수치 기준", "Limits for one serving"))
    ss.setdefault("f_use_na", p.sodium_limit_mg is not None)
    ss.setdefault("f_use_su", p.sugar_limit_g is not None)
    na_key = f"f_na_{country}"
    ss.setdefault(na_key, int(p.sodium_limit_mg or rule.sodium_daily_mg // 3))
    ss.setdefault("f_su", float(p.sugar_limit_g or 10.0))
    c1, c2 = st.columns(2)
    with c1:
        use_na = st.toggle(t("나트륨 제한", "Limit sodium"), key="f_use_na")
        na = st.number_input(t("나트륨 상한 (mg)", "Sodium limit (mg)"), 0, 5000, step=50, disabled=not use_na, key=na_key,
                             help=t(f"{rule.label} 1일 기준치 {rule.sodium_daily_mg:,}mg. 한 끼로 1/3을 기본값으로 둡니다.",
                                    f"The daily value in {rule.label} is {rule.sodium_daily_mg:,}mg. The default is one third, for one meal."))
    with c2:
        use_su = st.toggle(t("당류 제한", "Limit sugars"), key="f_use_su")
        su = st.number_input(t("당류 상한 (g)", "Sugars limit (g)"), 0.0, 200.0, step=1.0, format="%.1f",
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

    if st.button(t("다음: 사진 찍기", "Next: take a photo"), type="primary"):
        st.switch_page(PAGES["photo"])
    st.caption(t("바꾼 내용은 바로 적용됩니다. 이 세션에만 있고 창을 닫으면 사라집니다.",
                 "Changes apply right away. They stay in this session and disappear when you close the window."))
    disclaimer()


# ---------------------------------------------------------------- 페이지: 사진

def need_conditions() -> None:
    """조건이 비어 있으면 어떤 제품이든 걸리는 것이 없으므로, 판정을 믿기 전에 알린다."""
    if not ui.conditions(ss.profile):
        st.warning(t("아직 고른 건강 조건이 없습니다. 조건이 없으면 내게 맞지 않는 성분을 찾을 수 없습니다.",
                     "You have not chosen any health conditions yet. Without them, nothing can be checked for you."),
                   icon=":material/warning:")
        st.page_link(PAGES["profile"], label=t("건강 정보 입력하기", "Add health info"), icon=":material/arrow_forward:")


def page_photo() -> None:
    st.title(t("사진", "Photo"))
    p: Profile = ss.profile
    need_conditions()
    rule = get_rule(p.country)
    modes = {"camera": t("카메라", "Camera"), "upload": t("사진 첨부", "Attach photo"), "text": t("글자 입력", "Type text")}
    ss.setdefault("f_mode", "camera")
    mode = st.segmented_control(t("입력 방법", "Input method"), list(modes), format_func=modes.get, key="f_mode",
                                required=True, label_visibility="collapsed")
    data, pasted = None, ""
    if mode == "camera":
        shot = st.camera_input(t("영양정보, 원재료명, 바코드가 한 장에 들어오게 찍으세요",
                                 "Fit the nutrition facts, ingredients and barcode in one photo"), key="u_camera")
        data = shot.getvalue() if shot is not None else None
    elif mode == "upload":
        up = st.file_uploader(t("식품 뒷면 사진 (JPG, PNG, HEIC, WebP)", "Photo of the back of the package (JPG, PNG, HEIC, WebP)"),
                              type=["jpg", "jpeg", "png", "heic", "heif", "webp"], key="u_file")
        if up is not None:
            data = up.getvalue()
            st.image(data, width=260)
    else:
        pasted = st.text_area(t("라벨의 원재료명, 알레르기 표시, 영양정보", "Ingredients, allergen statement and nutrition facts on the label"),
                              height=180, key="f_pasted",
                              placeholder=t("원재료명: 밀가루(밀:미국산), 설탕, 대두유, 탈지분유(우유)...\n"
                                            "밀, 대두, 우유 함유\n이 제품은 땅콩을 사용한 제품과 같은 제조시설에서 제조하고 있습니다.\n"
                                            "나트륨 450mg  당류 12g",
                                            "Ingredients: wheat flour, sugar, soybean oil, skim milk powder...\n"
                                            "Contains: wheat, soy, milk\nMay contain peanuts\n"
                                            "Sodium 450mg  Total Sugars 12g"))

    if mode != "text":
        with st.expander(t("잘 찍는 방법", "How to take a good photo")):
            st.markdown(t(
                f"- {rule.label} 라벨에서 볼 곳: {rule.label_format}\n"
                "- 빛 반사가 없게 비스듬히, 글씨가 선명하게 찍으세요. 구겨진 봉지는 펴서 찍으세요.\n"
                "- 한 장에 다 안 들어오면 원재료가 보이는 면을 우선 찍고, 바코드는 아래에 숫자로 입력하세요.",
                f"- What to look for on a label ({rule.label}): {rule.label_format}\n"
                "- Tilt slightly to avoid glare and keep the text sharp. Flatten a creased bag first.\n"
                "- If it does not all fit, photograph the ingredients first and type the barcode number below."
            ))
    # 이전 제품의 번호를 미리 채우지 않는다 (다른 제품의 DB 정보로 판정하게 된다)
    barcode = st.text_input(t("바코드 숫자 (선택)", "Barcode number (optional)"), max_chars=14, key="f_barcode",
                            placeholder=t("예: 8801045383767", "e.g. 8801045383767"),
                            help=t("사진에서 자동으로 읽습니다. 바코드가 사진에 없을 때만 입력하세요.",
                                   "It is read from the photo automatically. Type it only when the photo does not show it."))
    if st.button(t("분석하기", "Analyze"), type="primary"):
        if data is None and not pasted.strip() and not barcode.strip():
            st.error(t("사진, 라벨 글자, 바코드 숫자 중 하나가 필요합니다.", "Add a photo, label text or a barcode number."), icon=":material/error:")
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
        with st.spinner(t("글자를 읽고 있습니다 (처음에는 1분 정도 걸릴 수 있어요)…",
                          "Reading the text (the first time can take about a minute)…")):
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
    ss.edit_df = pd.DataFrame({"text": ex["segments"], "label": ex["labels"]}, dtype=object)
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
        st.header(t("판정 이유", "Why"))
        st.html(ui.reasons_html(v))
    label = ui.label_html(ocr_info, v)
    if label:
        st.header(t("라벨에서 찾은 위치", "Where it is on the label"))
        st.html(label)
    n = v.nutrients_used
    if n and n.has_any():
        st.header(t("영양정보", "Nutrition facts"))
        st.html(ui.nutrients_html(n, v.nutrients_source, ss.profile))
    elif v.sources_used:
        st.caption(t("정보 출처: ", "Sources: ") + " · ".join(v.sources_used))


def page_result() -> None:
    p: Profile = ss.profile
    if not ss.get("image_hash") and not ss.get("pasted") and not ss.get("barcode"):
        st.title(t("결과", "Result"))
        st.markdown(t("아직 분석한 제품이 없습니다. 식품 뒷면 사진을 찍으면 여기에 판정이 나옵니다.",
                      "No product has been analyzed yet. Take a photo of the back of a package and the answer appears here."))
        if st.button(t("사진 찍기", "Take a photo"), type="primary"):
            st.switch_page(PAGES["photo"])
        disclaimer()
        return
    verdict_slot = st.container()  # 판정을 맨 위에 두고, 계산에 필요한 입력은 아래에 둔다
    with verdict_slot:
        ex = run_extraction()
        if ex["error"]:
            st.error(t("글자 인식 엔진을 실행하지 못했습니다: ", "The text recognition engine could not run: ") + ex["error"], icon=":material/error:")

    # 바코드 → 식품 DB
    st.header(t("정보가 맞는지 확인하기", "Check the information"))
    col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
    code = col1.text_input(t("바코드", "Barcode"), ss.get("barcode", ""), max_chars=14,
                           help=t("사진에서 읽은 번호입니다. 틀렸으면 고치세요.", "The number read from the photo. Correct it if it is wrong."))
    code = clean_code(code)
    if code and not gtin_valid(code):
        verdict_slot.warning(t("바코드 검증 숫자가 맞지 않습니다. 아래에서 숫자를 확인하세요.",
                               "The barcode check digit does not match. Check the number below."), icon=":material/warning:")
    use_api = col2.toggle(t("DB 조회", "Use databases"), value=True, key="f_use_db",
                          help=t("바코드 번호만 식품 DB로 보냅니다.", "Only the barcode number is sent to food databases."))
    officials = []
    if code and use_api:
        ss.barcode = code
        with verdict_slot, st.spinner(t("식품 DB에서 찾는 중…", "Searching the food databases…")):
            officials = cached_lookup(code, p.country, bool(secret("MFDS_API_KEY")), bool(secret("USDA_API_KEY")))

    # 인식 결과 (사용자 수정 반영)
    df = ss.edit_df
    segs = df["text"].fillna("").astype(str).tolist()
    labels = [x if x in LABELS else "other" for x in df["label"].tolist()]
    verified = ss.get("user_verified", False) or bool(ss.get("pasted"))
    conf = 1.0 if verified else ex["mean_conf"]
    ocr_info = ocr_label(segs, labels, conf, p.country, verified) if segs else None
    if ocr_info is not None and not ocr_info.found:
        ocr_info = None

    v = decide(p, ocr_info, officials)
    with verdict_slot:
        render_verdict(v, ocr_info, officials)

    # 정보 출처별 상세
    with st.expander(t("정보 출처별 내용", "Details by source")):
        if ex["engine"]:
            low = ex["mean_conf"] < LOW_CONFIDENCE and not verified
            st.markdown(t(f"**사진 인식**: {ex['engine']}, 줄 분류: {ex['classifier']}, 평균 신뢰도 {ex['mean_conf']:.0%}",
                          f"**Photo**: {loc(ex['engine'])}, line sorting: {loc(ex['classifier'])}, "
                          f"average confidence {ex['mean_conf']:.0%}") + (t(" (낮음)", " (low)") if low else ""))
            if ocr_info:
                st.markdown(f"- {t('원재료', 'Ingredients')}: {ocr_info.ingredients_text or '—'}\n"
                            f"- {t('알레르기 표시', 'Allergen statement')}: {ocr_info.allergen_text or '—'}")
        for o in officials:
            if o.found:
                st.markdown(f"**{o.source_label}**: {o.product_name or t('(제품명 없음)', '(no product name)')}"
                            + (f" · [{t('원본', 'original')}]({o.url})" if o.url else ""))
                if o.maker or o.category:
                    st.markdown(f"- {t('제조사', 'Maker')}: {o.maker or '—'}\n- {t('식품유형', 'Food type')}: {o.category or '—'}")
                none = t("정보 없음", "no information")
                st.markdown(f"- {t('원재료', 'Ingredients')}: {o.ingredients_text or none}\n"
                            f"- {t('알레르기 태그', 'Allergen tags')}: {', '.join(o.allergen_tags) or none}")
            else:
                st.markdown(f"**{o.source_label}**: " + (loc(o.error) or t("이 바코드의 제품이 없습니다", "no product with this barcode")))
        if any(o.source == "mfds" and o.has_ingredients() for o in officials):
            st.caption(t("식약처 원재료는 제조사가 보고한 이름 그대로라 복합원재료의 세부 성분이 빠져 있습니다. 위험을 찾는 데만 씁니다.",
                         "Korea MFDS ingredients are listed as reported by the maker and leave out what is inside compound "
                         "ingredients. They are used only to find risks."))
        cmp = v.comparison
        if cmp.get("compared"):
            title = t("**사진 ↔ 공식 DB 비교**", "**Photo vs database**")
            overlap = cmp.get("ingredient_overlap")
            st.markdown(title if overlap is None else title + t(f": 원재료 일치율 {overlap:.0%}", f": ingredient match {overlap:.0%}"))
        if officials and any(o.source == "off" and o.found for o in officials):
            st.caption(t("Open Food Facts 데이터: ODbL 라이선스, 사용자 참여형이라 정확도에 편차가 있습니다.",
                         "Open Food Facts data: ODbL license. It is contributed by users, so accuracy varies."))

    # 인식 결과 확인·수정 (F16)
    with st.expander(t("인식된 글자 확인·수정", "Check and correct the text"), expanded=ex["mean_conf"] < LOW_CONFIDENCE and not verified and bool(segs)):
        st.caption(t("잘못 읽은 글자를 고치거나 분류를 바꾼 뒤 [다시 판정]을 누르세요. 줄을 추가할 수도 있습니다.",
                     "Correct misread text or change its type, then press [Judge again]. You can also add lines."))
        edited = st.data_editor(
            ss.get("draft_df", df), num_rows="dynamic", width="stretch", hide_index=True, key="editor",
            column_config={
                "text": st.column_config.TextColumn(t("글자", "Text"), width="large"),
                "label": st.column_config.SelectboxColumn(t("분류", "Type"), options=list(LABELS), format_func=segment_label,
                                                          required=True),
            },
        )
        ss.editor_out = edited
        if st.button(t("다시 판정", "Judge again")):
            ss.edit_df = edited.reset_index(drop=True)
            ss.pop("draft_df", None)
            ss.pop("editor_out", None)
            ss.user_verified = True
            st.rerun()

    with st.container(key="actions", horizontal=True):
        if st.button(t("다른 제품 찍기", "Check another product"), type="primary"):
            reset_photo()
            st.switch_page(PAGES["photo"])
        if st.button(t("건강 정보 바꾸기", "Change health info")):
            st.switch_page(PAGES["profile"])
    disclaimer()


# ---------------------------------------------------------------- 페이지: 소개

def page_about() -> None:
    st.title(t("소개", "About"))
    st.markdown(t(ABOUT_KO, ABOUT_EN))
    disclaimer()


ABOUT_KO = """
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
"""

ABOUT_EN = """
## Why we made it
People with allergies, diabetes or high blood pressure have to read small-print ingredients and nutrition facts every time they choose food.
Allergens hide behind chemical names such as 'sodium caseinate', and products from abroad use different formats and languages.

## How it works
1. **Text recognition (AI)**: PaddleOCR reads Korean and English, and the text boxes are grouped into lines and cells.
2. **Line sorting**: Word rules sort each line into nutrition, ingredients, allergen statement, cross-contact or other. We also built a machine learning model (scikit-learn) to compare. The rules were more accurate on real photos, so they are the default.
3. **Barcode → food databases**: Only the barcode number is sent to Open Food Facts (plus Korea MFDS and USDA) to get official information.
4. **Hidden ingredient dictionary**: It links chemical names to the food they come from (for example sodium caseinate → milk, soy lecithin → soy). Each entry has a chemical basis and a source.
5. **Judgment**: An allergen counts if it appears in either the photo or a database. The order of priority is Do not eat, Can't tell, Caution, OK to eat. When we are not sure, we never answer 'OK to eat'.

## Limits
- Photos with glare, curved surfaces or tiny print can be misread. When confidence is low, the answer is 'Can't tell'.
- Open Food Facts is contributed by users and may differ from the actual package. When they differ, the answer is 'Caution'.
- Ingredients with an unclear source (such as lecithin or gelatin with no stated origin) are treated as possible matches, to be safe.

## Data sources
Korea MFDS allergen labeling standard (amended 2026-11-26, 26 allergens), the 9 major food allergens of the US FDA,
Open Food Facts (ODbL), Food Safety Korea OpenAPI, USDA FoodData Central, WHO/IUIS Allergen Nomenclature, FARE.
"""


PAGES = {
    "home": st.Page(page_home, title=t("홈", "Home"), icon=":material/home:", url_path="home", default=True),
    "profile": st.Page(page_profile, title=t("건강 정보", "Health info"), icon=":material/checklist:", url_path="profile"),
    "photo": st.Page(page_photo, title=t("사진", "Photo"), icon=":material/photo_camera:", url_path="photo"),
    "result": st.Page(page_result, title=t("결과", "Result"), icon=":material/fact_check:", url_path="result"),
    "about": st.Page(page_about, title=t("소개", "About"), icon=":material/info:", url_path="about"),
}
current = st.navigation(list(PAGES.values()), position="hidden")
st.html(STYLE)
if lang() == "en":
    st.html("<style>:root { --t-retake: 'Retake'; --t-shoot: 'Take photo'; --t-pick: 'Choose photo'; --t-limit: 'Up to 25MB'; }</style>")
ss.w_lang = ss.lang  # 버튼 상태는 st.switch_page 때 초기화되므로, 언어는 ss.lang에 따로 둔다
with st.container(key="langbar"):
    st.segmented_control("언어 / Language", ["en", "ko"], format_func={"en": "EN", "ko": "KR"}.get, key="w_lang",
                         required=True, on_change=change_lang, label_visibility="collapsed")
with st.container(key="nav", horizontal=True):
    for page in PAGES.values():
        st.page_link(page)
_n = [pg.title for pg in PAGES.values()].index(current.title) + 1
st.html(f"<style>.st-key-nav > :nth-child({_n}) a {{ background: rgba(29, 29, 27, .1); }}"
        f".st-key-nav > :nth-child({_n}) a p {{ font-weight: 700; }}</style>")
current.run()
