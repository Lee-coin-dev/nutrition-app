"""Nutrition health info — 식품 뒷면 사진 한 장으로 내 조건에 맞지 않는 성분과 수치를 찾는 웹앱.

실행: streamlit run app.py
건강 정보와 사진은 이 브라우저 세션에만 두고 저장하거나 외부로 보내지 않는다.
"""
from __future__ import annotations

import hashlib
import os

import pandas as pd
import streamlit as st

from core.api import APP_NAME, lookup_all
from core.barcode import clean_code, gtin_valid
from core.classifier import LABEL_KO, LABELS
from core.models import Level, Profile
from core.ocr import LOW_CONFIDENCE, load_image
from core.pipeline import classify_text, decide, extract_from_image, ocr_label
from core.rules import COUNTRIES, allergen_name, get_rule

st.set_page_config(page_title=APP_NAME, page_icon="🥫", layout="centered")

DISCLAIMER = (
    "이 앱은 식품 라벨 확인을 돕는 도구이며 의료 판단을 대신하지 않습니다. "
    "사진 인식과 식품 DB는 틀릴 수 있으니, 먹기 전에 포장의 원재료명과 알레르기 표시를 직접 확인하고 "
    "필요하면 의사·약사와 상의하세요."
)
LEVEL_STYLE = {
    Level.BLOCK: ("#fdecea", "#b3261e"),
    Level.UNKNOWN: ("#eef0f3", "#44474e"),
    Level.CAUTION: ("#fff4e0", "#8a5300"),
    Level.SAFE: ("#e7f5ea", "#1e6b34"),
}


def secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "") or os.environ.get(name, ""))
    except Exception:  # secrets.toml이 없을 때
        return os.environ.get(name, "")


for _k in ("OCR_ENGINE", "LINE_CLASSIFIER"):
    if secret(_k):
        os.environ[_k] = secret(_k)

ss = st.session_state
ss.setdefault("profile", Profile())
ss.setdefault("profile_saved", False)


# ---------------------------------------------------------------- 공통 조각

def disclaimer() -> None:
    st.caption("ℹ️ " + DISCLAIMER)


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
    st.title("🥫 Nutrition health info")
    st.markdown(
        "**식품 뒷면 사진 한 장으로**, 내 알레르기와 건강 조건에 맞지 않는 성분과 수치를 찾아 "
        "**이유와 정보 출처**를 함께 보여줍니다. 한국·미국 제품을 지원합니다."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown("**① 건강 정보**  \n피해야 할 알레르기 성분, 당류·나트륨 기준치, 국가")
    c2.markdown("**② 사진**  \n영양정보·원재료·바코드가 보이게 찍거나 첨부")
    c3.markdown("**③ 결과**  \n⛔ 먹으면 안 됨 · ❓ 판단 불가 · ⚠️ 주의 · ✅ 먹어도 됨")
    st.page_link(PAGES["profile"], label="시작하기 →", icon="🩺")
    st.info("건강 정보와 사진은 이 브라우저 창(세션)에만 있고, 저장하거나 다른 곳으로 보내지 않습니다. "
            "식품 DB에는 바코드 번호만 보냅니다.")
    disclaimer()


# ---------------------------------------------------------------- 페이지: 건강 정보

def page_profile() -> None:
    st.header("🩺 건강 정보")
    p: Profile = ss.profile
    country = st.radio("제품을 산 나라", COUNTRIES, index=COUNTRIES.index(p.country), horizontal=True,
                       format_func=lambda c: get_rule(c).label,
                       help="나라마다 알레르기 표시 대상, 나트륨 기준치, 라벨 형식이 다릅니다.")
    rule = get_rule(country)

    st.subheader("피해야 할 알레르기 성분")
    st.caption(rule.list_note)
    chosen = []
    cols = st.columns(3)
    for i, aid in enumerate(rule.allergens):
        label = allergen_name(aid) + (" 🆕" if aid in rule.new_2028 else "")
        if cols[i % 3].checkbox(label, value=aid in p.allergens, key=f"alg_{country}_{aid}"):
            chosen.append(aid)
    if rule.new_2028:
        st.caption("🆕 2028년부터 표시 의무 (그 전 제품은 알레르기 표시란에 없을 수 있어 원재료명에서 찾습니다)")
    custom = st.text_input("목록에 없는 성분 (쉼표로 구분)", ", ".join(p.custom_terms),
                           placeholder="예: 키위, 망고, mustard",
                           help="성분 사전에 있는 식품이면 다른 이름(예: 키위 → kiwifruit)까지 함께 찾습니다.")

    st.subheader("수치 기준 (한 번에 먹는 양 기준)")
    c1, c2 = st.columns(2)
    with c1:
        use_na = st.toggle("나트륨 제한", value=p.sodium_limit_mg is not None)
        na = st.number_input("나트륨 상한 (mg)", 0, 5000, int(p.sodium_limit_mg or rule.sodium_daily_mg // 3),
                             step=50, disabled=not use_na,
                             help=f"{rule.label} 1일 기준치 {rule.sodium_daily_mg:,}mg. 한 끼로 1/3을 기본값으로 둡니다.")
    with c2:
        use_su = st.toggle("당류 제한", value=p.sugar_limit_g is not None)
        su = st.number_input("당류 상한 (g)", 0.0, 200.0, float(p.sugar_limit_g or 10.0), step=1.0,
                             disabled=not use_su, help=rule.sugar_daily_note)

    if st.button("저장하고 사진 찍기 →", type="primary"):
        if country != p.country:
            reset_photo()
        ss.profile = Profile(
            country=country,
            allergens=chosen,
            custom_terms=[t.strip() for t in custom.split(",") if t.strip()],
            sodium_limit_mg=float(na) if use_na else None,
            sugar_limit_g=float(su) if use_su else None,
        )
        ss.profile_saved = True
        st.switch_page(PAGES["photo"])
    st.caption("🔒 이 정보는 이 세션에만 있고 창을 닫으면 사라집니다.")
    disclaimer()


# ---------------------------------------------------------------- 페이지: 사진

def page_photo() -> None:
    st.header("📷 사진")
    p: Profile = ss.profile
    if not ss.profile_saved:
        st.warning("먼저 건강 정보를 입력하세요.")
        st.page_link(PAGES["profile"], label="건강 정보 입력", icon="🩺")
    rule = get_rule(p.country)
    with st.expander("촬영 가이드", expanded=False):
        st.markdown(
            f"- **{rule.label} 라벨**: {rule.label_format}\n"
            "- 영양정보, 원재료명, 알레르기 표시, 바코드가 **한 장에** 들어오게 찍으세요.\n"
            "- 빛 반사가 없게 비스듬히, 글씨가 선명하게. 구겨진 봉지는 펴서 찍으세요.\n"
            "- 한 장에 다 안 들어오면 원재료가 보이는 면을 우선 찍고, 바코드는 아래에 숫자로 입력하세요."
        )
    tab_cam, tab_file, tab_text = st.tabs(["카메라", "갤러리 첨부", "글자 직접 입력"])
    data = None
    with tab_cam:
        shot = st.camera_input("식품 뒷면을 찍으세요")
        if shot is not None:
            data = shot.getvalue()
    with tab_file:
        up = st.file_uploader("사진 첨부 (JPG, PNG, HEIC)", type=["jpg", "jpeg", "png", "heic", "heif", "webp"])
        if up is not None:
            data = up.getvalue()
    with tab_text:
        pasted = st.text_area("라벨의 원재료명·알레르기 표시·영양정보를 붙여넣으세요", height=180,
                              placeholder="원재료명: 밀가루(밀:미국산), 설탕, 대두유, 탈지분유(우유)...\n"
                                          "밀, 대두, 우유 함유\n이 제품은 땅콩을 사용한 제품과 같은 제조시설에서 제조하고 있습니다.\n"
                                          "나트륨 450mg  당류 12g")
        if st.button("이 글자로 판정하기"):
            if pasted.strip():
                reset_photo()
                ss.pasted = pasted
                st.switch_page(PAGES["result"])

    barcode = st.text_input("바코드 숫자 (자동 인식이 안 될 때)", ss.get("barcode", ""), max_chars=14,
                            placeholder="예: 8801045383767")
    if data is not None:
        st.image(data, width=260)
    if st.button("분석하기", type="primary", disabled=data is None and not barcode.strip()):
        h = hashlib.sha256(data).hexdigest() if data else ""
        if h != ss.get("image_hash"):
            reset_photo()
            ss.image_hash = h
            ss.image_bytes = data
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
    ss.edit_df = pd.DataFrame({"글자": ex["segments"], "분류": [LABEL_KO[l] for l in ex["labels"]]})
    if not ss.get("barcode") and ex["barcodes"]:
        ss.barcode = ex["barcodes"][0]
    return ex


def render_verdict(v) -> None:
    bg, fg = LEVEL_STYLE[v.level]
    st.markdown(
        f"<div style='background:{bg};color:{fg};padding:18px 20px;border-radius:12px;"
        f"font-size:1.6rem;font-weight:700;margin-bottom:8px'>{v.headline}</div>",
        unsafe_allow_html=True,
    )
    if v.sources_used:
        st.caption("정보 출처: " + " · ".join(v.sources_used))
    if not v.reasons and not v.cross_warnings:
        st.success("내 조건에 맞지 않는 성분이나 수치를 찾지 못했습니다. (원재료와 알레르기 정보를 확인함)")
    for r in v.reasons:
        with st.container(border=True):
            st.markdown(f"**{r.level.emoji} {r.message}**")
            meta = []
            if r.words:
                meta.append("원문: " + ", ".join(f"`{w}`" for w in r.words))
            if r.source:
                meta.append("출처: " + r.source)
            if meta:
                st.markdown("  \n".join(meta))
            if r.detail:
                st.caption("🧪 " + r.detail)
    for c in v.cross_warnings:
        with st.container(border=True):
            st.markdown(f"**⚠️ {c.message}**")
            st.caption(f"원문: {c.words[0]} — 출처: {c.source}")


def page_result() -> None:
    st.header("🔎 결과")
    p: Profile = ss.profile
    if not ss.get("image_hash") and not ss.get("pasted") and not ss.get("barcode"):
        st.info("먼저 사진을 찍거나 첨부하세요.")
        st.page_link(PAGES["photo"], label="사진 찍기", icon="📷")
        disclaimer()
        return
    ex = run_extraction()
    if ex["error"]:
        st.error("글자 인식 엔진을 실행하지 못했습니다: " + ex["error"])

    # 바코드 → 식품 DB
    col1, col2 = st.columns([3, 1])
    code = col1.text_input("바코드", ss.get("barcode", ""), max_chars=14,
                           help="사진에서 읽은 번호입니다. 틀렸으면 고치세요.")
    code = clean_code(code)
    if code and not gtin_valid(code):
        col1.caption("⚠️ 바코드 검증 숫자가 맞지 않습니다. 숫자를 확인하세요.")
    use_api = col2.toggle("DB 조회", value=True, help="바코드 번호만 식품 DB로 보냅니다.")
    officials = []
    if code and use_api:
        ss.barcode = code
        with st.spinner("식품 DB에서 찾는 중…"):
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
    render_verdict(v)

    # 수치
    n = v.nutrients_used
    if n and n.has_any():
        c1, c2, c3 = st.columns(3)
        c1.metric("나트륨", f"{n.sodium_mg:g} mg" if n.sodium_mg is not None else "—",
                  help=f"기준: {n.basis}" if n.basis else None)
        c2.metric("당류", f"{n.sugar_g:g} g" if n.sugar_g is not None else "—")
        c3.metric("기준", n.basis or "—")
        st.caption("수치 출처: " + v.nutrients_source)

    # 정보 출처별 상세
    with st.expander("정보 출처별 내용"):
        if ex["engine"]:
            st.markdown(f"**사진 인식** — {ex['engine']}, 줄 분류: {ex['classifier']}, "
                        f"평균 신뢰도 {ex['mean_conf']:.0%}" + (" (낮음)" if ex["mean_conf"] < LOW_CONFIDENCE and not verified else ""))
            if ocr_info:
                st.markdown(f"- 원재료: {ocr_info.ingredients_text or '—'}\n- 알레르기 표시: {ocr_info.allergen_text or '—'}")
        for o in officials:
            if o.found:
                st.markdown(f"**{o.source_label}** — {o.product_name or '(제품명 없음)'}" + (f" · [원본]({o.url})" if o.url else ""))
                st.markdown(f"- 원재료: {o.ingredients_text or '—'}\n- 알레르기 태그: {', '.join(o.allergen_tags) or '—'}")
            else:
                st.markdown(f"**{o.source_label}** — " + (o.error or "이 바코드의 제품이 없습니다"))
        cmp = v.comparison
        if cmp.get("compared"):
            st.markdown(f"**사진 ↔ 공식 DB 비교** — 원재료 일치율: "
                        f"{cmp['ingredient_overlap']:.0%}" if cmp.get("ingredient_overlap") is not None else "**사진 ↔ 공식 DB 비교**")
        if officials and any(o.source == "off" and o.found for o in officials):
            st.caption("Open Food Facts 데이터: ODbL 라이선스, 사용자 참여형이라 정확도에 편차가 있습니다.")

    # 인식 결과 확인·수정 (F16)
    with st.expander("인식된 글자 확인·수정", expanded=ex["mean_conf"] < LOW_CONFIDENCE and not verified and bool(segs)):
        st.caption("잘못 읽은 글자를 고치거나 분류를 바꾼 뒤 '다시 판정'을 누르세요. 줄을 추가할 수도 있습니다.")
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

    st.divider()
    c1, c2 = st.columns(2)
    c1.page_link(PAGES["photo"], label="다른 제품 찍기", icon="📷")
    c2.page_link(PAGES["profile"], label="건강 정보 바꾸기", icon="🩺")
    st.warning("⚠️ " + DISCLAIMER)


# ---------------------------------------------------------------- 페이지: About

def page_about() -> None:
    st.header("ℹ️ About")
    st.markdown("""
**만든 이유** — 알레르기나 당뇨·고혈압이 있는 사람은 식품을 고를 때마다 작은 글씨의 원재료명과 영양정보를 읽어야 합니다.
알레르기 성분은 '카제인나트륨'처럼 화학 이름으로 숨어 있고, 해외 제품은 표시 방식과 언어도 다릅니다.

**작동 원리**
1. **글자 인식(AI)** — EasyOCR로 한국어·영어를 읽고, 글자 상자를 줄과 칸으로 묶습니다.
2. **줄 분류(머신러닝)** — scikit-learn(TF-IDF + 로지스틱 회귀)이 각 줄을 영양성분 / 원재료 / 알레르기 표시 / 교차오염 / 기타로 나눕니다.
3. **바코드 → 식품 DB** — 바코드 번호만 Open Food Facts(및 식약처·USDA)로 보내 공식 정보를 가져옵니다.
4. **숨은 성분 사전** — 화학 이름을 원인 식품과 연결합니다 (예: 카제인나트륨 → 우유, 대두레시틴 → 대두). 각 항목에 화학적 근거와 출처가 있습니다.
5. **판정** — 알레르기는 사진과 DB 중 하나라도 있으면 해당으로 봅니다. 우선순위는 ⛔ > ❓ > ⚠️ > ✅이며, 확신이 없으면 '먹어도 됨'을 내지 않습니다.

**한계**
- 반사·곡면·작은 글씨가 있는 사진은 잘못 읽을 수 있습니다. 신뢰도가 낮으면 '판단 불가'로 알립니다.
- Open Food Facts는 사용자 참여형 데이터라 실제 포장과 다를 수 있습니다. 다르면 '주의'로 알립니다.
- 원료가 분명하지 않은 성분(예: 출처 없는 레시틴, 젤라틴)은 안전 쪽으로 '해당 가능'으로 봅니다.

**데이터 출처** — 식품의약품안전처 알레르기 유발물질 표시 기준(2026-11-26 개정, 26종), 미국 FDA 주요 식품 알레르기 9종,
Open Food Facts (ODbL), 식품안전나라 OpenAPI, USDA FoodData Central, WHO/IUIS Allergen Nomenclature, FARE.
""")
    disclaimer()


PAGES = {
    "home": st.Page(page_home, title="홈", icon="🏠", url_path="home", default=True),
    "profile": st.Page(page_profile, title="건강 정보", icon="🩺", url_path="profile"),
    "photo": st.Page(page_photo, title="사진", icon="📷", url_path="photo"),
    "result": st.Page(page_result, title="결과", icon="🔎", url_path="result"),
    "about": st.Page(page_about, title="About", icon="ℹ️", url_path="about"),
}
st.navigation(list(PAGES.values()), position="top").run()
