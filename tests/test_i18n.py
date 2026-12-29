"""언어 전환: 판정은 언어와 무관하고, 영어 화면에 한국어 문구가 남지 않아야 한다."""
import re
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ui
from core.i18n import lang, loc, loc_basis, loc_reference, set_lang
from core.judge import judge
from core.models import SOURCE_MFDS, SOURCE_OCR, SOURCE_OFF, LabelInfo, Nutrients, Profile
from core.rules import get_rule, load_allergen_db, load_hidden_dictionary

HANGUL = re.compile("[가-힣]")


@pytest.fixture(autouse=True)
def reset_lang():
    yield
    set_lang("ko")


def test_every_dictionary_explanation_has_english():
    set_lang("en")
    quoted = re.compile(r"'[^']*'")  # 라벨의 한국어 낱말을 설명하는 인용은 남아도 된다
    for e in load_hidden_dictionary() + load_allergen_db():
        assert not HANGUL.search(quoted.sub("", loc_basis(e.get("basis", "")))), e["basis"]
        assert not HANGUL.search(loc_reference(e.get("source", ""))), e["source"]


def test_data_phrases():
    set_lang("en")
    assert loc("1회 제공량(30g)") == "per serving (30g)"
    assert loc("총 내용량(300g)") == "whole package (300g)"
    for s in ("표시 기준 확인 필요", "USDA API 키 없음", "식약처 조회 실패: 연결 실패 (Timeout)", "식약처 조회 실패: INFO-300 한국어 안내",
              "규칙 기반", "머신러닝 (TF-IDF + 로지스틱 회귀)", "직접 입력", "없음"):
        assert not HANGUL.search(loc(s)), s


def _cases():
    ocr = dict(source=SOURCE_OCR, found=True, confidence=0.9)
    kr = Profile(allergens=["milk", "egg", "walnut"], sodium_limit_mg=600, sugar_limit_g=10)
    us = Profile(country="US", allergens=["milk", "tree_nut"], sodium_limit_mg=600)
    ing = "wheat flour, sugar, soybean oil, salt, yeast"
    yield kr, LabelInfo(ingredients_text="wheat flour, sodium caseinate, lecithin, sugar", allergen_text="milk", **ocr,
                        nutrients=Nutrients(900, 30, "1회 제공량(30g)"), cross_texts=["may contain walnut", "may contain peanut"]), []
    yield kr, None, []
    yield kr, LabelInfo(**ocr), [LabelInfo(source=SOURCE_MFDS, found=True, product_name="A", ingredients_text="sugar")]
    yield us, LabelInfo(ingredients_text=ing, **ocr), []
    yield us, LabelInfo(ingredients_text=ing, allergen_text="Contains: wheat", **ocr, nutrients=Nutrients(100, 5, "100g")), [
        LabelInfo(source=SOURCE_OFF, found=True, product_name="milk cookie", ingredients_text="rice, corn, oats, cocoa",
                  allergen_tags=["soy"], nutrients=Nutrients(500, 40, "100g"))]
    yield Profile(), LabelInfo(ingredients_text=ing, allergen_text="Contains: wheat", **ocr), []


def test_same_verdict_and_no_korean_in_english():
    for p, ocr, offs in _cases():
        set_lang("ko")
        ko = judge(p, ocr, offs)
        set_lang("en")
        en = judge(p, ocr, offs)
        assert ko.level == en.level
        assert [(r.level, r.words) for r in ko.reasons + ko.cross_warnings] == [(r.level, r.words) for r in en.reasons + en.cross_warnings]
        html = ui.verdict_html(en, p) + ui.reasons_html(en) + ui.label_html(ocr, en) + ui.conditions_html(p) + ui.product_html(offs)
        if en.nutrients_used:
            html += ui.nutrients_html(en.nutrients_used, en.nutrients_source, p)
        # 한국 라벨 문구의 예시 '○○ 함유'만 한국어로 남는다
        assert not HANGUL.search(html.replace("○○ 함유", "")), html


def test_language_is_separate_per_visitor():
    set_lang("en")
    seen = []
    th = threading.Thread(target=lambda: seen.append((lang(), get_rule("KR").label)))
    th.start(); th.join()
    assert seen == [("ko", "한국")] and get_rule("KR").label == "Korea"


def _text(at) -> str:
    out = []
    for kind in ("markdown", "caption", "title", "header", "button", "radio", "toggle", "text_input", "number_input",
                 "text_area", "expander", "error", "warning"):
        for e in at.get(kind):
            out += [str(getattr(e, a, "") or "") for a in ("value", "label", "placeholder", "help")]
    out += [e.proto.body for e in at.get("html") if "<style>" not in e.proto.body and "--ink" not in e.proto.body]
    return "\n".join(out)


def test_app_switches_language_and_keeps_inputs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception and "식품 뒷면에서" in _text(at)
    at.session_state["lang"] = "en"
    at.run()
    assert not at.exception
    assert "Find what you need to avoid" in _text(at) and not HANGUL.search(_text(at)), _text(at)


def test_language_survives_switch_page():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.session_state["lang"] = "en"
    at.run()
    next(b for b in at.button if b.label == "Add health info").click().run()
    assert not at.exception and at.session_state["lang"] == "en"
