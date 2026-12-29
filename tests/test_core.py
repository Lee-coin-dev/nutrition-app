"""핵심 규칙 테스트. 실행: pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.barcode import clean_code, gtin_valid, variants
from core.classifier import RuleClassifier, list_commas, rule_label
from core.extract import build_ocr_label, fix_ocr_numbers, parse_nutrients, split_segments
from core.judge import judge, truncated_fragments
from core.matcher import find_allergens, find_custom_terms
from core.models import SOURCE_OFF, LabelInfo, Level, Nutrients, Profile
from core.rules import expand_allergens, get_rule


def ids(text):
    return {m.allergen for m in find_allergens(text)}


# ---------------- 성분 찾기

def test_hidden_ingredients_ko_en():
    assert "milk" in ids("카제인나트륨(우유)")
    assert "milk" in ids("sodium caseinate")
    assert "soy" in ids("대두레시틴")
    assert "soy" in ids("soy lecithin")
    assert "wheat" in ids("소맥분")
    assert "milk" in ids("가공버터")


def test_false_friends_are_excluded():
    assert "milk" not in ids("코코아버터, 카카오버터")
    assert "milk" not in ids("cocoa butter, peanut butter")  # peanut butter는 땅콩
    assert "peanut" in ids("peanut butter")
    assert "wheat" not in ids("밀크초콜릿, 메밀, 호밀")
    assert "wheat" not in ids("gluten-free rice flour")
    assert "milk" not in ids("dairy-free")
    assert not ids("포도당, 사과산")  # 직접 입력 식품이 아니면 아무것도 아님


def test_specific_lecithin_does_not_trigger_generic():
    found = find_allergens("대두레시틴")
    assert not any(m.allergen == "egg" for m in found)  # 일반 '레시틴'(대두/달걀 가능성)으로 다시 잡히지 않음
    generic = find_allergens("레시틴")
    assert {m.allergen for m in generic} >= {"soy", "egg"}
    assert all(m.certainty == "possible" for m in generic)


def test_single_char_tokens_only_match_whole_items():
    assert "crab" in ids("새우, 게, 오징어")
    assert "crab" not in ids("게르마늄")
    assert "pine_nut" in ids("잣, 호두")


def test_custom_terms_expand_through_dictionary():
    assert find_custom_terms("Gold kiwifruit puree", ["키위"])
    assert not find_custom_terms("포도당, 사과산", ["포도", "사과"])


def test_us_tree_nut_includes_walnut():
    assert {"walnut", "almond"} <= expand_allergens(["tree_nut"])
    assert "mackerel" in expand_allergens(["fish"])


# ---------------- 추출

def test_nutrients_ko_with_ocr_errors():
    n = parse_nutrients("총내용량90g 나를920mg 46% 당류4g4%")
    assert n.sodium_mg == 920 and n.sugar_g == 4 and n.basis.startswith("총 내용량")
    assert fix_ocr_numbers("85Omg") == "850mg"
    assert parse_nutrients("나트륨 1,200mg").sodium_mg == 1200


def test_nutrients_us():
    n = parse_nutrients("Serving Size 3/4 cup (27g)\nSodium 190mg 8%\nTotal Sugars 5g\nIncludes 3g Added Sugars", "US")
    assert n.sodium_mg == 190 and n.sugar_g == 5


def test_additive_sodium_is_not_nutrient_line():
    assert rule_label("D-소비톨(감미료),소브산칼륨(보존료),메타인산나트륨,호박산이나트륨") == "ingredients"


def test_segments_split_cross_sentence():
    segs = split_segments("알레르기 유발물질: 우유, 대두 함유. 이 제품은 땅콩을 사용한 제품과 같은 제조시설에서 제조")
    assert len(segs) == 2


def test_number_commas_are_not_list_commas():
    assert list_commas("3개 5,000원 2,500") == 0
    assert list_commas("설탕, 소금, 밀가루") == 2


# ---------------- 분류

def test_classifier_multiline_cross_and_ingredient_block():
    lines = ["원재료명: 밀가루(밀:미국산), 설탕", "쇼트닝, 정제소금, 탈지분유(우유)", "밀, 우유 함유",
             "이 제품은 땅콩, 호두, 새우,", "게를 사용한 제품과 같은 제조시설에서 제조하고 있습니다", "나트륨 450mg 23%"]
    labels = RuleClassifier().predict(lines)
    assert labels == ["ingredients", "ingredients", "allergen", "cross_contamination", "cross_contamination", "nutrition"]


# ---------------- 판정

def ocr_info(lines, conf=0.95):
    labels = RuleClassifier().predict(lines)
    return build_ocr_label(lines, labels, conf, "KR")


LABEL = ["원재료명: 밀가루(밀:미국산), 설탕, 쇼트닝, 카제인나트륨, 정제소금", "밀, 우유 함유",
         "이 제품은 땅콩을 사용한 제품과 같은 제조시설에서 제조하고 있습니다", "나트륨 850mg 43% 당류 12g 12%"]


def test_block_on_hidden_ingredient():
    v = judge(Profile("KR", ["milk"]), ocr_info(LABEL), [])
    assert v.level == Level.BLOCK
    assert any("카제인나트륨" in w or "우유" in w for r in v.reasons for w in r.words)


def test_cross_contamination_is_caution_not_block():
    v = judge(Profile("KR", ["peanut"]), ocr_info(LABEL), [])
    assert v.level == Level.CAUTION
    assert v.cross_warnings and "땅콩" in v.cross_warnings[0].message


def test_limits():
    v = judge(Profile("KR", [], sodium_limit_mg=600), ocr_info(LABEL), [])
    assert v.level == Level.CAUTION
    v = judge(Profile("KR", [], sodium_limit_mg=900, sugar_limit_g=20), ocr_info(LABEL[:2] + LABEL[3:]), [])
    assert v.level == Level.SAFE


def test_unknown_when_nothing_readable():
    v = judge(Profile("KR", ["milk"]), ocr_info(["2027.03.31 까지", "3개 5,000원"], 0.9), [])
    assert v.level == Level.UNKNOWN
    v = judge(Profile("KR", ["milk"]), ocr_info(LABEL[:2], 0.2), [])  # 신뢰도가 낮아도 성분이 보이면 ⛔
    assert v.level == Level.BLOCK


def test_low_confidence_without_hits_is_unknown_not_safe():
    v = judge(Profile("KR", ["peanut"]), ocr_info(["원재료명: 설탕, 정제소금, 쌀가루, 옥수수전분", "대두 함유"], 0.2), [])
    assert v.level == Level.UNKNOWN


def test_truncated_statement_fragment_blocks_as_possible():
    assert truncated_fragments("유함유") == ["유"]
    v = judge(Profile("KR", ["milk"]), ocr_info(["원재료명: 정제수, 커피추출액, 설탕, 향료", "유함유"]), [])
    assert v.level == Level.BLOCK


def test_missing_statement_never_safe_from_photo_alone():
    v = judge(Profile("KR", ["peanut"]), ocr_info(["원재료명: 설탕, 정제소금, 쌀가루, 옥수수전분"]), [])
    assert v.level == Level.CAUTION


def test_official_db_combined_and_mismatch():
    off = LabelInfo(source=SOURCE_OFF, found=True, ingredients_text="sugar, wheat flour, milk powder",
                    allergen_tags=["milk", "gluten"], nutrients=Nutrients(sodium_mg=850, basis="100g"))
    # 사진에 없고 DB에만 있어도 ⛔ (하나라도 있으면 해당)
    photo = ocr_info(["원재료명: 설탕, 쌀가루, 정제소금, 옥수수전분", "대두 함유"])
    v = judge(Profile("KR", ["milk"]), photo, [off])
    assert v.level == Level.BLOCK
    assert v.comparison["compared"] and v.comparison["differs"]


def test_api_only_no_photo():
    off = LabelInfo(source=SOURCE_OFF, found=True, ingredients_text="rice, salt", allergen_tags=[])
    assert judge(Profile("US", ["peanut"]), None, [off]).level == Level.SAFE
    assert judge(Profile("US", ["peanut"]), None, []).level == Level.UNKNOWN


def test_us_contains_statement():
    lines = ["INGREDIENTS: ENRICHED FLOUR (WHEAT FLOUR, NIACIN), SUGAR, SOYBEAN OIL, SALT",
             "CONTAINS: WHEAT, SOY.", "MAY CONTAIN PEANUTS."]
    info = build_ocr_label(lines, RuleClassifier().predict(lines), 0.95, "US")
    assert judge(Profile("US", ["wheat"]), info, []).level == Level.BLOCK
    v = judge(Profile("US", ["peanut"]), info, [])
    assert v.level == Level.CAUTION and v.cross_warnings


# ---------------- 바코드·국가 규칙

def test_barcode():
    assert clean_code("8 801045 383767") == "8801045383767"
    assert gtin_valid("8801045383767")
    assert not gtin_valid("8801045383768")
    assert "0012345678905" in variants("012345678905")
    assert clean_code(4901330651688.0) == "4901330651688"


def test_country_rules():
    kr, us = get_rule("KR"), get_rule("US")
    assert len(us.allergens) == 9 and "sesame" in us.allergens
    assert {"sesame", "perilla", "almond", "cashew"} <= set(kr.allergens)
    assert kr.sodium_daily_mg == 2000 and us.sodium_daily_mg == 2300


# ---------------- 식약처

def _mfds_db(tmp_path, monkeypatch):
    from core import api
    from tools.import_mfds_barcodes import convert

    head = "PRDLST_REPORT_NO,PRMS_DT,END_DT,PRDLST_NM,POG_DAYCNT,PRDLST_DCNM,BSSH_NM,INDUTY_NM,SITE_ADDR,CLSBIZ_DT,BAR_CD\n"
    (tmp_path / "a.csv").write_text(head + "1,20200101,,판매중 과자,,과자,가나,,,,8801045383767\n"
                                    "2,20240101,20250101,단종 과자,,과자,가나,,,,8801045383767\n", encoding="utf-8")
    assert convert(tmp_path / "a.csv", tmp_path / "a.sqlite") == 1
    monkeypatch.setattr(api, "MFDS_DB", tmp_path / "a.sqlite")
    monkeypatch.setattr(api, "_mfds_not_applied", set())
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    return api


class _Resp:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_mfds_local_only_never_safe(tmp_path, monkeypatch):
    api = _mfds_db(tmp_path, monkeypatch)
    info = api.fetch_mfds("8801045383767")
    assert info.found and info.product_name == "판매중 과자" and not info.has_ingredients()
    assert judge(Profile("KR", ["milk"]), None, [info]).level == Level.UNKNOWN  # 제품명만으로 ✅를 내지 않는다


def test_mfds_c002_and_not_applied(tmp_path, monkeypatch):
    api = _mfds_db(tmp_path, monkeypatch)
    calls = []

    def get(url, **kw):
        calls.append(url)
        return _Resp({"C002": {"RESULT": {"CODE": "INFO-110"}}})
    monkeypatch.setattr(api, "_get", get)
    for _ in range(2):
        info = api.fetch_mfds("8801045383767", "KEY")
        assert info.found and not info.error
    assert len(calls) == 1 and calls[0].startswith("https://")
    api._mfds_not_applied.clear()
    monkeypatch.setattr(api, "_get", lambda url, **kw: _Resp(
        {"C002": {"RESULT": {"CODE": "INFO-000"}, "row": [{"RAWMTRL_NM": "밀가루, 설탕, 탈지분유"}]}}))
    assert judge(Profile("KR", ["milk"]), None, [api.fetch_mfds("8801045383767", "KEY")]).level == Level.BLOCK


def test_mfds_error_hides_key(tmp_path, monkeypatch):
    import requests

    api = _mfds_db(tmp_path, monkeypatch)

    def get(url, **kw):
        raise requests.ConnectionError(url)
    monkeypatch.setattr(api, "_get", get)
    info = api.fetch_mfds("4901330651688", "SECRETKEY")
    assert info.error and "SECRETKEY" not in info.error


def test_mfds_ingredients_never_prove_safe():
    from core.models import SOURCE_MFDS

    # 실제 사례: 포카칩 어니언맛은 밀·우유·대두를 함유하지만 식약처 원재료에는 드러나지 않는다
    mfds = LabelInfo(source=SOURCE_MFDS, found=True, ingredients_text="감자, 양파맛씨즈닝, 식물성유지")
    assert judge(Profile("KR", ["milk"]), None, [mfds]).level == Level.UNKNOWN
    # 사진에서 알레르기 표시를 못 읽었다는 주의도 식약처 정보 때문에 사라지면 안 된다
    photo = LabelInfo(source="ocr", found=True, ingredients_text="감자, 설탕, 소금, 식용유", confidence=0.95)
    assert judge(Profile("KR", ["milk"]), photo, [mfds]).level == Level.CAUTION
    # 들어 있는 것이 보이면 그대로 ⛔
    mfds.ingredients_text = "밀가루, 유청단백분말"
    assert judge(Profile("KR", ["milk"]), None, [mfds]).level == Level.BLOCK
