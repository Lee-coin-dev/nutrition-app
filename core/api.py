"""식품 DB 조회. 바코드 번호만 보내고 건강 정보는 절대 보내지 않는다.

1단계: Open Food Facts (한국·미국, 키 불필요)
2단계: 식약처 유통바코드(I2570) → 품목제조보고 원재료(C002), USDA FoodData Central (키 필요)
"""
from __future__ import annotations

import threading
import time
from collections import deque

import requests

from .barcode import variants
from .models import SOURCE_MFDS, SOURCE_OFF, SOURCE_USDA, LabelInfo, Nutrients

APP_NAME = "Nutrition health info"
APP_VERSION = "1.0"
CONTACT = "leecoin0921@gmail.com"
USER_AGENT = f"NutritionHealthInfo/{APP_VERSION} ({CONTACT})"  # Open Food Facts 이용 조건
TIMEOUT = 8


class RateLimiter:
    """분당 호출 수 제한 (Open Food Facts 제품 조회 분당 100회)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.time()
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= self.per_minute:
                time.sleep(max(0.0, 60 - (now - self.calls[0])))
            self.calls.append(time.time())


_off_limit = RateLimiter(90)
_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


def _get(url: str, **kw) -> requests.Response:
    r = _session.get(url, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r


# ---------------- Open Food Facts ----------------

OFF_FIELDS = ",".join([
    "code", "product_name", "product_name_ko", "product_name_en", "brands",
    "ingredients_text", "ingredients_text_ko", "ingredients_text_en",
    "allergens_tags", "traces_tags", "allergens_from_ingredients",
    "nutriments", "serving_size", "countries_tags",
])


def _off_nutrients(p: dict) -> Nutrients:
    n = p.get("nutriments") or {}
    out = Nutrients(serving=p.get("serving_size") or "")
    for basis_key, label in (("_serving", f"1회 제공량({out.serving})" if out.serving else "1회 제공량"), ("_100g", "100g")):
        na = n.get(f"sodium{basis_key}")
        su = n.get(f"sugars{basis_key}")
        if na is not None or su is not None:
            if na is not None:
                # Open Food Facts는 _serving/_100g 값을 g 단위로 저장한다
                out.sodium_mg = round(float(na) * 1000, 1)
            if su is not None:
                out.sugar_g = round(float(su), 2)
            out.basis = label
            break
    return out


def _tag_text(tags: list[str]) -> list[str]:
    """'en:milk' → 'milk', 'ko:우유' → '우유'."""
    return [t.split(":", 1)[-1].replace("-", " ") for t in tags or []]


def fetch_off(barcode: str, country: str = "KR") -> LabelInfo:
    info = LabelInfo(source=SOURCE_OFF)
    for code in variants(barcode):
        try:
            _off_limit.wait()
            r = _get(f"https://world.openfoodfacts.org/api/v2/product/{code}.json", params={"fields": OFF_FIELDS})
            data = r.json()
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                continue
            info.error = f"Open Food Facts 오류: {e}"
            return info
        except Exception as e:
            info.error = f"Open Food Facts 연결 실패: {e}"
            return info
        if data.get("status") != 1:
            continue
        p = data.get("product") or {}
        lang = "ko" if country == "KR" else "en"
        info.found = True
        info.product_name = p.get(f"product_name_{lang}") or p.get("product_name") or ""
        info.ingredients_text = (p.get(f"ingredients_text_{lang}") or p.get("ingredients_text") or "").strip()
        info.allergen_tags = _tag_text(p.get("allergens_tags"))
        info.cross_texts = [f"may contain (Open Food Facts traces): {t}" for t in _tag_text(p.get("traces_tags"))]
        info.nutrients = _off_nutrients(p)
        info.url = f"https://world.openfoodfacts.org/product/{code}"
        return info
    return info


# ---------------- USDA FoodData Central ----------------

def fetch_usda(barcode: str, api_key: str) -> LabelInfo:
    info = LabelInfo(source=SOURCE_USDA)
    if not api_key:
        info.error = "USDA API 키 없음"
        return info
    wanted = {v.lstrip("0") for v in variants(barcode)}
    try:
        r = _get("https://api.nal.usda.gov/fdc/v1/foods/search",
                 params={"api_key": api_key, "query": barcode, "dataType": "Branded", "pageSize": 10})
        foods = r.json().get("foods", [])
    except Exception as e:
        info.error = f"USDA 연결 실패: {e}"
        return info
    food = next((f for f in foods if str(f.get("gtinUpc", "")).lstrip("0") in wanted), None)
    if not food:
        return info
    info.found = True
    info.product_name = food.get("description", "")
    info.ingredients_text = food.get("ingredients", "") or ""
    info.url = f"https://fdc.nal.usda.gov/food-details/{food.get('fdcId')}/nutrients"
    # 1회 제공량 기준 값(labelNutrients)은 상세 조회에만 있다
    try:
        d = _get(f"https://api.nal.usda.gov/fdc/v1/food/{food['fdcId']}", params={"api_key": api_key}).json()
        ln = d.get("labelNutrients") or {}
        serving = f"{d.get('servingSize', '')}{d.get('servingSizeUnit', '')}".strip()
        n = Nutrients(serving=serving, basis=f"1회 제공량({serving})" if serving else "1회 제공량")
        if "sodium" in ln:
            n.sodium_mg = float(ln["sodium"]["value"])
        if "sugars" in ln:
            n.sugar_g = float(ln["sugars"]["value"])
        if n.has_any():
            info.nutrients = n
    except Exception:
        pass
    if not info.nutrients.has_any():  # 검색 결과의 100g 기준 값
        n = Nutrients(basis="100g")
        for fn in food.get("foodNutrients", []):
            name = (fn.get("nutrientName") or "").lower()
            if name.startswith("sodium"):
                n.sodium_mg = float(fn.get("value", 0))
            elif name.startswith("sugars, total") or name == "total sugars":
                n.sugar_g = float(fn.get("value", 0))
        info.nutrients = n
    return info


# ---------------- 식약처 (식품안전나라 OpenAPI) ----------------

MFDS_BASE = "http://openapi.foodsafetykorea.go.kr/api"


def _mfds_rows(api_key: str, service: str, query: str) -> list[dict]:
    r = _get(f"{MFDS_BASE}/{api_key}/{service}/json/1/5/{query}")
    body = r.json().get(service, {})
    code = (body.get("RESULT") or {}).get("CODE", "")
    if code and code not in ("INFO-000", "INFO-200"):
        raise RuntimeError(f"{code} {(body.get('RESULT') or {}).get('MSG', '')}")
    return body.get("row") or []


def fetch_mfds(barcode: str, api_key: str) -> LabelInfo:
    """유통바코드(I2570)로 품목보고번호를 찾고, 품목제조보고(C002)에서 원재료를 가져온다."""
    info = LabelInfo(source=SOURCE_MFDS)
    if not api_key:
        info.error = "식약처 API 키 없음"
        return info
    try:
        rows = []
        for code in variants(barcode):
            rows = _mfds_rows(api_key, "I2570", f"BRCD_NO={code}")
            if rows:
                break
        if not rows:
            return info
        row = rows[0]
        info.product_name = row.get("PRDT_NM", "")
        report_no = row.get("PRDLST_REPORT_NO", "")
        info.found = True
        if report_no:
            c = _mfds_rows(api_key, "C002", f"PRDLST_REPORT_NO={report_no}")
            if c:
                info.ingredients_text = c[0].get("RAWMTRL_NM", "") or ""
                info.product_name = info.product_name or c[0].get("PRDLST_NM", "")
    except Exception as e:
        info.error = f"식약처 조회 실패: {e}"
    return info


def lookup_all(barcode: str, country: str, mfds_key: str = "", usda_key: str = "") -> list[LabelInfo]:
    """국가에 맞는 API를 차례로 조회한다. 여러 곳에서 찾으면 모두 돌려준다."""
    results = [fetch_off(barcode, country)]
    if country == "KR" and mfds_key:
        results.append(fetch_mfds(barcode, mfds_key))
    if country == "US" and usda_key:
        results.append(fetch_usda(barcode, usda_key))
    return results
