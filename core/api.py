"""식품 DB 조회. 바코드 번호만 보내고 건강 정보는 절대 보내지 않는다.

1단계: Open Food Facts (한국·미국, 키 불필요)
2단계: 식약처 바코드연계제품정보(내려받은 DB, 없으면 C005) → 품목제조보고 원재료(C002), USDA FoodData Central
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import requests

from .barcode import clean_code, variants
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
        info.error = f"USDA 연결 실패 ({type(e).__name__})"  # e에는 API 키가 든 주소가 있다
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


# ---------------- 식약처 (내려받은 바코드 DB + 식품안전나라 OpenAPI) ----------------

MFDS_BASE = "https://openapi.foodsafetykorea.go.kr/api"
MFDS_DB = Path(__file__).resolve().parent.parent / "data" / "mfds_barcodes.sqlite"
_mfds_lock = threading.Lock()  # 인증키 하나로 동시에 접속하면 INFO-500이 난다
_mfds_not_applied: set[str] = set()  # 활용신청이 안 된 서비스 (INFO-110) — 다시 부르지 않는다


class MFDSError(RuntimeError):
    """사용자에게 보여도 되는 식약처 오류 (인증키가 든 주소를 담지 않는다)."""


def _mfds_rows(api_key: str, service: str, query: str) -> list[dict]:
    if service in _mfds_not_applied:
        return []
    with _mfds_lock:
        for attempt in range(3):
            try:
                body = _get(f"{MFDS_BASE}/{api_key}/{service}/json/1/20/{query}").json().get(service, {})
            except (requests.RequestException, ValueError) as e:
                raise MFDSError(f"연결 실패 ({type(e).__name__})") from None
            result = body.get("RESULT") or {}
            code = result.get("CODE", "")
            if code != "INFO-500" or attempt == 2:
                break
            time.sleep(1)
    if code == "INFO-110":
        _mfds_not_applied.add(service)
        return []
    if code and code not in ("INFO-000", "INFO-200"):
        raise MFDSError(f"{code} {result.get('MSG', '')}")
    return body.get("row") or []


def mfds_local(barcode: str) -> dict | None:
    """내려받은 식약처 바코드 DB에서 찾는다. 파일이 없으면 None."""
    code = clean_code(barcode)
    if not code or len(code) > 14 or not MFDS_DB.exists():
        return None
    with closing(sqlite3.connect(f"{MFDS_DB.as_uri()}?mode=ro", uri=True)) as con:
        r = con.execute("SELECT name, maker, category, report_no FROM product WHERE barcode = ?", (int(code),)).fetchone()
    return dict(zip(("name", "maker", "category", "report_no"), r)) if r else None


def _mfds_remote(barcode: str, api_key: str) -> dict | None:
    """바코드연계제품정보(C005). 생산·영업 중인 것, 그다음 최근에 보고된 것을 고른다."""
    for code in variants(barcode):
        rows = _mfds_rows(api_key, "C005", f"BAR_CD={code}")
        if rows:
            r = max(rows, key=lambda x: (not x.get("END_DT") and not x.get("CLSBIZ_DT"), x.get("PRMS_DT") or ""))
            return {"name": r.get("PRDLST_NM", ""), "maker": r.get("BSSH_NM", ""),
                    "category": r.get("PRDLST_DCNM", ""), "report_no": r.get("PRDLST_REPORT_NO", "")}
    return None


def fetch_mfds(barcode: str, api_key: str = "") -> LabelInfo:
    """제품명·제조사는 내려받은 DB(없으면 C005), 원재료는 품목제조보고(C002)에서 가져온다.
    C005에는 원재료·알레르기 정보가 없으므로, C002를 못 쓰면 제품 확인용으로만 쓰인다."""
    info = LabelInfo(source=SOURCE_MFDS)
    try:
        p = mfds_local(barcode) or (_mfds_remote(barcode, api_key) if api_key else None)
        if not p:
            return info
        info.found = True
        info.product_name, info.maker, info.category = p["name"], p["maker"], p["category"]
        if api_key and p["report_no"]:
            c = _mfds_rows(api_key, "C002", f"PRDLST_REPORT_NO={p['report_no']}")
            if c:
                info.ingredients_text = c[0].get("RAWMTRL_NM", "") or ""
    except MFDSError as e:
        info.error = f"식약처 조회 실패: {e}"
    return info


def lookup_all(barcode: str, country: str, mfds_key: str = "", usda_key: str = "") -> list[LabelInfo]:
    """국가에 맞는 API를 차례로 조회한다. 여러 곳에서 찾으면 모두 돌려준다."""
    results = [fetch_off(barcode, country)]
    if country == "KR":  # 내려받은 DB는 키 없이도 쓴다
        results.append(fetch_mfds(barcode, mfds_key))
    if country == "US" and usda_key:
        results.append(fetch_usda(barcode, usda_key))
    return results
