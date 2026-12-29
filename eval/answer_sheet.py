"""정답표(data/source/Answer_Sheet.xlsx) 읽기.

원본 파일 이름은 Answer_Sheet.csv지만 실제 형식은 엑셀(.xlsx)이다.
photo 열은 ="00"&ROW(A1)&".jpg" 같은 수식이라 행 번호로 사진 번호를 만든다.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.barcode import clean_code  # noqa: E402
from core.matcher import find_allergens  # noqa: E402

SHEET = ROOT / "data" / "source" / "Answer_Sheet.xlsx"
PHOTOS = ROOT.parent / "Photos"

# 정답표 알레르기 칸의 오타 → 바른 이름
TYPO = {"게란": "계란", "꼐란": "계란", "소고기": "쇠고기"}


@dataclass
class Row:
    number: int
    country: str
    barcode: str
    product: str
    ingredients: str
    allergens_raw: str
    allergens: set[str] | None  # None이면 정답을 알 수 없음 (원재료·알레르기 칸이 모두 비어 있음)
    possible: set[str] = field(default_factory=set)  # '(maybe)'로 적힌 것
    sodium_mg: float | None = None
    sugar_g: float | None = None
    sugar_lt: bool = False  # '<1' 같은 값
    cross: str = ""
    notes: str = ""


def _num(v) -> tuple[float | None, bool]:
    """140, '190*13'(1회 제공량 × 제공 횟수), '<1' 같은 값을 1회 표시값으로."""
    if v is None or v == "":
        return None, False
    if isinstance(v, (int, float)):
        return float(v), False
    s = str(v).strip()
    lt = s.startswith("<")
    m = re.search(r"\d+(?:\.\d+)?", s)
    return (float(m.group(0)) if m else None), lt


def parse_allergens(text: str) -> tuple[set[str], set[str]]:
    if not text or not str(text).strip():
        return set(), set()
    t = str(text)
    for a, b in TYPO.items():
        t = t.replace(a, b)
    sure, maybe = set(), set()
    for part in re.split(r"[,\s]+(?![^(]*\))", t):
        if not part.strip():
            continue
        ids = {m.allergen for m in find_allergens(part.replace("(maybe)", "")) if m.certainty == "definite"}
        (maybe if "maybe" in part.lower() else sure).update(ids)
    if "(maybe)" in t:  # 'soy (maybe)'처럼 띄어 쓴 경우
        for m in re.finditer(r"(\w+)\s*\(maybe\)", t, re.I):
            ids = {x.allergen for x in find_allergens(m.group(1))}
            sure -= ids
            maybe |= ids
    return sure, maybe


def load_answer_sheet(path: Path = SHEET) -> list[Row]:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=False)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h).strip() if h else "" for h in rows[0]]
    idx = {h: i for i, h in enumerate(head) if h}
    out = []
    for n, r in enumerate(rows[1:], start=1):
        if not any(c not in (None, "") for c in r[:10]):
            continue
        g = lambda k: r[idx[k]] if k in idx and idx[k] < len(r) else None  # noqa: E731
        ing = str(g("ingredients") or "").strip()
        if re.search(r"saturated fat|trans fat|cholest", ing, re.I) and not re.search(r"ingredient", ing, re.I):
            ing = ""  # 미국 행 일부는 원재료 대신 영양성분 이름이 적혀 있어 원재료 정답이 없는 것으로 본다
        alg_raw = str(g("allergens") or "").strip()
        sure, maybe = parse_allergens(alg_raw)
        known = bool(alg_raw) or bool(ing)
        na, _ = _num(g("sodium_mg"))
        su, lt = _num(g("sugar_g"))
        out.append(Row(
            number=n, country=str(g("country") or "KR").strip(), barcode=clean_code(g("barcode")),
            product=str(g("product") or "").strip(), ingredients=ing, allergens_raw=alg_raw,
            allergens=sure if known else None, possible=maybe, sodium_mg=na, sugar_g=su, sugar_lt=lt,
            cross=str(g("cross_contamination") or "").strip(), notes=str(g("notes") or "").strip(),
        ))
    return out


def photo_candidates(number: int, photos: Path = PHOTOS) -> list[Path]:
    """번호가 같은 사진들 (확장자가 제각각이고 '059(1).JPG' 같은 사본이 있다)."""
    stem = f"{number:03d}"
    return sorted(p for p in photos.iterdir() if p.is_file() and re.match(rf"^{stem}(\(\d+\))?\.", p.name))


if __name__ == "__main__":
    rows = load_answer_sheet()
    print(f"{len(rows)}행, 정답 알레르기 있음 {sum(r.allergens is not None for r in rows)}행")
    for r in rows[:8]:
        print(r.number, r.country, r.barcode, r.product, sorted(r.allergens or []), r.possible, r.sodium_mg, r.sugar_g,
              [p.name for p in photo_candidates(r.number)])
