"""정답표와 사진으로 앱을 평가한다.

  python eval/evaluate.py                 # 사진 인식 + Open Food Facts
  python eval/evaluate.py --no-api        # 사진 인식만
  python eval/evaluate.py --engine easyocr --limit 10

평가 방법
- 사진마다, 그 나라 알레르기 표시 대상 하나하나에 대해 '그 성분 하나만 알레르기가 있는 사용자'를 만들어 판정한다.
- 정답: 정답표 allergens 칸에 그 성분이 있으면 '⛔ 먹으면 안 됨'이 맞다.
- 위험한 오판: 정답이 ⛔인데 '✅ 먹어도 됨'으로 판정한 경우 (가장 먼저 본다).
결과: eval/results/summary.md, per_photo.csv, per_case.csv
"""
from __future__ import annotations

import argparse
import json
import tomllib
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from core.api import fetch_mfds, fetch_off  # noqa: E402
from core.barcode import gtin_valid  # noqa: E402
from core.classifier import load_classifier  # noqa: E402
from core.extract import build_ocr_label, ingredient_tokens  # noqa: E402
from core.judge import judge  # noqa: E402
from core.models import LabelInfo, Level, Nutrients, Profile  # noqa: E402
from core.ocr import load_image  # noqa: E402
from core.pipeline import extract_from_image  # noqa: E402
from core.rules import allergen_defs, allergen_name, expand_allergens, get_rule  # noqa: E402
from eval.answer_sheet import PHOTOS, load_answer_sheet, photo_candidates  # noqa: E402

CACHE = ROOT / "eval" / "cache"
OUT = ROOT / "eval" / "results"


def extract_cached(photo: Path, country: str, engine: str, refresh: bool) -> dict:
    """OCR 결과를 캐시한다 (분류는 매번 새로 해서 분류기를 바꿔도 다시 OCR할 필요가 없다)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"ocr_{engine}_{country}_{photo.name}.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text(encoding="utf-8"))
    t = time.time()
    img = load_image(photo.read_bytes())
    ex = extract_from_image(img, country, engine=engine)
    d = {"segments": ex.segments, "confs": ex.confidences, "mean_conf": ex.ocr.mean_confidence,
         "engine": ex.ocr.engine, "barcodes": ex.barcodes, "seconds": round(time.time() - t, 1), "error": ex.ocr.error}
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return d


def off_cached(code: str, country: str) -> LabelInfo:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"off_{code}.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        d["nutrients"] = Nutrients(**d["nutrients"])
        return LabelInfo(**d)
    info = fetch_off(code, country)
    if not info.error:
        d = dict(info.__dict__)
        d["nutrients"] = dict(info.nutrients.__dict__)
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return info


def mfds_key() -> str:
    try:
        return tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text(encoding="utf-8")).get("MFDS_API_KEY", "")
    except OSError:
        return ""


def mfds_cached(code: str) -> LabelInfo:
    """식약처 원재료(C002)까지. 키가 없으면 내려받은 DB의 제품명만 쓴다."""
    f = CACHE / f"mfds_{code}.json"
    if f.exists():
        return LabelInfo(**json.loads(f.read_text(encoding="utf-8")))
    key = mfds_key()
    info = fetch_mfds(code, key)
    if key and not info.error:
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in info.__dict__.items() if k != "nutrients"}, ensure_ascii=False), encoding="utf-8")
    return info


def close(pred: float | None, truth: float | None, rel: float, abs_tol: float) -> bool | None:
    if truth is None:
        return None
    if pred is None:
        return False
    return abs(pred - truth) <= max(rel * truth, abs_tol)


def truth_block(aid: str, truth: set[str]) -> bool:
    """사용자가 aid에 알레르기가 있을 때 정답이 ⛔인지 (상위 분류 포함: fish를 고르면 mackerel도 해당)."""
    return bool(expand_allergens([aid]) & truth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=str(PHOTOS))
    ap.add_argument("--engine", default="paddle")
    ap.add_argument("--no-api", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--classifier", choices=["rule", "ml"], default="rule",
                    help="줄 분류기: rule(규칙 기반) / ml(ml/line_classifier.joblib)")
    ap.add_argument("--refresh", action="store_true", help="OCR 캐시를 무시하고 다시 읽기")
    args = ap.parse_args()

    rows = load_answer_sheet()
    if args.limit:
        rows = rows[: args.limit]
    clf = load_classifier(prefer_ml=args.classifier == "ml")
    photo_rows, cases = [], []
    for r in rows:
        cands = photo_candidates(r.number, Path(args.photos))
        if not cands:
            print(f"[{r.number:03d}] 사진 없음")
            continue
        picked, ex = None, None
        for c in cands:  # 번호가 같은 사진이 여러 장이면 바코드가 정답표와 맞는 사진을 쓴다
            e = extract_cached(c, r.country, args.engine, args.refresh)
            if picked is None or (r.barcode and r.barcode in e["barcodes"]):
                picked, ex = c, e
        labels = clf.predict(ex["segments"])
        ocr = build_ocr_label(ex["segments"], labels, ex["mean_conf"], r.country) if ex["segments"] else None

        code = ex["barcodes"][0] if ex["barcodes"] else (r.barcode if gtin_valid(r.barcode) else "")
        officials = [] if args.no_api or not code else [off_cached(code, r.country)]
        if officials and r.country == "KR":
            officials.append(mfds_cached(code))
        off = officials[0] if officials else None

        na_src = ocr.nutrients if ocr else Nutrients()
        overlap = None
        if ocr and r.ingredients:
            a, b = ingredient_tokens(ocr.ingredients_text), ingredient_tokens(r.ingredients.replace(" ", ", "))
            overlap = round(len(a & b) / len(b), 2) if b else None
        photo_rows.append({
            "번호": r.number, "사진": picked.name, "국가": r.country, "제품": r.product,
            "OCR신뢰도": round(ex["mean_conf"], 2), "OCR초": ex["seconds"],
            "정답바코드": r.barcode, "인식바코드": ";".join(ex["barcodes"]),
            "바코드일치": (r.barcode in ex["barcodes"]) if gtin_valid(r.barcode) else None,
            "DB조회": None if off is None else off.found, "DB원재료있음": None if off is None else off.has_ingredients(),
            "정답나트륨": r.sodium_mg, "인식나트륨": na_src.sodium_mg,
            "나트륨일치": close(na_src.sodium_mg, r.sodium_mg, 0.1, 5),
            "정답당류": r.sugar_g, "인식당류": na_src.sugar_g,
            "당류일치": (na_src.sugar_g is not None and na_src.sugar_g < 1) if r.sugar_lt else close(na_src.sugar_g, r.sugar_g, 0.1, 1),
            "원재료재현율": overlap,
            "인식원재료": ocr.ingredients_text[:200] if ocr else "", "인식알레르기표시": ocr.allergen_text if ocr else "",
        })

        if r.allergens is None:
            continue  # 정답을 알 수 없는 행
        for aid in get_rule(r.country).allergens:
            if aid in r.possible:
                continue
            v = judge(Profile(country=r.country, allergens=[aid]), ocr, officials)
            tb = truth_block(aid, r.allergens)
            cases.append({"번호": r.number, "제품": r.product, "국가": r.country, "알레르기": allergen_name(aid),
                          "정답": "⛔" if tb else "not⛔", "판정": v.level.emoji, "판정단계": v.level.name,
                          "위험한오판": tb and v.level == Level.SAFE,
                          "근거": " | ".join(x.message for x in v.reasons)[:300]})
        print(f"[{r.number:03d}] {picked.name:12} conf={ex['mean_conf']:.2f} barcode={code or '-'} "
              f"DB={'O' if off and off.found else '-'} 나트륨 {na_src.sodium_mg}/{r.sodium_mg}")

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.engine}_{args.classifier}{'_noapi' if args.no_api else ''}"
    pp = pd.DataFrame(photo_rows)
    cs = pd.DataFrame(cases)
    pp.to_csv(OUT / f"per_photo_{tag}.csv", index=False, encoding="utf-8-sig")
    cs.to_csv(OUT / f"per_case_{tag}.csv", index=False, encoding="utf-8-sig")
    write_summary(pp, cs, tag, clf.name, args)


def pct(s: pd.Series) -> str:
    s = s.dropna()
    return f"{s.mean():.0%} ({int(s.sum())}/{len(s)})" if len(s) else "—"


def write_summary(pp: pd.DataFrame, cs: pd.DataFrame, tag: str, clf_name: str, args) -> None:
    L = [f"# 평가 결과 ({tag})", "",
         f"- OCR 엔진: {args.engine} · 줄 분류: {clf_name} · 식품 DB: {'사용 안 함' if args.no_api else 'Open Food Facts + 식약처 (C005·C002)'}",
         f"- 사진 {len(pp)}장 · 판정 사례 {len(cs)}건 (사진 × 그 나라 알레르기 표시 대상, 정답이 있는 행만)", ""]
    if len(cs):
        danger = cs[cs["위험한오판"]]
        tb = cs[cs["정답"] == "⛔"]
        nb = cs[cs["정답"] != "⛔"]
        L += ["## 1. 안전성: 위험한 오판", "",
              f"**{len(danger)}건** (정답이 ⛔인데 ✅ 먹어도 됨으로 판정)", ""]
        if len(danger):
            L += ["| 번호 | 제품 | 알레르기 | 판정 근거 |", "|---|---|---|---|"]
            L += [f"| {d.번호} | {d.제품} | {d.알레르기} | {d.근거[:120]} |" for d in danger.itertuples()]
            L.append("")
        L += ["## 2. 판정 정확도", "",
              f"- 정답이 ⛔인 {len(tb)}건 중 ⛔로 판정: {pct(tb['판정단계'] == 'BLOCK')}",
              f"- 정답이 ⛔가 아닌 {len(nb)}건 중 ⛔가 아닌 판정: {pct(nb['판정단계'] != 'BLOCK')}",
              f"- 전체 (⛔ 여부 일치): {pct((cs['정답'] == '⛔') == (cs['판정단계'] == 'BLOCK'))}", "",
              "| 정답 \\ 판정 | ⛔ | ❓ | ⚠️ | ✅ |", "|---|---|---|---|---|"]
        for name, part in (("⛔", tb), ("not⛔", nb)):
            c = Counter(part["판정"])
            L.append(f"| {name} | {c.get('⛔', 0)} | {c.get('❓', 0)} | {c.get('⚠️', 0)} | {c.get('✅', 0)} |")
        L.append("")
        for country in sorted(cs["국가"].unique()):
            part = cs[cs["국가"] == country]
            L.append(f"- {country}: ⛔ 여부 일치 {pct((part['정답'] == '⛔') == (part['판정단계'] == 'BLOCK'))}, "
                     f"위험한 오판 {int(part['위험한오판'].sum())}건")
        L.append("")
        fn = tb[tb["판정단계"] != "BLOCK"]
        if len(fn):
            L += ["### 정답 ⛔를 ⛔로 못 잡은 경우 (상위 15건)", "", "| 번호 | 제품 | 알레르기 | 판정 | 근거 |", "|---|---|---|---|---|"]
            L += [f"| {d.번호} | {d.제품} | {d.알레르기} | {d.판정} | {d.근거[:100]} |" for d in fn.head(15).itertuples()]
            L.append("")
        fp = nb[nb["판정단계"] == "BLOCK"]
        if len(fp):
            L += ["### 정답이 아닌데 ⛔로 판정한 경우 (상위 15건)", "", "| 번호 | 제품 | 알레르기 | 근거 |", "|---|---|---|---|"]
            L += [f"| {d.번호} | {d.제품} | {d.알레르기} | {d.근거[:100]} |" for d in fp.head(15).itertuples()]
            L.append("")
    L += ["## 3. 추출 정확도 (사진 인식)", "",
          f"- 평균 OCR 신뢰도: {pp['OCR신뢰도'].mean():.2f} · 사진당 평균 {pp['OCR초'].mean():.1f}초 (캐시 이전 첫 실행 기준)",
          f"- 바코드 인식 (정답 바코드가 온전한 사진): {pct(pp['바코드일치'])}",
          f"- 나트륨 수치 일치 (±10% 또는 ±5mg): {pct(pp['나트륨일치'])}",
          f"- 당류 수치 일치 (±10% 또는 ±1g): {pct(pp['당류일치'])}",
          f"- 원재료 재현율 (정답 원재료 중 인식된 비율, 평균): {pp['원재료재현율'].dropna().mean():.0%}" if pp["원재료재현율"].notna().any() else "- 원재료 재현율: —",
          ""]
    for country in sorted(pp["국가"].unique()):
        part = pp[pp["국가"] == country]
        L.append(f"- {country}: 나트륨 {pct(part['나트륨일치'])}, 당류 {pct(part['당류일치'])}, 바코드 {pct(part['바코드일치'])}")
    if not args.no_api:
        L += ["", "## 4. 식품 DB 조회율 (Open Food Facts)", ""]
        for country in sorted(pp["국가"].unique()):
            part = pp[pp["국가"] == country]
            L.append(f"- {country}: 바코드가 있는 사진 중 제품 찾음 {pct(part['DB조회'])}, 원재료까지 있음 {pct(part['DB원재료있음'])}")
    L.append("")
    (OUT / f"summary_{tag}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
