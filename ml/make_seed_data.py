"""줄 분류 학습용 '씨앗(seed)' 데이터를 만든다 → data/line_labels_seed.csv

진짜 학습 데이터는 사진을 OCR로 읽은 줄에 사람이 라벨을 붙인 것이다 (ml/export_ocr_lines.py).
그 전까지 모델이 동작하도록, 정답표(Answer_Sheet)의 실제 원재료 문장과 라벨 문구 패턴으로
줄을 만들고 OCR처럼 글자를 일부 망가뜨린다. source 열에 'seed'라고 표시해 실제 데이터와 구분한다.

사용법:  python ml/make_seed_data.py
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.answer_sheet import load_answer_sheet  # noqa: E402

OUT = ROOT / "data" / "line_labels_seed.csv"
rng = random.Random(42)

KO_NUTRI = ["나트륨", "탄수화물", "당류", "지방", "트랜스지방", "포화지방", "콜레스테롤", "단백질", "칼슘", "식이섬유"]
EN_NUTRI = ["Sodium", "Total Carbohydrate", "Total Sugars", "Total Fat", "Trans Fat", "Saturated Fat",
            "Cholesterol", "Protein", "Calcium", "Dietary Fiber", "Potassium", "Iron", "Vitamin D"]
KO_ALG = ["우유", "대두", "밀", "계란", "땅콩", "토마토", "돼지고기", "쇠고기", "닭고기", "새우", "오징어",
          "게", "고등어", "조개류(굴, 홍합 포함)", "호두", "잣", "복숭아", "메밀", "아황산류", "알류"]
EN_ALG = ["milk", "soy", "wheat", "egg", "peanuts", "tree nuts (almond)", "sesame", "fish (anchovy)", "shrimp"]
KO_OTHER = [
    "제조원: {c}(주) 경기도 안양시 동안구 흥안대로 {n}", "판매원: {c} 주식회사 서울특별시 강남구 테헤란로 {n}",
    "소비기한: 측면 표기일까지", "유통기한 2027.03.31 까지", "보관방법: 직사광선을 피해 서늘하고 건조한 곳에 보관",
    "품목보고번호 {n}{n}{n}", "포장재질: 폴리프로필렌(내면)", "부정·불량식품 신고는 국번없이 1399",
    "소비자상담실 080-{n}-{n}", "반품 및 교환: 구입처 및 본사", "본 제품은 공정거래위원회 고시 소비자분쟁해결기준에 의거 교환 또는 보상받을 수 있습니다",
    "개봉 후 빨리 드시기 바랍니다", "전자레인지 조리 시 용기를 열고", "HACCP 안전관리인증", "식품유형: 과자",
    "내용량 {n}g", "{c} 맛있게 먹는 법", "분리배출 비닐류 OTHER", "{n}{n}.{n} 까지 0404 B081",
]
EN_OTHER = [
    "Distributed by {c} Foods, Inc. Minneapolis, MN {n}", "Best by: see top of package", "Keep refrigerated",
    "Store in a cool, dry place", "Questions? Call 1-800-{n}-{n}", "Net Wt {n} oz ({n}g)", "Product of USA",
    "www.{c}.com", "Made with love since 19{n}", "Recycle this box", "Visit us at {c}.com",
]
KO_CROSS = [
    "이 제품은 {a}를 사용한 제품과 같은 제조시설에서 제조하고 있습니다",
    "본 제품은 {a}을(를) 사용한 제품과 같은 제조시설에서 제조",
    "{a}를 사용한 제품과 같은 시설에서 제조하고 있습니다",
    "같은 제조시설에서 {a}을 사용한 제품을 제조하고 있습니다",
]
EN_CROSS = [
    "May contain {a}.", "Processed in a facility that also processes {a}.",
    "Manufactured on shared equipment with {a}.", "Made in a facility that also handles {a}.",
]
EN_ING = [
    "INGREDIENTS: WHOLE GRAIN OATS, CORN STARCH, SUGAR, SALT, TRIPOTASSIUM PHOSPHATE, VITAMIN E",
    "Ingredients: Enriched flour (wheat flour, niacin, reduced iron, thiamine mononitrate), sugar, soybean oil",
    "water, beef, salt, enriched semolina, egg whites, niacin, ferrous sulfate, thiamin mononitrate",
    "Ingredients: Milk chocolate (sugar, cocoa butter, chocolate, skim milk, milkfat, lactose, soy lecithin)",
    "peanuts, sugar, palm oil, salt, molasses, mono and diglycerides",
    "high fructose corn syrup, modified corn starch, natural and artificial flavors, red 40",
    "Ingredients: rice, whole wheat, sugar, salt, malt flavor, BHT added for freshness",
]


def ocr_noise(s: str, p: float = 0.06) -> str:
    """OCR처럼 글자를 일부 빼거나 바꾼다."""
    out = []
    for ch in s:
        r = rng.random()
        if r < p / 3:
            continue
        if r < p / 2 and ch.isdigit():
            ch = rng.choice("0O1l9")
        elif r < p and ch.strip():
            ch = ch + rng.choice(["", " ", ".", "'"])
        out.append(ch)
    return "".join(out)


def chunks(text: str, lo: int = 18, hi: int = 45) -> list[str]:
    words = re.split(r"(?<=[,\s])", text)
    lines, cur = [], ""
    target = rng.randint(lo, hi)
    for w in words:
        cur += w
        if len(cur) >= target:
            lines.append(cur.strip(" ,"))
            cur, target = "", rng.randint(lo, hi)
    if cur.strip(" ,"):
        lines.append(cur.strip(" ,"))
    return lines


def fill(t: str) -> str:
    return (t.replace("{n}", str(rng.randint(1, 999)))
             .replace("{c}", rng.choice(["오뚜기", "농심", "해태", "롯데", "General Mills", "Kellogg", "Hershey"])))


def make() -> pd.DataFrame:
    rows: list[tuple[str, str]] = []
    sheet = load_answer_sheet()
    ko_ing = [r.ingredients for r in sheet if r.country == "KR" and r.ingredients and len(r.ingredients) > 20]
    for text in ko_ing:
        text = re.sub(r"\s+", ", ", text) if "," not in text else text
        first = True
        for line in chunks(text):
            rows.append(("원재료명: " + line if first and rng.random() < 0.6 else line, "ingredients"))
            first = False
    for text in EN_ING * 4:
        for line in chunks(text, 25, 60):
            rows.append((line, "ingredients"))
    for _ in range(90):
        a, b = rng.sample(KO_NUTRI, 2)
        rows.append((f"{a} {rng.randint(0, 999)}{rng.choice(['mg', 'g'])} {rng.randint(0, 99)}% "
                     f"{b} {rng.randint(0, 99)}g {rng.randint(0, 99)}%", "nutrition"))
    for t in ["영양정보 총 내용량 90g 415kcal", "1회 제공량 30g 총 3회 제공량(90g)", "1일 영양성분 기준치에 대한 비율(%)은 2,000kcal 기준",
              "100g당 520kcal", "영양정보 총 내용량 200mL 135kcal"] * 6:
        rows.append((t, "nutrition"))
    for _ in range(60):
        rows.append((f"{rng.choice(EN_NUTRI)} {rng.randint(0, 400)}{rng.choice(['mg', 'g', 'mcg'])} {rng.randint(0, 99)}%", "nutrition"))
    for t in ["Nutrition Facts", "Serving Size 3/4 cup (27g)", "Servings Per Container About 13", "Amount Per Serving",
              "Calories 90 Calories from Fat 25", "% Daily Value*", "Includes 10g Added Sugars"] * 5:
        rows.append((t, "nutrition"))
    for _ in range(70):
        a = ", ".join(rng.sample(KO_ALG, rng.randint(1, 5)))
        rows.append((rng.choice([f"{a} 함유", f"알레르기 유발물질: {a} 함유", f"{a} 함유 알레르기 유발물질 표시"]), "allergen"))
    for _ in range(35):
        a = ", ".join(rng.sample(EN_ALG, rng.randint(1, 4)))
        rows.append((rng.choice([f"CONTAINS: {a.upper()}", f"Contains {a}.", f"Allergens: {a}"]), "allergen"))
    for _ in range(70):
        a = ", ".join(rng.sample(KO_ALG, rng.randint(2, 7)))
        rows.append((fill(rng.choice(KO_CROSS)).replace("{a}", a), "cross_contamination"))
    for _ in range(35):
        a = ", ".join(rng.sample(EN_ALG, rng.randint(1, 4)))
        rows.append((rng.choice(EN_CROSS).replace("{a}", a), "cross_contamination"))
    for _ in range(110):
        rows.append((fill(rng.choice(KO_OTHER)), "other"))
    for _ in range(45):
        rows.append((fill(rng.choice(EN_OTHER)), "other"))

    noisy = [(ocr_noise(t), lab) for t, lab in rows]
    df = pd.DataFrame(rows + noisy, columns=["text", "label"])
    df["source"] = "seed"
    return df.drop_duplicates("text").sample(frac=1, random_state=1).reset_index(drop=True)


if __name__ == "__main__":
    df = make()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(df)}줄 → {OUT.relative_to(ROOT)}")
    print(df["label"].value_counts().to_string())
