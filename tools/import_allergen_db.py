"""data/source/Allergen_DB.py(요환이가 만든 사전)를 앱이 읽는 data/allergen_db.json으로 바꾼다.

원본 파일을 실행하지 않고(ast.literal_eval) 사전 값만 읽는다.
사용법:  python tools/import_allergen_db.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "source" / "Allergen_DB.py"
OUT = ROOT / "data" / "allergen_db.json"

# 원인 식품(source) → 앱의 알레르기 ID
SOURCE_TO_IDS = {
    "우유": ["milk"], "계란": ["egg"], "대두": ["soy"], "밀": ["wheat"], "땅콩": ["peanut"],
    "새우": ["shrimp"], "게": ["crab"], "호두": ["walnut"], "잣": ["pine_nut"], "참깨": ["sesame"],
    "들깨": ["perilla"], "메밀": ["buckwheat"], "아몬드": ["almond"], "캐슈너트": ["cashew"],
    "브라질너트": ["other_tree_nut"], "피칸": ["other_tree_nut"], "유럽밤": ["other_tree_nut"], "헤이즐넛": ["other_tree_nut"],
    "마카다미아": ["other_tree_nut"], "피스타치오": ["other_tree_nut"], "복숭아": ["peach"], "토마토": ["tomato"],
    "쇠고기": ["beef"], "돼지고기": ["pork"], "닭고기": ["chicken"], "오징어": ["squid"],
    "고등어": ["mackerel"], "조개류(굴)": ["shellfish"], "피뿔고둥": ["shellfish"],
    "아메리칸랍스터": ["other_crustacean"], "미국가재": ["other_crustacean"],
    "대서양청어": ["other_fish"], "초어": ["other_fish"], "잉어": ["other_fish"], "대서양대구": ["other_fish"], "점농어": ["other_fish"],
    "바라문디": ["other_fish"], "연어알": ["other_fish"], "무지개송어": ["other_fish"], "모잠비크틸라피아": ["other_fish"],
    "팡가시우스메기": ["other_fish"], "대서양연어": ["other_fish"], "황다랑어": ["other_fish"], "갈치": ["other_fish"], "황새치": ["other_fish"],
}
# source가 비어 있는 항목은 이름으로 원인 식품을 정한다
NAME_TO_SOURCE = {"땅콩유": "땅콩"}

# 다른 단어 속에 들어 있어 잘못 잡히는 경우: (이름, 지울 단어들)
EXCLUDE = {
    "포도": ["포도당", "포도씨"],
    "사과": ["사과산"],
    "가지": ["두가지", "세가지", "네가지", "여러가지", "가지가지", "한가지"],
    "레몬": ["레몬산"],
    "고추": ["후추"],
}
# 한국어 이름이 이 정도로 짧으면 다른 단어와 겹치기 쉬워 한 단어 일치만 쓴다
TOKEN_ONLY = {"가지", "리치", "배"}


def load_source() -> dict:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "allergen_dictionary":
            return ast.literal_eval(node.value)
    raise SystemExit("allergen_dictionary를 찾지 못했습니다")


def is_latin(s: str) -> bool:
    return bool(re.search(r"[A-Za-z]", s)) and not re.search(r"[가-힣]", s)


def main() -> None:
    src = load_source()
    entries, problems = [], []
    for name, v in src.items():
        food = v.get("source") or NAME_TO_SOURCE.get(name)
        if not v.get("source"):
            problems.append(f"'{name}': source가 비어 있어 '{food}'로 채움")
        if not food:
            problems.append(f"'{name}': 원인 식품을 알 수 없어 건너뜀")
            continue
        names = [name] + list(v.get("aliases", []))
        ko = [n for n in names if not is_latin(n)]
        en = [n for n in names if is_latin(n)]
        status = v.get("protein_status", "")
        proteins = ", ".join(v.get("allergen_protein") or [])
        basis = (v.get("chemistry") or "").strip()
        if proteins:
            basis += f" (알레르겐 단백질: {proteins})"
        if status == "residue_unknown":
            basis += " 정제 과정에서 단백질이 남는지는 제품마다 다르다."
        refs = [v.get("reference")] + list(v.get("protein_references") or [])
        entries.append({
            "name": name,
            "food": food,
            "ko": ko,
            "en": en,
            "allergens": SOURCE_TO_IDS.get(food, []),
            "certainty": "possible" if status == "residue_unknown" else "definite",
            "basis": basis,
            "source": "; ".join(dict.fromkeys(r for r in refs if r)),
            "exclude": EXCLUDE.get(name, []),
            "token_only": name in TOKEN_ONLY,
        })
    OUT.write_text(json.dumps({"_comment": "tools/import_allergen_db.py가 data/source/Allergen_DB.py에서 만든 파일. 직접 고치지 말고 원본을 고친 뒤 다시 실행하세요.",
                               "entries": entries}, ensure_ascii=False, indent=1), encoding="utf-8")
    mapped = sum(1 for e in entries if e["allergens"])
    print(f"{len(entries)}개 변환 (알레르기 표시 대상과 연결 {mapped}개, '직접 입력'에서만 쓰는 식품 {len(entries) - mapped}개) → {OUT.relative_to(ROOT)}")
    for p in problems:
        print("  확인:", p)


if __name__ == "__main__":
    sys.exit(main())
