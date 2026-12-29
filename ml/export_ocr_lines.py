"""사진 OCR 줄을 라벨 붙이기용 CSV로 내보낸다 → data/ocr_lines_to_label.csv

eval/evaluate.py를 한 번 돌리면 eval/cache/에 OCR 결과가 생긴다. 이 스크립트는 그 줄들을 모아
규칙 기반 분류 결과를 label 열에 미리 채워 둔다. 엑셀에서 label 열을 고친 뒤 data/line_labels.csv로
저장하고 python ml/train.py --save 를 실행하면 된다.
라벨: nutrition(영양성분) / ingredients(원재료) / allergen(알레르기 표시) / cross_contamination(교차오염) / other(기타)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.classifier import RuleClassifier  # noqa: E402

CACHE = ROOT / "eval" / "cache"
OUT = ROOT / "data" / "ocr_lines_to_label.csv"


def main() -> None:
    rows = []
    clf = RuleClassifier()
    for f in sorted(CACHE.glob("ocr_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        photo = f.name.split("_", 3)[-1].removesuffix(".json")
        segs = d["segments"]
        for i, (text, lab, conf) in enumerate(zip(segs, clf.predict(segs), d["confs"])):
            if len(text.strip()) < 2:
                continue
            rows.append({"photo": photo, "line": i, "confidence": round(conf, 2), "text": text,
                         "rule_label": lab, "label": lab})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(df)}줄 → {OUT.relative_to(ROOT)} (label 열을 확인·수정하세요)")


if __name__ == "__main__":
    main()
