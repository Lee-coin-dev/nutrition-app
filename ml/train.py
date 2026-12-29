"""줄 분류 모델 학습과 비교 (TF-IDF + 로지스틱 회귀 vs 다른 모델).

  python ml/train.py            # 비교만
  python ml/train.py --save     # 가장 좋은 모델을 ml/line_classifier.joblib로 저장 (앱이 자동으로 사용)

학습 데이터
- data/line_labels.csv : 사진 OCR 줄에 사람이 라벨을 붙인 진짜 데이터 (ml/export_ocr_lines.py로 만든 뒤 label 열을 고친 것)
- data/line_labels_seed.csv : 정답표 원재료 + 라벨 문구 패턴으로 만든 씨앗 데이터 (ml/make_seed_data.py)
진짜 데이터가 있으면 진짜 데이터의 20%를 시험용으로 떼어 두고 평가한다 (씨앗 데이터로만 평가하면 점수가 부풀려진다).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.classifier import LABELS, MODEL_PATH, rule_label  # noqa: E402
from core.matcher import normalize  # noqa: E402

REAL = ROOT / "data" / "line_labels.csv"
SEED = ROOT / "data" / "line_labels_seed.csv"


def vectorizer() -> TfidfVectorizer:
    # 한국어는 띄어쓰기와 OCR 오류가 많아 단어보다 글자 2~4개 묶음(char n-gram)이 튼튼하다
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)


MODELS = {
    "TF-IDF + 로지스틱 회귀": lambda: Pipeline([("tfidf", vectorizer()),
                                            ("clf", LogisticRegression(max_iter=2000, C=5, class_weight="balanced"))]),
    "TF-IDF + 선형 SVM": lambda: Pipeline([("tfidf", vectorizer()), ("clf", LinearSVC(C=0.5, class_weight="balanced"))]),
    "TF-IDF + 나이브 베이즈": lambda: Pipeline([("tfidf", vectorizer()), ("clf", ComplementNB(alpha=0.3))]),
}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    seed = pd.read_csv(SEED) if SEED.exists() else pd.DataFrame(columns=["text", "label"])
    real = pd.read_csv(REAL) if REAL.exists() else pd.DataFrame(columns=["text", "label"])
    for df in (seed, real):
        df.dropna(subset=["text", "label"], inplace=True)
        df["text"] = df["text"].astype(str).map(normalize)
    real = real[real["label"].isin(LABELS)]
    return seed, real


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    seed, real = load()
    if len(real) >= 50:
        r_train, test = train_test_split(real, test_size=0.2, random_state=0, stratify=real["label"])
        train = pd.concat([seed, r_train])
        print(f"학습 {len(train)}줄 (씨앗 {len(seed)} + 진짜 {len(r_train)}) · 시험 {len(test)}줄 (진짜 데이터)")
    else:
        train, test = train_test_split(seed, test_size=0.2, random_state=0, stratify=seed["label"])
        print(f"⚠️ 진짜 라벨 데이터(data/line_labels.csv)가 없어 씨앗 데이터로만 평가합니다 — 점수가 실제보다 높게 나옵니다.")
        print(f"학습 {len(train)}줄 · 시험 {len(test)}줄")

    rule_acc = accuracy_score(test["label"], [rule_label(t) for t in test["text"]])
    print(f"\n규칙 기반 (비교 기준): 정확도 {rule_acc:.1%}")
    best, best_acc = None, -1.0
    for name, make in MODELS.items():
        m = make().fit(train["text"], train["label"])
        pred = m.predict(test["text"])
        acc = accuracy_score(test["label"], pred)
        print(f"{name}: 정확도 {acc:.1%}")
        if acc > best_acc:
            best, best_acc, best_name, best_pred = m, acc, name, pred
    print(f"\n가장 좋은 모델: {best_name} ({best_acc:.1%}) — 목표 85%")
    print(classification_report(test["label"], best_pred, labels=list(LABELS), zero_division=0))
    cm = pd.DataFrame(confusion_matrix(test["label"], best_pred, labels=list(LABELS)),
                      index=[f"정답:{l}" for l in LABELS], columns=[f"예측:{l}" for l in LABELS])
    print("혼동행렬\n", cm.to_string())
    if args.save:
        final = MODELS[best_name]().fit(pd.concat([train, test])["text"], pd.concat([train, test])["label"])
        joblib.dump(final, MODEL_PATH)
        print(f"\n저장: {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
