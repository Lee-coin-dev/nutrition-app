# Nutrition health info

식품 뒷면 사진 한 장으로 **내 알레르기·건강 조건에 맞지 않는 성분과 수치**를 찾아, **이유(원문 단어)와 정보 출처**를 함께 보여주는 웹앱입니다. 한국·미국 제품을 지원합니다.

> ⚠️ 이 앱은 라벨 확인을 돕는 도구이며 의료 판단을 대신하지 않습니다.

## 판정

| 판정 | 조건 |
|---|---|
| ⛔ 먹으면 안 됨 | 내 알레르기 성분(숨은 성분 포함)이 공식 DB **또는** 사진 속 원재료·알레르기 표시에 있음 |
| ❓ 판단 불가 | 원재료를 읽지 못했고(사진 없음·신뢰도 낮음·항목 없음) 식품 DB에도 원재료가 없음 |
| ⚠️ 주의 | 기준치 초과, 교차오염 문구, 사진과 공식 DB가 다름, 원재료 밖에서 성분 발견, 알레르기 표시 문구를 못 찾음 |
| ✅ 먹어도 됨 | 위에 하나도 해당하지 않고 원재료·알레르기 정보를 확인함 |

우선순위는 ⛔ > ❓ > ⚠️ > ✅이고, **확신이 없으면 ✅를 내지 않습니다.**

## 구조

```
app.py                  Streamlit 화면 (홈 · 건강 정보 · 사진 · 결과 · About)
core/
  ocr.py                글자 인식 — PaddleOCR(기본) / EasyOCR / Tesseract, 글자 상자를 줄·칸으로 묶기
  classifier.py         줄 분류 — 규칙 기반 + scikit-learn 모델, 문맥 보정(원재료 블록, 여러 줄 교차오염 문장)
  extract.py            원재료·알레르기 표시·교차오염·나트륨/당류 수치 추출 (OCR 오류 보정 포함)
  matcher.py            알레르기 성분 찾기 (직접 표기 + 숨은 성분 사전, 오탐 제외 단어)
  barcode.py            바코드 인식 (pyzbar → OpenCV), 검증 숫자 확인
  api.py                Open Food Facts · 식약처(바코드 DB·C005→C002) · USDA FoodData Central
  judge.py              판정 엔진 (결합 원칙, 우선순위, 사진↔DB 비교)
  rules.py              국가별 규칙 (알레르기 표시 대상, 나트륨 기준치, 교차오염 문구, OCR 언어)
  i18n.py               화면 언어 (EN/KR). 새 문구는 t("한국어", "English")로 쓰고, 성분 사전 설명의 영어는 data/explanations_en.json에 넣는다
data/
  allergens.json        알레르기 성분 정의 (한국 26종 기준 + 미국 9종)
  hidden_ingredients.json  숨은 성분 사전 (화학적 근거·출처)
  allergen_db.json      요환이 사전(source/Allergen_DB.py, 170개)을 변환한 것
  source/               원본: Allergen_DB.py, Answer_Sheet.xlsx(정답표)
ml/                     줄 분류 학습 (씨앗 데이터 → 학습·비교 → 저장), OCR 줄 라벨링용 내보내기
eval/                   정답표·사진으로 평가 (위험한 오판, 판정 정확도, 추출·바코드·DB 조회율)
tools/import_allergen_db.py   Allergen_DB.py → data/allergen_db.json
tests/                  핵심 규칙 테스트 (pytest)
docs/                   PRD, 구조도
```

## 로컬 실행

```bash
brew install zbar tesseract tesseract-lang     # 바코드·Tesseract (macOS)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # API 키 넣기 (선택)
streamlit run app.py
pytest -q
```

처음 사진을 분석할 때 PaddleOCR 모델(약 20MB)을 내려받습니다.

## 데이터와 평가

```bash
python tools/import_allergen_db.py      # Allergen_DB.py를 고친 뒤 실행
python eval/evaluate.py                 # 사진(../Photos) + 정답표로 평가 → eval/results/
python eval/evaluate.py --no-api        # 사진 인식만
python ml/export_ocr_lines.py           # OCR 줄을 라벨링용 CSV로 → data/ocr_lines_to_label.csv
python ml/make_seed_data.py && python ml/train.py --save   # 줄 분류 모델 학습·비교·저장
```

사진 폴더(`../Photos`)는 용량(108MB) 때문에 저장소에 넣지 않았습니다. `--photos` 옵션으로 위치를 바꿀 수 있습니다.

## 개인정보

- 건강 정보는 브라우저 세션에만 두고 저장·전송하지 않습니다. 사진은 분석이 끝나면 메모리에서 지웁니다.
- 식품 DB에는 **바코드 번호만** 보냅니다.
- API 키는 `.streamlit/secrets.toml`(또는 배포 환경의 Secrets)에만 두며, 이 파일은 `.gitignore`에 있습니다.

## 배포

- **Streamlit Community Cloud**: 저장소 연결 → branch `main`, main file `app.py`, Python 3.12 → Secrets에 `.streamlit/secrets.toml` 내용 붙여넣기. 시스템 패키지는 `packages.txt`.
- 비공개 저장소로 만든 앱은 처음에 비공개입니다. 앱의 Share 설정에서 누구나 볼 수 있게 바꿉니다.
- 메모리 한도는 2.7GB입니다. 사진은 긴 변 1920px로 줄여 읽고(최대 약 2GB), 동시에 올린 사진은 한 장씩 처리합니다.
- 설치 버전이나 OCR 코드를 바꾸면 `deploy` 브랜치에 푸시합니다. GitHub Actions의 `deploy-check`가 리눅스 2.7GB 환경에서 PaddleOCR이 실제로 동작하는지 확인합니다.

## 데이터 출처

식품의약품안전처 알레르기 유발물질 표시 기준(2026-11-26 개정 공포, 2028-01-01 시행), 미국 FDA FALCPA·FASTER Act,
[Open Food Facts](https://world.openfoodfacts.org) (ODbL), 식품안전나라 OpenAPI, USDA FoodData Central, WHO/IUIS Allergen Nomenclature, FARE.
