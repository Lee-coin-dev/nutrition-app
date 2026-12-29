# 김요환 식품 라벨 판정 웹앱 구조도 (B안: Python · 한·미 겸용)

- 최초 작성: 2026-12-21 / 개정: 2026-12-21 (v2: 한국·미국 겸용, 바코드 + 식품 DB API 단계적 연동)
- 기술: Python · EasyOCR · scikit-learn · pyzbar · Streamlit · Open Food Facts → 식약처 · USDA FoodData Central
- 짝 문서: `Yohwan_식품라벨앱_기획안_PRD.md`
- 보는 법: VS Code에서 Markdown Preview Mermaid Support 확장을 설치한 뒤 미리보기(⇧⌘V)를 열면 그림으로 보입니다.

---

## 1. 앱이 작동하는 흐름 (사용자 기준 5단계)

```mermaid
flowchart TD
    U(["사용자"]) --> S1["① 건강 정보 입력<br/>알레르기 · 당류·나트륨 기준치<br/>국가: 한국 / 미국<br/>(세션에만 유지, 저장 안 함)"]
    S1 --> S2["② 사진 입력<br/>카메라 촬영 또는 갤러리 첨부<br/>식품 뒷면: 영양정보 + 원재료 + 바코드"]

    S2 --> OCR["③-1 글자 인식 (AI)<br/>EasyOCR 한국어 + 영어"]
    OCR --> CLF["③-2 줄 분류 (머신러닝)<br/>scikit-learn<br/>영양성분 / 원재료 / 알레르기 표시<br/>교차오염 / 기타"]
    CLF --> EXT["③-3 정보 추출<br/>나트륨·당류 수치, 원재료 목록"]
    S2 --> BAR["③-4 바코드 인식<br/>pyzbar (실패 시 숫자 직접 입력)"]

    BAR --> API{"④-a 식품 DB 조회<br/>바코드 번호만 전송"}
    API -- 찾음 --> OFF["공식 정보<br/>원재료 · 알레르기 · 영양성분"]
    API -- 없음 --> NONE["OCR 정보만 사용 (④-b)"]

    DICT[("한·영 숨은 알레르기 성분 사전<br/>카제인나트륨 / sodium caseinate → 우유<br/>대두레시틴 / soy lecithin → 대두<br/>(화학 파트)")]
    RULE[("국가별 규칙<br/>알레르기 표시 대상 · 기준치<br/>교차오염 문구")]

    EXT --> JUD{"④ 판정 엔진<br/>④-c 공식 정보 우선 + OCR 비교"}
    OFF --> JUD
    NONE --> JUD
    S1 --> JUD
    DICT --> JUD
    RULE --> JUD

    JUD --> OUT["⑤ 결과 출력<br/>⛔ 먹으면 안 됨 / ❓ 판단 불가 / ⚠️ 주의 / ✅ 먹어도 됨<br/>이유(원문 단어) · 정보 출처(공식 DB / 사진 인식)<br/>교차오염 경고 · 면책 문구"]
```

## 2. 식품 DB API 단계적 연동

```mermaid
flowchart LR
    B["바코드 번호"] --> C{"국가 / 제품"}

    subgraph STEP1["1단계 (9회차)"]
        OFF["Open Food Facts<br/>한국·미국 공통<br/>분당 100회"]
    end

    subgraph STEP2["2단계 (11회차 또는 프로그램 이후)"]
        KR1["식약처 유통바코드 I2570<br/>바코드 → 품목보고번호"]
        KR2["식약처 푸드QR<br/>원재료 · 알레르기"]
        US["USDA FoodData Central<br/>Branded Foods<br/>원재료 · 영양성분 · UPC"]
        KR1 --> KR2
    end

    C --> OFF
    C -- 한국 제품 --> KR1
    C -- 미국 제품 --> US

    OFF --> M["공식 정보 결합<br/>(여러 곳에서 찾으면 모두 표시)"]
    KR2 --> M
    US --> M
    M --> J{{"판정 엔진으로"}}

    K[("API 키<br/>Streamlit secrets<br/>GitHub에 올리지 않음<br/>CEO 담당")] -.-> KR1
    K -.-> US
```

## 3. 판정 엔진의 우선순위

확신이 없으면 절대 "먹어도 됨"을 내지 않는 구조입니다. 알레르기는 공식 정보와 OCR 중 **하나라도** 해당 성분이 있으면 해당으로 봅니다.

```mermaid
flowchart TD
    S(["공식 정보 + OCR 정보 + 건강 정보 + 국가 규칙"]) --> A{"내 알레르기 성분이<br/>공식 정보 또는 OCR 원재료·알레르기 표시에 있나?<br/>(한·영 숨은 성분 사전 포함)"}
    A -- 예 --> NO["⛔ 먹으면 안 됨"]
    A -- 아니오 --> B{"원재료를 읽지 못했고<br/>API에도 제품이 없나?"}
    B -- 예 --> UNK["❓ 판단 불가<br/>직접 확인하세요"]
    B -- 아니오 --> C{"기준치 초과?<br/>교차오염 문구?<br/>(같은 제조시설 / may contain)<br/>공식 정보와 OCR이 다름?"}
    C -- 예 --> WARN["⚠️ 주의"]
    C -- 아니오 --> OK["✅ 먹어도 됨"]
```

## 4. 국가별 규칙 전환

```mermaid
flowchart LR
    N{"국가 선택"} -- 한국 --> KR["🇰🇷 한국 규칙<br/>식약처 알레르기 표시 대상<br/>나트륨 기준 2,000mg<br/>'같은 제조시설' 문구<br/>OCR: 한국어 + 영어"]
    N -- 미국 --> US["🇺🇸 미국 규칙<br/>주요 알레르기 9종 (참깨 포함)<br/>나트륨 %DV 기준 2,300mg<br/>'Contains:' · 'May contain' 문구<br/>OCR: 영어"]
    KR --> D[("공통: 한·영 숨은 성분 사전")]
    US --> D
```

## 5. 만드는 과정 (2주 동안 요환이가 하는 일)

```mermaid
flowchart LR
    subgraph DATA["데이터 준비 (2~5회차 과제)"]
        D1["라벨 사진<br/>한국 50장+ · 미국 30장+"]
        D2["정답표 CSV<br/>국가 · 바코드 · 알레르기 · 나트륨 · 당류"]
        D3["한·영 숨은 성분 사전<br/>30개+ (화학적 근거)"]
        D4["Python 기초 노트북 1~3"]
    end

    subgraph APP["Streamlit 앱 (6~9회차)"]
        A1["6회차: 화면 골격<br/>건강 정보 · 국가 · 카메라"]
        A2["7회차: 판정 엔진 v1<br/>(글자 붙여넣기부터)"]
        A3["8회차: EasyOCR + 바코드"]
        A4["9회차: API 1단계<br/>Open Food Facts"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph ML["머신러닝 (8~10회차)"]
        M1["OCR 줄 400개 라벨링"]
        M2["scikit-learn 학습<br/>TF-IDF + 로지스틱 회귀"]
        M3["정확도 · 혼동행렬"]
        M1 --> M2 --> M3
    end

    subgraph SHIP["평가와 공개 (10~12회차)"]
        E1["평가: 위험한 오판 · 판정 정확도<br/>API 조회율 · OCR vs 공식 DB 일치율"]
        E2["사용자 3명+ 테스트"]
        G["GitHub · 공개 URL"]
        E3["에세이 · 데모 영상 · 발표"]
    end

    D4 --> A1
    D3 --> A2
    A3 --> M1
    M2 --> A4
    D1 --> E1
    D2 --> E1
    A4 --> E1
    A4 --> G
    E1 --> E3
    E2 --> E3
```

## 6. 화면 구성

```mermaid
flowchart LR
    H["홈<br/>한 줄 소개 · 시작"] --> PR["건강 정보<br/>국가 선택<br/>알레르기 체크<br/>당류·나트륨 기준치"]
    PR --> UP["사진<br/>카메라 촬영 · 갤러리 첨부<br/>촬영 가이드<br/>(바코드 직접 입력 칸)"]
    UP --> RE["결과<br/>판정 · 이유 · 정보 출처<br/>교차오염 경고<br/>인식된 글자 확인·수정"]
    RE --> AB["About<br/>만든 이유 · 작동 원리<br/>정확도 · 한계 · 데이터 출처 · 면책"]
```
