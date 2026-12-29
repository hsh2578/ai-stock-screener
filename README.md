# AI 종목 발굴 시스템

### ▶ **[바로 보기 — hsh2578.github.io/ai-stock-screener](https://hsh2578.github.io/ai-stock-screener/)**

52주 신고가 돌파 종목을 자동으로 발굴하고, 머신러닝 모델로 수익률을 예측하는 시스템입니다.

## 주요 기능

- **52주 신고가 돌파 스크리닝**: KRX 전체 종목에서 52주 신고가를 돌파한 종목 자동 탐지
- **ML 기반 수익률 예측**: LightGBM 모델로 20거래일 내 예상 최고 수익률 예측
- **성공 확률 계산**: 돌파 종가 대비 10% 이상 상승할 확률 예측
- **BUY/HOLD/PASS 등급**: 성공확률과 예상수익률로 모델 출력을 세 단계로 분류 (매매 추천이 아님)

## 모델 정보

> **2026-10 재평가 메모.** 아래 성능은 날짜를 섞은 무작위 교차검증 값입니다. 20거래일 앞을 보는 라벨이 서로 겹쳐 미래 정보가 학습에 섞이므로 실제 성능보다 높게 나옵니다. 연도별 워크포워드로 다시 잰 결과(상장폐지 포함, 엠바고 적용)는 평균 AUC 0.61 수준이고, 변동성 지표 하나로 줄 세운 것과 비슷했습니다. 이 저장소의 수치는 초기 기록으로만 남깁니다.

| 모델 | 목적 | 성능 |
|------|------|------|
| LightGBM Regressor | 예상 최고수익률 예측 | R² = 2.9% |
| LightGBM Classifier | 10% 상승 확률 예측 | Precision = 50.1% (무작위 CV, 과대평가 — 위 메모) |

- 학습 데이터: 2022~2025년 약 4,000건의 52주 신고가 돌파 사례
- 14개 피처: 돌파강도, 거래량비, 변동성, 시장수익률, RS 등

## 사용 방법

### 웹 인터페이스
```bash
python run_server.py
# http://localhost:8000 접속
```

### 스크리너 실행
```bash
python ai_screener.py
# data/ai_screener_results.json 생성
```

## 기술 스택

- **백엔드**: Python, pykrx, LightGBM
- **프론트엔드**: Vanilla JS, CSS Grid/Flexbox
- **데이터**: KRX 시장 데이터, 네이버 금융

## 라이브 데모

[https://hsh2578.github.io/ai-stock-screener/](https://hsh2578.github.io/ai-stock-screener/)

## 주의사항

- 연구·학습 목적의 저장소이며 투자 권유가 아닙니다. 투자 결정의 책임은 본인에게 있습니다.
- 모델 성능은 과거 데이터 기반이며, 미래 수익을 보장하지 않습니다.

## 관련 저장소

- [stock-screener-kr](https://github.com/hsh2578/stock-screener-kr) — 조건식 스크리너와 walk-forward 방식으로 다시 학습한 모델
- [kr-52w-high-overnight-study](https://github.com/hsh2578/kr-52w-high-overnight-study) — 52주 신고가 돌파의 익일 시가 수익률 검증
