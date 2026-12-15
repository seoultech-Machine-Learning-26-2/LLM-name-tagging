# 최종 보고서 C 담당 원고와 초안 수치 검증

> 상태: 보고서 통합용 원고 · 담당: 양서린(C) · 작성: 2026-12-15 · C/Claude
> 대상 초안: D 통합 초안 `team05` (`haram` `2b7a90a` `Claude outputs/final_report.tex`와 같은 구성)

이 문서는 두 부분이다.
- **1부 — 초안 수치 검증:** 초안에서 C가 계산했거나 C 담당인 숫자, 그리고 팀 비교표·앙상블 숫자를 저장된 예측 파일·기록과 다시 대조한 결과와 수정·추가·삭제 목록.
- **2부 — 교체용 C 원고:** 초안의 C 자리에 그대로 옮길 논문체 원고. 모델 절은 하람 요청대로 **이론 → 모델 선정 이유(선정 이유·가설) → 설정 → 결과 → 가설 검증** 순서다.

새 학습은 하지 않았다. 숫자는 C 결과 문서, Kaggle 노트북 원본, 예측 파일, 팀 앙상블 채점 결과(`seorin` `202c2fc`)에서 가져왔다. 그림은 `seorin` `results/c_report/`의 PNG(`c061ab4`)이며 그림 안 글자는 영어, 캡션은 한국어다.

---

# 1부. 초안 수치 검증

## 1.1 확인 결과 요약

| 구분 | 확인한 항목 | 결과 |
| --- | --- | --- |
| 초록 | test 0.560 / 0.418, 기준선 0.302, +25.8%p / +11.6%p, 무작위 0.056 | ✅ 일치 |
| 초록 | 중심화 개선폭 "+0.039에서 +0.175" | ❌ 6절 관찰 1과 불일치 → **+0.039에서 +0.154** |
| 1절 | Qwen torch 2.11.0+cu130, transformers 5.23.0, peft 0.21.3 / XGBoost 3.4.1 | ✅ (보완 사항은 2부 1절) |
| 4절 | 지표 정의(BA, Macro F1, LogLoss, ECE 15구간, 형제 정확도, 개발사 BA 확률 합산), 선택 규칙, test 1회 원칙 | ✅ `eval/evaluate.py`와 일치 |
| 5.5 XGBoost | 설정값, val 0.3796 ± 0.0015 | ✅ |
| 5.5 XGBoost | "개발사 BA 0.5976으로 고전 모델 중 1위" | ❌ LR이 0.6053으로 더 높다 |
| 5.5 XGBoost | "고전 모델 중 seed 안정성이 가장 높았다" | ⚠️ SVM·LR은 결정적(표준편차 0)이라 비교 대상이 아님 → "seed에 따라 결과가 달라지는 고전 모델(RF·XGBoost) 중" |
| 5.6 Qwen | 설정값, Q2 0.3283, Q3 0.4823, V3 0.4848, Q4 0.5034, 개발사 BA 0.7014, ECE 0.1713, +0.1540 | ✅ 예측 파일 재계산과 일치 |
| 6절 표 | val 열 16개 값 | ✅ (seed별 BA의 평균) |
| 6절 표 | **test 열** | ❌ **val과 계산 방식이 다름** (아래 1.2) |
| 6절 | "표에 쓴 설정": SVM `combined_C10`, Qwen `Q4_hier` | ❌ 표 값과 불일치 → `combined_C0.1`, `V3`+`Q4_hier` |
| 6절 관찰 1 | 개선폭 7개 (+0.039 ~ +0.154) | ✅ (Qwen은 Q2 → Q3 기준이라 표의 0.328 → 0.513과 다름을 명시 필요) |
| 6절 관찰 2 | "test에서도 각각 0.374와 0.333", "0.568 대 0.411" | ❌ 1.2와 같은 문제 → 0.348 대 0.333, 0.519 대 0.411 |
| 7절 val 후보표 | 8개 후보 BA·표준편차·LogLoss | ✅ |
| 7절 ECE 표 | 8개 모델 val BA·ECE | ✅ 전부 일치 (RF 0.0529, DeBERTa 0.1559, SVM 0.1188, ModernBERT 0.1310, XGBoost 0.0606, Qwen 0.1201, LR 0.1299, 융합 0.0465) |
| 7절 순위 평균 | "0.531 → 0.471, 0.382 → 0.370" | ❌ 확정 구성과 다른 구성으로 계산한 값 → **0.526 → 0.466, 0.379 → 0.364** |
| 7절 test 표·해석 1~4·중심화 표 | | ✅ 채점 결과 CSV와 일치 |
| 한계 | "응답 단독 트랙의 성능(최고 0.3822)" | ❌ → 최종 val 0.385, test 0.418 |
| 9절 | `evaluate.py` 경로, `[작성 필요: B·C]` | ❌ 공통 코드는 `eval/evaluate.py`, C 코드 추가 필요 |

## 1.2 6절 표의 test 열: 계산 방식이 val과 다르다

6절 표 캡션은 "seed가 여러 개인 모델은 평균"이다. val 열은 실제로 **seed별 BA의 평균**인데, test 열에는 **seed 확률을 모두 합친 최종 예측의 BA**가 들어가 있다. 확률을 합치면 seed 앙상블 효과로 점수가 오르기 때문에, val → test가 부풀어 보인다(DeBERTa 0.400 → 0.500, ModernBERT 0.380 → 0.432, Qwen 0.513 → 0.568).

**수정안 (추천): test 열도 seed별 BA의 평균으로 바꾼다.** 출처는 `results/team_ensemble/test_candidates.csv`의 `BA_seed_mean`이다.

| 담당 | 모델 | 응답 단독 val | 응답 단독 **test (수정)** | 질문 묶음 val | 질문 묶음 **test (수정)** | (현재 초안 test) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| A | Random Forest | 0.205 | **0.240** | 0.274 | **0.317** | 0.246 / 0.338 |
| B | Linear SVM | 0.301 | 0.314 | 0.386 | 0.415 | 같음 (seed 1개) |
| C | XGBoost | — | — | 0.380 | **0.396** | 0.399 |
| D | Logistic Regression | 0.338 | 0.333 | 0.412 | 0.411 | 같음 (결정적) |
| A | DeBERTa | 0.294 | **0.347** | 0.400 | **0.436** | 0.370 / 0.500 |
| B | ModernBERT | 0.341 | **0.348** | 0.380 | **0.366** | 0.374 / 0.432 |
| C | Qwen + LoRA | 0.328 | 0.377 | 0.513 | **0.519** | 0.377 / 0.568 |
| D | Sentence-BERT 융합 | 0.275 | **0.296** | 0.358 | **0.335** | 0.287 / 0.333 |

- 이에 맞춰 **관찰 2**는 "test에서도 각각 0.348과 0.333", "test에서도 0.519 대 0.411"로 바꾼다.
- 7절 "test에서 본 질문 중심화" 표와 앙상블 test 표는 **최종 예측(seed 확률 평균)** 기준이며 표에 그렇게 적혀 있어 그대로 둔다. 두 기준을 한 표에 섞지 않는다.
- 관찰 3의 "Qwen 0.696 vs 0.568"은 최종 예측 기준이다. 그대로 쓰려면 "(seed 확률 평균 예측 기준)"을 덧붙인다.

## 1.3 수정·추가·삭제 목록 (초안 위치별)

| # | 초안 위치 | 종류 | 내용 |
| --- | --- | --- | --- |
| 1 | 초록 | 수정 | "+0.039에서 +0.175" → "+0.039에서 +0.154" |
| 2 | 1절 표 XGBoost·Qwen 행 | 수정 | 근거 "C 실행 기록" → 2부 1절 표로 교체 (실행 위치·Python 버전·노트북 위치) |
| 3 | 1절 재현 절차 `[작성 필요: A/B/C]` | 추가 | 2부 1절의 C 설치 명령 |
| 4 | 1절 공통 "Python 3.13.16" | 수정 | XGBoost seed별 예측·앙상블 채점은 3.13.18 (2부 1절) |
| 5 | 3.4 질문 중심화 | 추가 | 발견 과정 (2부 3절) |
| 6 | 4절 평가 지표 | 추가 | 공통 평가 코드 구성, 질문 단위 bootstrap, **팀 기준선** 절 (2부 2절) |
| 7 | 5.5 XGBoost | 교체 | 2부 4절 전체 (이론 → 선정 이유·가설 → 설정 → 결과 → 가설 검증). "고전 모델 중 1위" 문장 삭제 |
| 8 | 5.5 `[작성 필요: C — 응답 단독]` | 삭제 | 2부 4.4절의 val 비교(0.258 → 0.380)로 채움 |
| 9 | 5.6 Qwen | 교체 | 2부 5절 전체 (Q1·Q1b·V1·V2 포함 탐색 표, 가설 검증, 체크포인트) |
| 10 | 6절 표 test 열 | 수정 | 1.2의 수정 값 |
| 11 | 6절 "표에 쓴 설정" | 수정 | `combined_C10` → `combined_C0.1`, Qwen `Q4_hier` → `V3`+`Q4_hier` (seed마다 평균) |
| 12 | 6절 관찰 1 | 추가 | "Qwen은 중심화만 다른 Q2 → Q3(seed 42) 기준이며, 표의 0.328 → 0.513은 R-Drop·계층형 헤드·두 설정 평균이 함께 들어간 값이다" |
| 13 | 6절 관찰 2 | 수정 | 1.2의 숫자 |
| 14 | 7절 순위 평균 | 수정 | 0.526 → 0.466, 0.379 → 0.364 |
| 15 | 7절 | 추가 | C 자체 최종안(0.551)을 팀 앙상블에 쓰지 않은 이유, 교차 확인 과정 (2부 6절) |
| 16 | 8절 오류 분석 `[작성 필요: 오류 패턴]` | 추가 | 2부 7절 혼동행렬 그림 C-6~C-9와 해석 |
| 17 | 9절 저장소 구조 | 수정 | `evaluate.py` → `eval/evaluate.py` |
| 18 | 9절 `[작성 필요: B·C]` | 추가 | 2부 8절 |
| 19 | 한계 | 수정 | "응답 단독 최고 0.3822" → "응답 단독 트랙 최종 val 0.385, test 0.418" |
| 20 | 한계 | 추가 | 2부 9절의 C 한계 |

---

# 2부. 교체용 C 원고

## 1. 실행 환경과 라이브러리 버전 (초안 1절의 C 행)

| 모델·단계 | 장치 | 핵심 라이브러리 | 근거 |
| --- | --- | --- | --- |
| XGBoost 설정 탐색·5-fold | Linux CPU | Python 3.13.18, xgboost 3.4.1, scikit-learn 1.9.1, SciPy 1.18.1 | `docs/experiments/C-xgboost.md` 1절 |
| XGBoost 최종 seed별 예측 | Kaggle (GPU T4 세션, 학습은 CPU) | Python 3.13.18, xgboost 3.4.1, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3 | `seorin` `notebooks/kaggle_session_2026-11-18_xgb_seed/` |
| Qwen + LoRA | seed 42: Colab T4, seed 43·44: Kaggle T4 | Python 3.13.16, torch 2.11.0+cu130, transformers 5.23.0, peft 0.21.3, accelerate 1.16.0 | `seorin` `notebooks/kaggle_session_2026-11-18/` 버전 출력 셀 |
| 팀 기준선 (TF-IDF + LR) | Colab CPU | Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.16.3 | `docs/C-evaluation-and-baseline.md` 3절 |
| 팀 앙상블·test 채점 | Linux CPU | Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, SciPy 1.16.3 | `docs/experiments/team-ensemble.md` 5절 |

**재현 시 주의.** Qwen 노트북은 실행할 때마다 `pip install -U transformers peft accelerate flash-linear-attention`으로 최신 버전을 설치했다. 위 버전은 2026-11-18 세션에서 확인한 값이며, seed 42(Colab) 학습 당시의 버전과 `flash-linear-attention` 버전은 기록하지 않았다. XGBoost는 같은 라이브러리 버전에서도 하드웨어에 따라 조기 종료 지점이 달라졌다. Kaggle에서 가속기를 끈 CPU 전용 세션은 트리 수가 660/629로 달라졌고, GPU T4 세션(학습은 CPU)에서는 기존과 같은 627/621/538이 재현됐다. CPU 종류에 따른 부동소수점 누적 순서 차이로 추정한다. Qwen은 같은 seed로 다시 학습해도 GPU 연산 차이로 val BA가 조금 달랐다(V3 seed 44: 0.4848 → 0.4823).

**C 재현용 설치.**
```bash
pip install xgboost==3.4.1 scikit-learn==1.6.1 numpy==2.1.3 pandas==2.3.3 scipy==1.16.3 matplotlib==3.10.0
pip install torch==2.11.0 transformers==5.23.0 peft==0.21.3 accelerate==1.16.0 flash-linear-attention   # Qwen, GPU 필요
```

---

## 2. 평가 방법 (초안 4절에 추가)

### 2.1 공통 평가 코드
네 명이 같은 기준으로 성능을 재도록 C가 공통 평가 코드 `eval/evaluate.py`를 만들었다. 각 담당자는 `id`와 18개 클래스 확률(알파벳순) 열을 가진 예측 파일만 제출하고, 형식 검사부터 지표·신뢰구간까지 같은 코드가 계산한다.

| 함수 | 역할 |
| --- | --- |
| `load_data` | A 분할의 행 수(1,889/396/414), 고유 ID, 분할 간 질문 겹침을 `assert`로 검사 |
| `load_run` | 열 이름·순서, 평가 대상 ID 일치, 유한·비음수 확률, 행 합 1을 검사. test는 `open_test=True`일 때만 연다 |
| `score`, `evaluate` | 18개 모델·6개 개발사 지표, seed 평균·표준편차 |
| `bootstrap_ci`, `compare` | 질문 단위 재표집 1,000회로 95% 신뢰구간, 두 설정의 짝지은 차이 |
| `confusion` | 실제 클래스 기준 정규화 혼동행렬 |
| `leaderboard`, `template_table` | 비교표·결과 템플릿 표 |

### 2.2 주 지표를 Balanced Accuracy로 정한 이유
BA는 클래스마다 재현율을 구해 평균한다. 특정 모델만 잘 맞혀도 점수가 오르지 않으므로, 18개 모델을 같은 비중으로 평가한다. val·test는 모델마다 22·23개로 같아서 모델 단위에서는 BA와 Accuracy가 같다. 그래도 BA로 통일한 것은 **개발사 단위**의 불균형 때문이다. Anthropic·OpenAI는 5개, Qwen·Moonshot은 1개라 정확도만 보면 소수 개발사의 오류가 가려진다. 실제로 팀 기준선은 val 개발사 Accuracy가 0.702였지만 ZAI·Moonshot·Qwen의 재현율이 모두 0이었고, 개발사 BA는 0.452였다.

개발사 BA는 같은 개발사 모델의 확률을 더한 뒤 6클래스로 계산한다(`company_BA`). 1위 모델의 개발사를 쓰는 방식(`company_BA_argmax`)과 결과가 달라 이름을 구분해 기록한다.

### 2.3 질문 단위 bootstrap
같은 질문의 응답 18개는 주제가 같아 서로 독립이 아니다. 응답 단위로 재표집하면 표본이 396개인 것처럼 신뢰구간이 지나치게 좁아진다. 그래서 질문을 단위로 복원추출해(1,000회) 신뢰구간을 구한다. 두 설정을 비교할 때는 같은 질문 표본에서 두 설정의 BA 차이를 구하는 paired bootstrap을 쓰고, 차이의 95% 하한이 0보다 클 때만 개선으로 판정한다(`compare`의 `improved`). val은 22문항이라 단독 신뢰구간 폭이 약 0.10이어서, 짝지은 비교가 필요했다.

### 2.4 팀 기준선: 문자 TF-IDF + Logistic Regression
모든 모델이 넘어야 할 기준으로 C가 만들었다.

| 항목 | 설정 |
| --- | --- |
| 입력 | 원문 `text` (A 공통 분할) |
| TF-IDF | 문자 2~6그램, `sublinear_tf=True`, `min_df=3`, `max_features=400000`, 소문자화 |
| 분류기 | `LogisticRegression(C=10, max_iter=3000)` |
| 전처리 학습 | train에만 `fit_transform`, val·test에는 `transform` |

| 지표 | Validation | Test |
| --- | ---: | ---: |
| 18개 모델 BA | 0.2904 [0.237, 0.343] | 0.3019 [0.261, 0.341] |
| Macro F1 | 0.2810 | 0.2925 |
| 형제 정확도 | 0.4015 | 0.4081 |
| 개발사 BA (확률 합산) | 0.4523 | 0.4362 |
| LogLoss / ECE | 2.3244 / 0.1401 | 2.3255 / 0.1487 |

기준선 test 값은 팀 일괄 채점 규칙을 정하기 전에 산출된 값이라 참고로만 쓴다. 같은 질문의 응답 18개에 18개 모델을 하나씩 겹치지 않게 배정하는 헝가리안 후처리를 기준선에 적용하면 val BA가 0.2904 → 0.4040(+0.1136, paired bootstrap 95% CI [0.063, 0.164]), 형제 정확도가 0.4015 → 0.5242로 올랐다. 이 후처리는 같은 질문의 응답 묶음을 가정하므로 주 지표에서 빼고 별도로 기록했다.

### 2.5 test 보호
각자는 val로만 설정을 고정하고 test 예측 파일만 저장했다. C는 정답 열을 지운 `test_nolabel.csv`를 만들어 팀에 배포했다. C의 Kaggle 예측 코드도 test를 읽자마자 정답 열을 지웠다. 모든 후보와 선택 규칙을 기록으로 고정한 뒤 C가 공통 코드로 test를 한 번 채점했다(2부 6절).

---

## 3. 질문 중심화의 발견 과정 (초안 3.4절에 추가)

질문 중심화는 다음 순서로 도입했다.
1. **데이터 구조:** 질문마다 18개 모델이 1개씩 답했다.
2. **첫 신호:** 팀 기준선에 같은 질문 안에서 1:1 배정(헝가리안)만 적용해도 val BA가 0.290 → 0.404로 올랐다. 같은 질문 안에서 응답끼리 비교하는 정보가 강하다는 신호였다. 다만 예측 뒤의 후처리라 주 지표로 쓰지 않았다.
3. **착안:** Qwen 설계를 시작하면서, B의 EDA에 있던 질문별 평균 보정 분석을 모델 **입력 단계**에 적용하기로 했다.
4. **고전 모델에서 먼저 확인:** XGBoost(0.258 → 0.379)와 기준선 LR(0.290 → 0.348)에서 효과를 먼저 확인했다. Qwen 학습 전이다.
5. **교차검증으로 재확인:** train 안에서 질문 단위 5-fold(GroupKFold)로 XGBoost 0.294 ± 0.025 → 0.344 ± 0.010을 확인했다. fold마다 TF-IDF·SVD를 그 fold의 train 부분에서 다시 학습해 검증 fold 정보가 새지 않게 했다.
6. **심화 모델에 적용:** Qwen Q2 → Q3에서 +15.4%p를 확인했다. 이후 팀 전체가 같은 규칙(같은 `prompt_id` 안에서만, 정답 미사용, test도 질문 단위로 묶어 예측)으로 적용했다.

---

## 4. XGBoost (초안 5.5절 교체)

### 4.1 이론
부스팅은 트리를 한 그루씩 **순차적으로** 더하면서, 새 트리가 지금까지 만든 모델의 오차를 줄이도록 학습한다. 다중 분류에서는 18개 클래스의 softmax 교차 엔트로피를 손실로 쓰고, 라운드마다 클래스별 트리를 하나씩 추가한다. $m$번째 라운드의 예측은 $F_m(x) = F_{m-1}(x) + \eta\, f_m(x)$이며, $\eta$는 학습률이다. XGBoost는 손실을 2차 테일러 전개(기울기 $g$·헤시안 $h$)로 근사해 분기 이득을 계산하고, 목적함수에 잎 수와 잎 가중치의 L2 규제 $\lambda\lVert w\rVert^2$를 더한다.

Random Forest가 서로 독립인 깊은 트리를 **평균해 분산**을 줄이는 배깅이라면, 부스팅은 얕은 트리를 **쌓아 편향**을 줄인다. 그래서 트리를 계속 더하면 train을 끝까지 맞추게 되어 과적합에 취약하다. 이를 막는 장치가 깊이 제한, 학습률, 행·열 표본 추출, 잎 규제, 조기 종료다.

### 4.2 모델 선정 이유와 가설
**선정 이유.** D의 모델 설계에서 XGBoost는 "앞선 예측 오차를 순차적으로 보완하는 트리 부스팅으로 문체 특징 사이의 비선형 관계를 학습"하는 고전 모델로 배정됐다. 같은 문체 입력에서 A의 Random Forest(배깅)와 비교해 앙상블 방식의 차이를 볼 수 있고, 특징 중요도로 어떤 신호를 쓰는지 해석할 수 있다. CPU에서 몇 분 안에 학습돼 seed 반복과 교차검증 비용이 작다는 점도 고려했다.

**가설.**
- **H1 (비선형 관계):** 문체 특징끼리의 조합(예: 길이와 부호 빈도)을 트리가 학습하면, 같은 문체 32개를 쓰는 선형 모델보다 높을 것이다.
- **H2 (주제와 무관한 신호):** 주제와 관계없이 쓰는 습관이 남는 기능어 빈도와 문자 n-gram을 더하면 응답 단독 성능이 오를 것이다.
- **H3 (질문 중심화):** 같은 질문 평균을 빼면 주제 성분이 줄어 모델별 차이가 드러날 것이다.
- **H4 (과적합):** 부스팅은 과적합에 취약하므로 깊이 제한과 규제가 val 성능을 좌우할 것이다.

### 4.3 입력과 설정
| 묶음 | 개수 | 설명 |
| --- | ---: | --- |
| 문체 | 32 | B 공통 `features/stylometry.py` (train에서 9개 상수) |
| 기능어 빈도 | 99 | the, of, however 등 99개 단어의 빈도를 단어 수로 나눈 값 |
| 문자 n-gram | 100 | 문자 3~5그램 TF-IDF(`min_df`=2, 30,000개, sublinear, 대소문자 유지) → TruncatedSVD 100차원 |
| 질문 중심화 | – | $\tilde x_i = x_i - \bar x_{p(i)}$, 231개 전체에 적용 |

TF-IDF·SVD·문체 추출기는 train에만 학습했다. 3만 차원 TF-IDF는 표본 1,889개에 비해 너무 커서 SVD로 100차원으로 줄였다.

| 설정 | 값 | 근거 |
| --- | --- | --- |
| `objective` | `multi:softprob` | 18개 확률 출력 |
| `max_depth` | 3 | 3/6 비교. 6은 train BA 0.94~0.96으로 과적합 |
| `learning_rate` | 0.05 | 0.05/0.1 비교 |
| `min_child_weight`, `reg_lambda` | 5, 10 | 규제 추가로 0.202 → 0.227 |
| `subsample`, `colsample_bytree` | 0.8, 0.8 | 흔히 쓰는 값으로 고정 (비교 안 함) |
| 트리 수 | 최대 3,000, val mlogloss 기준 조기 종료 50 | 실제 627 / 621 / 538그루 |
| seed | 42, 43, 44 | 확률 평균 |

**진행 원칙.** 한 번에 한 가지만 바꾸고, val BA가 +1%p 이상 오를 때만 채택했다.

### 4.4 결과

![C-1](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_xgb_stages.png?raw=true)

*그림 C-1. XGBoost 단계별 val BA(막대)와 train BA(선). 한 번에 한 가지씩 추가했다. 응답 단독 최종(문자 SVD까지) 0.258에서 질문 중심화를 더하자 0.380으로 가장 크게 올랐다.*

| 단계 | 추가한 것 | 특징 수 | val BA | train BA | 트리 수 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 문체 32 (깊이 3, lr 0.05) | 32 | 0.202 | 0.740 | 175 |
| 2 | + 규제 | 32 | 0.227 ± 0.004 | 0.644 | 224 |
| 3 | + 기능어 | 131 | 0.242 | 0.938 | 383 |
| 4 | + 문자 SVD (**응답 단독 최종**) | 231 | 0.258 ± 0.001 | 0.999 | 398 |
| 5 | + 질문 중심화 (**최종**) | 231 | **0.380 ± 0.001** | 1.000 | 538 |

*표. ± 는 seed 3개의 표준편차(C 문서 기록값). 단일 값은 seed 42. 출처: `docs/experiments/C-xgboost.md` 3.3절.*

![C-2](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_xgb_depth_lr.png?raw=true)

*그림 C-2. 문체 32개에서 깊이·학습률 비교. 깊이 6은 val이 조금 높았지만(0.227~0.235) train이 0.94~0.96으로 차이가 커서 깊이 3 + 규제로 고정했다.*

| 지표 (최종 설정) | Validation | Test |
| --- | ---: | ---: |
| 18개 모델 BA (seed 평균 ± 표본 표준편차) | 0.3796 ± 0.0015 | 0.396 ± 0.009 |
| 18개 모델 BA (seed 확률 평균 예측) | 0.381 | 0.399 [0.357, 0.437] |
| 개발사 BA | 0.598 | 0.592 |
| 형제 정확도 | 0.507 | 0.513 |
| ECE | 0.061 | – |

seed 간 흔들림은 결과가 seed에 따라 달라지는 고전 모델(RF 0.020, XGBoost 0.002) 중 가장 작았다. 질문 중심화 전 설정은 test 예측 파일을 만들지 않아, 중심화 전후 비교는 val에서만 했다.

**특징 중요도.** gain 중요도의 묶음별 합은 문자 SVD 0.496, 기능어 0.339, 문체 32개 0.166이다. 상위 특징은 `svd9`, `svd2`, `em_dash_per_100_chars`, `mean_word_length`, `punctuation_per_100_chars`였다. 하나의 특징보다 여러 철자·기능어 신호에 분산돼 있었다. 대시(—) 빈도는 B의 SVM 계수에서도 Claude·GLM을 가리킨 특징이다. 상관된 특징끼리 중요도가 나뉠 수 있어 중요도만으로 원인을 단정하지 않는다.

**효과가 없던 시도.** 레이블이 없는 val·test 응답을 활용하려고 Label spreading, Self-training, KMeans 군집을 시도했으나 val BA가 0.07~0.14로 크게 낮았다. 응답 간 거리가 작성 모델보다 **주제**에 따라 묶였기 때문으로 보았고, 이 관찰이 질문 중심화의 동기를 뒷받침했다.

### 4.5 가설 검증
| 가설 | 결과 | 판정 |
| --- | --- | --- |
| H1 비선형 관계 | 문체 32개만으로 XGBoost 0.202~0.235. 같은 입력의 선형 모델(SVM 0.278 — 확률 보정 전 결정 함수 기준, LR 0.268)보다 **낮았다** | ❌ 기각. 특징이 23개뿐(9개 상수)이고 표본이 작아 트리가 조합을 배우기 전에 train에 맞춰 버린 것으로 본다 |
| H2 주제와 무관한 신호 | 0.227 → 0.242(기능어) → 0.258(+문자 SVD) | ✅ 지지 (+3.1%p) |
| H3 질문 중심화 | 0.258 → 0.380 (+12.3%p), 5-fold 0.294 → 0.344 | ✅ 지지 (가장 큰 개선) |
| H4 과적합 | 깊이 6에서 train 0.94~0.96. 규제를 넣어도 특징을 늘리면 train 0.999~1.000 | ✅ 지지. 규제로도 과적합이 남는다 |

---

## 5. Qwen + LoRA (초안 5.6절 교체)

### 5.1 이론
**LoRA.** 사전학습 가중치 $W_0\in\mathbb{R}^{d\times k}$는 얼리고, 변화량을 저랭크 행렬 두 개의 곱 $\Delta W = BA$ ($B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times k}$, $r\ll\min(d,k)$)로 제한해 그것만 학습한다. 출력은 $h = W_0x + \frac{\alpha}{r}BAx$다. 행렬 하나의 학습 파라미터가 $dk$에서 $r(d+k)$로 줄고 $r$에 정비례한다. $B$를 0으로 초기화하므로 학습 시작 시점에는 원래 모델과 같고, 추론 때는 $W_0 + \frac{\alpha}{r}BA$로 합칠 수 있어 지연이 없다.

**문장 표현.** 마지막 층 hidden state를 토큰 평균(mean pooling)해 글마다 1024차원 벡터 $H$를 만든다.

**질문 중심화.** 같은 질문의 응답 18개를 한 배치로 넣고 $[H;\, H-\bar H_{\text{질문}}]$(2048차원)을 분류기에 넣는다. 정답 라벨은 쓰지 않는다.

**R-Drop.** 같은 입력을 dropout이 다른 두 번의 순전파로 예측하고, 두 분포의 대칭 KL을 손실에 더한다: $\mathcal{L} = \mathrm{CE} + \alpha\cdot\tfrac12\big(\mathrm{KL}(p_1\Vert p_2)+\mathrm{KL}(p_2\Vert p_1)\big)$, $\alpha=1$. 같은 입력에 대한 예측이 dropout에 흔들리지 않게 하는 규제다.

**계층형 헤드.** $p(\text{모델}) = p(\text{개발사})\times p(\text{모델}\mid\text{개발사})$로 나눈다. 18개 모델 교차 엔트로피에 개발사 교차 엔트로피(가중치 0.5)를 보조 손실로 더한다.

### 5.2 모델 선정 이유와 가설
**선정 이유.**
1. 구분할 대상이 LLM이 쓴 글이다. Qwen도 다음 단어 예측으로 사전학습된 LLM이라, 단어 선택·문장 흐름 같은 LLM 특유의 습관을 표현하기에 유리하다고 보았다.
2. 데이터 속 모델들이 최신 모델이라, 비슷한 시기에 학습된 최신 오픈 모델(Qwen3.5)을 골랐다.
3. 0.8B는 무료 GPU T4(16GB) 한 장에서 학습할 수 있는 크기다(실제 최대 5.4GB). 계획의 2B는 같은 조건의 비교 예산이 없어 실행하지 않았다.
4. train이 1,889개라 7.5억 파라미터 전체를 학습하면 외워 버릴 위험이 크다. 그래서 전체 미세조정 대신 0.649%만 학습하는 LoRA를 택했다(D 설계: "일부 추가 파라미터를 학습해 분류에 활용").
5. 문장 표현으로 mean pooling을 고른 근거는 선행 연구(Sun 외, 2025)에서 단어 순서를 섞어도 작성 모델 분류 정확도가 거의 유지됐다는 결과다. 단어 분포가 주요 신호라면 마지막 토큰 하나보다 모든 토큰의 평균이 적합하다.

**가설.**
- **H1 (추가 학습):** 본체를 얼리고 분류기만 학습할 때보다, LoRA로 일부를 학습하면 val BA가 오를 것이다.
- **H2 (질문 중심화):** 은닉 표현에서도 질문 평균을 빼면 주제 성분이 줄어 크게 오를 것이다.
- **H3 (과적합 대응):** 규제 강화·데이터 증강·R-Drop이 train-val 차이를 줄이고 val을 올릴 것이다.
- **H4 (계층형 헤드):** 오류 대부분이 같은 개발사 형제 모델 사이에서 생기므로, 개발사를 먼저 맞히게 하면 개발사 BA와 모델 BA가 오를 것이다.
- **H5 (앙상블):** 같은 설정의 seed 반복과 구조가 다른 두 설정을 합치면 서로 다른 오류가 상쇄될 것이다.

### 5.3 설정
| 항목 | 값 | 근거 |
| --- | --- | --- |
| 본체 | `Qwen/Qwen3.5-0.8B` (24층: Gated DeltaNet 18 + attention 6, hidden 1024, 약 7.5억) | 선정 이유 3 |
| LoRA | r 16, α 32 (배율 2), dropout 0.05 | 흔히 쓰는 시작값 (비교 안 함) |
| 대상 모듈 | `q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj` | attention·DeltaNet 투영 층 |
| 학습 파라미터 | LoRA 4,915,200개 (0.649%) + 분류 헤드 | |
| 최대 길이 | 384 토큰 | 잘린 글 0% |
| 배치 | 질문 1개의 응답 18개 (1 epoch = 105 스텝) | 중심화에 같은 질문 응답이 함께 있어야 함 |
| 최적화 | AdamW, 학습률 LoRA 2e-4 / 헤드 1e-3, weight decay 0.01 | 새로 만든 헤드는 빠르게, 본체 조정은 작게 (비교 안 함) |
| 스케줄 | warmup 10% + cosine, gradient clip 1.0 | 초반 불안정 방지 (비교 안 함) |
| epoch | **3 고정** | val 최고 epoch을 고르지 않음. 미세조정에서 흔한 짧은 길이이며, 3 epoch에서 train BA 0.98로 학습은 충분 |
| 정밀도·메모리 | fp32 가중치 + fp16 autocast, gradient checkpointing | T4 메모리 |
| 학습 시간 | 설정 1회 약 66~72분 (T4), 최종 6개 약 7시간 | |

LoRA r·학습률·epoch 수는 비교하지 않았다. 과적합과 직접 관련된 설정(규제·증강·R-Drop)과 기법(중심화·계층형 헤드)만 한 번에 하나씩 비교했다.

### 5.4 결과

![C-3](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_qwen_ablation.png?raw=true)

*그림 C-3. Qwen 설정별 val BA(seed 42, epoch 3)와 train BA. 빨간 막대는 채택하지 않은 과적합 대응(V1 규제 강화, V2 문장 자르기 증강).*

| ID | 바꾼 것 | 질문 묶음 | val BA | 개발사 BA | train BA | 판단 |
| --- | --- | :---: | ---: | ---: | ---: | --- |
| Q1 | 동결 본체 + 헤드 | | 0.237 | 0.467 | 1.000 | 출발점 |
| Q1b | Q1 + 질문 중심화 | ✓ | 0.437 | 0.650 | 미기록 | 참고 |
| Q2 | + LoRA | | 0.328 | 0.554 | 0.866 | 채택, **응답 단독 최종** |
| Q3 | Q2 + 질문 중심화 | ✓ | 0.482 | 0.682 | 0.984 | 채택 |
| V1 | Q3 + 규제 강화 (label smoothing 0.1, LoRA dropout 0.1, wd 0.05) | ✓ | 0.472 | 0.635 | 0.993 | 미채택 |
| V2 | Q3 + 문장 자르기 증강 | ✓ | 0.470 | 0.671 | 0.950 | 미채택 |
| V3 | Q3 + R-Drop | ✓ | 0.492 | 0.686 | 0.985 | 채택 |
| Q4 | V3 + 계층형 헤드 | ✓ | 0.500 | 0.715 | 0.977 | seed 3개 확인 후 채택 |

*표. seed 42, epoch 3. 출처: `docs/experiments/C-qwen-lora.md` 3.3절.*

Q2 → Q3는 학습 배치(질문 1개의 응답 18개), LoRA, 학습률, epoch, seed가 같고 분류기 입력에 $H-\bar H$를 이어 붙인 것만 다르다. 이 때문에 분류기 입력 차원도 1024 → 2048로 커졌다.

![C-4](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_qwen_epochs.png?raw=true)

*그림 C-4. epoch별 val BA(seed 42). Q3·Q4는 epoch 2, V3는 epoch 3이 가장 높았다. 설정마다 최고 epoch이 달라 val로 고르지 않고 미리 정한 epoch 3으로 모두 비교했다.*

![C-5](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_qwen_seeds.png?raw=true)

*그림 C-5. V3와 Q4의 seed별 val BA. seed 42 하나로는 Q4가 +0.8%p라 채택 기준(+1%p)에 못 미쳤지만, seed 3개 평균으로는 +1.9%p였다.*

| 모델 | seed 42 | seed 43 | seed 44 | val BA | 개발사 BA | 형제 정확도 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 | 0.492 | 0.480 | 0.482 | 0.485 ± 0.007 | 0.684 | 0.579 | 0.176 |
| Q4 | 0.500 | 0.492 | 0.518 | 0.503 ± 0.013 | 0.701 | 0.579 | 0.171 |
| V3_s + Q4_s (팀 앙상블의 C 모델) | | | | 0.513 ± 0.030 | 0.694 | 0.597 | 0.120 |

*표. 개발사 BA·형제 정확도·ECE는 seed별 값의 평균. 출처: `results/c_report/c_val_seedwise_summary.csv`.*

| 조합 (val) | BA | 개발사 BA | 형제 정확도 | LogLoss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 seed 42 | 0.492 | 0.686 | 0.579 | 1.543 | 0.169 |
| V3 × 3 seed | 0.513 | 0.682 | 0.603 | 1.371 | 0.118 |
| Q4 × 3 seed | 0.518 | 0.709 | 0.590 | 1.336 | 0.102 |
| **V3 × 3 + Q4 × 3** | **0.548** | 0.705 | 0.638 | 1.288 | 0.075 |

*표. seed 파일 확률을 평균한 예측의 val 지표. 출처: `docs/experiments/C-qwen-lora.md` 3.3절.*

**test (1회 채점).** 질문 묶음 V3×3 + Q4×3: 0.568 [0.522, 0.611] (seed별 평균 0.519 ± 0.011), 개발사 BA 0.696. 응답 단독 Q2: 0.377 [0.336, 0.420].

**비용.** 설정 하나에 T4 약 70분, 최종 6개 모델에 약 7시간이 들었다. XGBoost는 CPU로 seed 3개에 약 1.5분이었다. 질문 묶음 test 기준 Qwen이 XGBoost보다 +16.9%p 높다.

**체크포인트.** LoRA 어댑터(약 20MB씩)는 깃허브에 올리지 않았다. seed 42는 Kaggle 비공개 데이터셋 `yangseorin/c-assets`와 개인 Google Drive `mlproject/results/`에, seed 43·44는 Kaggle 노트북 `yangseorin/llmnametagging` Version 2 출력에 있다. 복원은 `AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-0.8B').model`에 `PeftModel.from_pretrained(본체, '{run}_lora_ep3')`를 얹고, `{run}_head_ep3.pt`를 `FlatHead`/`HierHead`에 불러온다. 저장한 어댑터로 val을 다시 예측하면 8개 중 7개는 학습 당시 예측과 100%, 1개는 99.7%(396개 중 1개) 일치했다.

### 5.5 가설 검증
| 가설 | 결과 | 판정 |
| --- | --- | --- |
| H1 추가 학습 | 동결 0.237 → LoRA 0.328 (+9.1%p), train 1.000 → 0.866 | ✅ 지지. 동결 표현에 분류기만 붙이면 train을 외우고, LoRA는 덜 외우면서 val이 올랐다 |
| H2 질문 중심화 | 0.328 → 0.482 (+15.4%p). 동결 상태에서도 0.237 → 0.437 | ✅ 지지. 팀 8개 모델 중 개선폭이 가장 컸다 |
| H3 과적합 대응 | 규제 강화 0.472, 증강 0.470 (모두 하락), R-Drop 0.492 (+1.0%p) | 🔺 부분 지지. 규제는 필요한 패턴까지 막고, 문장 자르기는 글 전체의 문체 흐름을 깨는 것으로 해석했다(검증하지 않은 가설) |
| H4 계층형 헤드 | 모델 BA +1.9%p(seed 평균), 개발사 BA 0.684 → 0.701, 형제 정확도 0.579 → 0.579 | 🔺 부분 지지. 개발사 구분은 좋아졌지만 **형제 구분은 그대로**였다 |
| H5 앙상블 | V3 seed 42 0.492 → V3×3 + Q4×3 0.548 (+5.6%p) | ✅ 지지. seed 평균 약 +2%p, 구조가 다른 두 설정 결합 약 +3%p |

**과적합.** 최종 설정도 train BA 0.98 대 val 0.48~0.50이다. 학습 파라미터 약 490만 개에 학습 표본이 1,889개라 외울 여지가 크다. 규제·증강으로 줄지 않았으므로 근본 원인은 데이터 양으로 본다.

---

## 6. 팀 앙상블과 test 채점 (초안 7절에 추가·수정)

**C 자체 최종안과 팀 앙상블의 관계.** 팀 앙상블 전 C는 Qwen 6개 평균 × 0.8 + XGBoost × 0.2를 최종안으로 정했다(가중치 0.8/0.9/1.0 중 val BA로 선택, val 0.551, V3 seed 42 대비 +5.8%p [3.0, 8.3]). 팀 앙상블에서는 이 파일을 쓰지 않고 개별 파일만 썼다. 이 파일을 XGBoost와 함께 넣으면 XGBoost가 두 번 들어가고, 가중치를 val로 골라 val에 맞춘 선택이 한 번 더 들어가기 때문이다(질문함 Q-10 결정 3).

**사전 고정과 교차 확인.** 후보, 파일 이름·원본 커밋, 결합 방법, 선택 규칙을 test 전에 질문함 Q-13에 기록했고(main `d35a372`), 채점 코드도 test 전에 커밋했다(`seorin` `f9f3c14`). C와 D가 같은 파일로 각자 계산해 val 값이 소수 넷째 자리까지 같음을 확인했다. 이 과정에서 같은 이름의 11월 DeBERTa 파일을 읽은 C 쪽 오류를 찾아 test 전에 고쳤고, test 파일이 없는 SVM 설정(`combined_C10`)을 test 파일이 있는 B 최종 설정(`combined_C0.1`)으로 바꿨다. 최종 선택은 바뀌지 않았다.

**순위 평균 (초안 수치 교체).** 질문 묶음 전체 평균 0.526 → 0.466, 응답 단독 전체 평균 0.379 → 0.364 (val, seed별 평균, 출처 `results/c_report/c_rank_vs_prob_val.csv`).

![C-6](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_company_team_test.png?raw=true)

*그림 C-6. 최종 팀 앙상블(질문 묶음 상위 3개)의 test 개발사 혼동행렬. ZAI → Anthropic(23/46), Moonshot → OpenAI(12/23), Qwen → OpenAI(9/23)이 주요 오류다. 이미 1회 채점한 결과의 분석이며 선택에는 쓰지 않았다.*

---

## 7. 오류 분석 (초안 6절 `[작성 필요: 오류 패턴]`)

![C-7](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_company_xgb_val.png?raw=true)
![C-8](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_company_qwen_val.png?raw=true)

*그림 C-7·C-8. val 개발사 혼동행렬. 위 XGBoost, 아래 Qwen(V3×3 + Q4×3). ZAI → Anthropic이 XGBoost 27/44에서 Qwen 20/44로 줄었지만 여전히 가장 큰 오류다. Google·OpenAI는 거의 다 맞힌다.*

![C-9](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_model_qwen_val.png?raw=true)

*그림 C-9. Qwen(V3×3 + Q4×3) val 18개 모델 혼동행렬(클래스당 22개). 오류가 대각선 주변의 같은 개발사 블록에 몰린다.*

- **형제 모델.** gemini-3.7-flash → gemini-3.8-flash가 XGBoost에서 가장 많이 혼동된 쌍(10/22)이고 Qwen 최종 앙상블에서도 많았다(6/22). Qwen에서 가장 많은 쌍은 gpt-5.6-terra → gpt-5.6-luna(7/22)로, gpt-5.6 형제 셋이 서로 자주 섞였다.
- **개발사 간.** ZAI(GLM)가 Anthropic으로, 모델이 1개뿐인 Moonshot·Qwen이 OpenAI로 끌려간다. 모델 수가 많은 개발사는 확률을 합칠 때 유리하다. B의 관찰(아포스트로피·대시 습관이 GLM과 Claude에서 비슷함)과 같은 방향이다.
- **확신이 높은 오류 사례.** gemini-3.6-flash → gemini-3.1-pro-preview(확률 0.86), kimi-k3 → gpt-5.5(0.78), gemini-3.7-flash → gemini-3.8-flash(0.79), XGBoost의 claude-fable-5 → glm-5.3-flash(0.85). 원인은 관찰에 따른 가설이며 확인 실험은 하지 않았다.
- **두 모델의 차이.** XGBoost와 Qwen은 같은 개발사 쌍에서 함께 틀리는 경향이 있었다. 그래서 질문 묶음 트랙에서 앙상블 이득이 작았던 것으로 보지만, 오류 겹침을 정량 분석하지는 않았다.

---

## 8. 구현 코드 설명 (초안 9절 `[작성 필요: B·C]`)

| 파일 (`seorin` 브랜치) | 역할 |
| --- | --- |
| `eval/evaluate.py` (main 공통) | 지표, 예측 파일 검사, 질문 단위 bootstrap, test 보호 (2부 2.1) |
| `eval/baseline_tfidf.ipynb` (`eval/baseline-v2` 브랜치) | 팀 기준선 학습·예측 |
| `experiments/run_xgb_official.py` | XGBoost 설정 탐색 (단계 1~5) |
| `experiments/cv.py`, `bfeat.py` | train 내부 질문 단위 5-fold |
| `notebooks/kaggle_version2/llmnametagging.ipynb` | Qwen 학습 (`train_run`), V3·Q4 seed 43·44 |
| `notebooks/kaggle_session_2026-11-18/llmnametagging.ipynb` | XGBoost 최종 재학습(셀 B), 저장한 어댑터로 val 재확인·test 예측(셀 C), 정답 없는 `test_nolabel.csv` 생성 |
| `notebooks/kaggle_session_2026-11-18_xgb_seed/llmnametagging.ipynb` | XGBoost seed별 val·test 예측 |
| `experiments/team_ensemble.py` | 팀 앙상블·test 1회 채점 (`--val-only`로 val만 확인) |
| `experiments/c_report_figures.py` | 보고서 그림 9개·보조 수치 |

**Qwen 학습 흐름 (`train_run`).** 질문 하나의 응답 18개 → 토크나이저(최대 384) → Qwen + LoRA → mean pooling $H$ → $[H; H-\bar H]$ → 헤드(일반형·계층형) → 교차 엔트로피(+R-Drop, +개발사 보조 손실) → LoRA·헤드만 갱신. 예측(`predict`)도 질문별로 묶어서 한다.

**XGBoost 흐름.** 글 → 문체 32 + 기능어 99 + 문자 SVD 100 (train에만 학습) → 같은 질문 평균 빼기 → `XGBClassifier` (val 조기 종료) → seed 3개 확률.

**팀 앙상블 흐름 (`team_ensemble.py`).** 고정 커밋에서 예측 파일 85개를 읽어 형식 검사 → 트랙별로 seed마다 후보를 결합해 val로 선택 → 후보 전체를 test로 1회 채점 → 결과·입력 목록(md5)·선택 기록·최종 예측 저장.

---

## 9. 한계 (초안 한계 절에 추가)

- XGBoost 조기 종료에 val을 써서 val 점수가 약간 낙관적일 수 있다. 중심화 효과는 조기 종료 없이(트리 300개 고정) train 내부 5-fold로 따로 확인했다.
- XGBoost의 질문 중심화 전 설정은 test 예측 파일이 없어, 응답 단독 트랙 앙상블과 test 전후 비교에서 빠졌다.
- Qwen의 LoRA r·학습률·epoch 수는 비교하지 않았다. Q2 → Q3 비교는 seed 42 한 번이며 분류기 입력 차원도 함께 바뀌었다.
- Qwen seed 42는 Colab에서, 43·44는 Kaggle에서 학습해 환경이 다르고, seed 42 Colab 노트북 원본은 보관하지 않았다.
- 계층형 헤드는 개발사 구분을 높였지만 형제 정확도는 바꾸지 못했다. 최종 앙상블의 test 형제 정확도도 0.654로, 형제 모델 구분이 남은 과제다.

---

## 10. 제출 코드 관련 확인 필요 (통합 담당자 메모, 본문 제외)

공지에 따르면 채점자가 코드를 실행했을 때 에러 없이 돌아가야 한다. C 코드 중 다음은 그대로는 다른 환경에서 실행되지 않는다. 원본은 고치지 않았으며, 처리 방식(실행 안내만 쓸지, 경로를 바꾼 사본을 따로 둘지)은 팀이 정해야 한다.
- `run_xgb_official.py`·`cv.py`·`bfeat.py`: 개인 업로드 경로와 `official_eval` 모듈 기준
- `team_ensemble.py`: 예측 파일을 git 커밋에서 직접 읽음 (git 기록이 없는 zip에서는 실행 불가)
- Kaggle 노트북: Kaggle 입력 데이터셋(`yangseorin/dataset`, `evaluate`, `stylometry`, `c-assets`, `test-predict`) 연결이 필요
