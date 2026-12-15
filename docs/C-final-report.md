# 최종 보고서 C 담당 초안: 평가 지표·XGBoost·Qwen + LoRA·팀 앙상블

> 상태: 보고서 통합용 초안 · 담당: 양서린(C) · 작성: 2026-12-15 · C/Claude

기존 실행 기록(C 결과 문서, Kaggle 노트북 원본)과 12/15 팀 앙상블·test 1회 채점 결과를 바탕으로 쓴 원고다. 새 학습은 하지 않았다. 그림 9개와 보조 수치는 학습 없이 기록·예측 파일에서 만들었다(`seorin` `c061ab4`). 본문은 D 초안(`haram` `Claude outputs/final_report.tex`)의 해당 절에 옮겨 쓰는 것을 전제로 하며, 이 Markdown 자체는 제출용 PDF가 아니다. 초안과 다른 숫자는 10절에 모았다.

그림 링크는 `seorin` 브랜치 `results/c_report/`의 PNG다. 그림 안 글자는 영어이고, 캡션은 아래 한국어를 쓴다.

---

## 1. 실행 환경과 라이브러리 버전 (보고서 1절 C 몫)

| 단계 | 실행 위치 | 버전 | 근거 |
| --- | --- | --- | --- |
| XGBoost 탐색 (설정 비교, 5-fold) | Linux CPU | Python 3.13.18, xgboost 3.4.1, scikit-learn 1.9.1, SciPy 1.18.1 | [C-xgboost](experiments/C-xgboost.md) 1절 |
| XGBoost 최종 seed별 예측 | Kaggle (GPU T4 세션, 학습은 CPU) | Python 3.13.18, xgboost 3.4.1, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3 | `seorin` `notebooks/kaggle_session_2026-11-18_xgb_seed/` 셀 11 출력 |
| Qwen + LoRA 학습 | seed 42: Colab T4 / seed 43·44: Kaggle T4 | Python 3.13.16, torch 2.11.0+cu130, transformers 5.23.0, peft 0.21.3, accelerate 1.16.0, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.3.3 (2026-11-18 Kaggle 세션에서 확인) | `seorin` `notebooks/kaggle_session_2026-11-18/` 마지막 셀 |
| 팀 앙상블·test 채점, 보고서 그림 | Linux CPU | Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, SciPy 1.16.3, matplotlib 3.10.0 | [팀 앙상블 결과](experiments/team-ensemble.md) 5절 |

**주의 (재현성):**
- Qwen 노트북은 실행할 때마다 `pip install -U transformers peft accelerate flash-linear-attention`으로 최신 버전을 설치했다. 표의 버전은 2026-11-18 세션에서 확인한 값이며, seed 42(Colab) 학습 당시 버전과 `flash-linear-attention` 버전은 기록하지 않았다.
- XGBoost는 같은 라이브러리 버전이라도 **하드웨어에 따라 조기 종료 지점이 달라졌다.** Kaggle에서 가속기를 끈 CPU 전용 세션은 트리 수가 660/629로 달라졌고, GPU T4 세션(학습은 CPU)에서는 기존과 같은 627/621/538이 재현됐다(같은 노트북 셀 10·12). 원인은 CPU 종류에 따른 부동소수점 누적 순서 차이로 추정한다.
- Qwen은 같은 seed로 다시 학습해도 GPU 연산 차이로 val BA가 조금 달랐다(V3 seed 44: 0.4848 → 0.4823). 저장한 어댑터로 다시 예측하면 8개 중 7개가 학습 당시 예측과 100% 같았고, 1개는 99.7%였다.

**C 재현용 설치 (예시):**
```bash
pip install xgboost==3.4.1 scikit-learn==1.6.1 numpy==2.1.3 pandas==2.3.3 scipy==1.16.3 matplotlib==3.10.0
pip install torch==2.11.0 transformers==5.23.0 peft==0.21.3 accelerate==1.16.0 flash-linear-attention   # Qwen (GPU)
```

---

## 2. 평가 방법 (보고서 4절, C 담당 공통 평가 코드)

공통 평가 코드 `eval/evaluate.py`는 네 명이 같은 기준으로 성능을 재도록 C가 만들었다. 각자 `id` + 18개 클래스 확률(알파벳순) 형식의 예측 파일만 내면, 같은 코드가 형식 검사부터 지표·신뢰구간까지 계산한다.

### 2.1 주 지표: 18개 모델 Balanced Accuracy
클래스마다 재현율을 구해 평균한 값이다. 특정 모델만 잘 맞혀도 점수가 오르지 않아, 18개 모델을 같은 비중으로 평가한다. val·test는 모델마다 22·23개로 같아서 모델 단위에서는 BA와 Accuracy가 같다. 그래도 BA로 통일한 이유는 **개발사 단위**에서 불균형이 크기 때문이다(Anthropic·OpenAI 5개, Qwen·Moonshot 1개). 개발사 BA는 18개 확률을 개발사별로 더한 뒤 6클래스로 계산한다(`company_BA`). 1위 모델의 개발사를 쓰는 방식(`company_BA_argmax`)과는 구분해 적는다.

### 2.2 형제 정확도
개발사를 맞힌 응답 중 모델까지 맞힌 비율이다(모델이 1개뿐인 개발사 제외). 이 문제의 핵심 난제인 "같은 회사 버전 구분"만 따로 본다.

### 2.3 질문 단위 bootstrap
같은 질문의 응답 18개는 주제가 같아 서로 독립이 아니다. 그래서 응답 단위가 아니라 **질문 단위로** 복원추출(1,000회)해 신뢰구간을 구한다. 두 설정을 비교할 때는 같은 질문끼리 짝지은 paired bootstrap으로 차이의 신뢰구간을 구하고, 하한이 0보다 클 때만 개선으로 판정한다. val은 질문 22개뿐이라 단독 신뢰구간 폭이 약 0.10이며, 짝지은 비교가 필요했다.

### 2.4 test 보호 장치
`load_run(..., split='test')`는 `open_test=True`를 명시해야만 test를 연다. 각자는 test 예측 파일만 저장하고, 모든 후보와 규칙을 고정한 뒤 C가 한 번에 1회 채점했다(6절).

---

## 3. 질문 중심화의 발견 과정 (보고서 3.4절에 덧붙일 내용)

1. **데이터 구조:** 질문마다 18개 모델이 1개씩 답했다.
2. **첫 신호 (11/9~11):** 기준선(문자 TF-IDF + LR)에 같은 질문 안에서 18개 모델을 1:1로 배정하는 헝가리안 후처리를 적용하자 val BA가 0.290 → 0.404로 올랐다. 같은 질문끼리 비교하는 정보가 강하다는 신호였다. 다만 후처리라서 주 지표에서는 뺐다.
3. **착안:** Qwen 설계를 시작하면서, B의 EDA에 있던 질문별 평균 보정 분석을 모델 **입력 단계**에 적용하자는 아이디어로 정리했다.
4. **고전 모델에서 먼저 확인:** XGBoost 0.258 → 0.379(중심화 특징만 넣은 첫 확인), 기준선 LR 0.290 → 0.348. Qwen 학습 전이다.
5. **train 내부 5-fold로 재확인:** XGBoost 0.294 ± 0.025 → 0.344 ± 0.010. fold마다 TF-IDF·SVD를 그 fold의 train에서 다시 학습했다.
6. **Qwen에 적용 (11/15~16):** Q2 → Q3, +15.4%p. 이후 팀 전체가 같은 규칙으로 적용했다(질문함 Q-10·Q-11).

---

## 4. XGBoost (보고서 5.5절)

### 4.1 이론
부스팅은 트리를 한 그루씩 **순차적으로** 더하면서, 새 트리가 지금까지 모델의 오차(손실의 기울기)를 줄이도록 학습한다. 다중 분류에서는 18개 클래스의 softmax 교차 엔트로피를 손실로 쓰고, 라운드마다 클래스별 트리를 하나씩 추가한다. XGBoost는 2차 근사(기울기·헤시안)로 분기 이득을 계산하고, 잎 가중치에 L2 규제(`reg_lambda`)와 잎 최소 가중치(`min_child_weight`)를 둔다.

Random Forest가 서로 독립인 깊은 트리를 **평균해 분산**을 줄이는 것과 달리, 부스팅은 얕은 트리를 **쌓아 편향**을 줄인다. 그래서 트리 수가 늘수록 train을 계속 맞추게 되어 과적합에 취약하다. 이 때문에 깊이 제한, 학습률(축소), 행·열 표본 추출, 조기 종료가 중요하다.

### 4.2 입력 특징 (231개)
| 묶음 | 개수 | 설명 |
| --- | ---: | --- |
| 문체 | 32 | B 공통 `stylometry.py` (train에서 9개 상수) |
| 기능어 빈도 | 99 | the, of, however 등 주제와 무관한 단어의 비율 |
| 문자 n-gram | 100 | 문자 3~5그램 TF-IDF(min_df 2, 30,000개, sublinear) → TruncatedSVD 100차원 |
| 질문 중심화 | – | 같은 질문 응답 18개의 평균을 빼기 (최종) |

변환기(TF-IDF·SVD·문체 추출기)는 모두 train에만 학습했다. 기능어를 넣은 이유는 주제가 바뀌어도 쓰는 습관이 남는 단어라서다. 문자 n-gram은 철자·구두점 패턴을 담지만 3만 차원은 표본 1,889개에 비해 너무 커서 SVD로 줄였다.

### 4.3 설정과 선택 근거
| 설정 | 값 | 근거 |
| --- | --- | --- |
| `max_depth` | 3 | 깊이 3/6 비교. 깊이 6은 train BA 0.94~0.96으로 과적합 (그림 C-2) |
| `learning_rate` | 0.05 | 0.05/0.1 비교 |
| `min_child_weight`, `reg_lambda` | 5, 10 | 규제 추가로 0.202 → 0.227 (+2.5%p, seed 3개) |
| `subsample`, `colsample_bytree` | 0.8, 0.8 | 흔히 쓰는 값으로 고정 (비교 안 함) |
| `n_estimators` / 조기 종료 | 최대 3,000 / 50라운드 | val mlogloss가 50라운드 연속 나아지지 않으면 중단 → 627/621/538그루 |
| seed | 42, 43, 44 | 확률 평균 |

**채택 규칙:** 한 번에 한 가지만 바꾸고, val BA가 +1%p 이상 오를 때만 채택했다.

### 4.4 결과

![C-1](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_xgb_stages.png?raw=true)

*그림 C-1. XGBoost 단계별 val BA(막대)와 train BA(선). 한 번에 한 가지씩 추가했다. 응답 단독 최종(문자 SVD까지) 0.258에서 질문 중심화를 더하자 0.380으로 가장 크게 올랐다. 출처: [C-xgboost](experiments/C-xgboost.md) 3.3절.*

| 단계 | 추가한 것 | 특징 수 | val BA (seed 평균) | train BA | 트리 수 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 문체 32 (깊이 3, lr 0.05) | 32 | 0.202 | 0.740 | 175 |
| 2 | + 규제 | 32 | 0.227 ± 0.004 | 0.644 | 224 |
| 3 | + 기능어 | 131 | 0.242 | 0.938 | 383 |
| 4 | + 문자 SVD (**응답 단독 최종**) | 231 | 0.258 ± 0.001 | 0.999 | 398 |
| 5 | + 질문 중심화 (**최종**) | 231 | **0.380 ± 0.001** | 1.000 | 538 |

![C-2](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_xgb_depth_lr.png?raw=true)

*그림 C-2. 문체 32개에서 깊이·학습률 비교. 깊이 6은 val이 조금 높았지만(0.227~0.235) train이 0.94~0.96으로 차이가 커서, 깊이 3 + 규제로 고정했다.*

- 최종 설정의 val BA: seed별 0.3788 / 0.3788 / 0.3813 (평균 0.380 ± 0.001), 세 seed 확률 평균 0.3813. 고전 모델 중 seed 사이 흔들림이 가장 작았다.
- 개발사 BA 0.598(seed별 평균), 형제 정확도 0.507, ECE 0.061로 확률이 비교적 정직했다.
- **test (1회 채점):** 0.399 [0.357, 0.437], 개발사 BA 0.592.
- **응답 단독 비교:** val 0.258 → 0.380 (+12.3%p). 응답 단독 설정은 test 예측 파일을 만들지 않아서 test 비교와 응답 단독 트랙 앙상블에서는 빠졌다.

### 4.5 특징 중요도
gain 중요도 합: 문자 SVD 0.496, 기능어 0.339, 문체 32개 0.166. 상위 특징은 `svd9`, `svd2`, `em_dash_per_100_chars`, `mean_word_length`, `punctuation_per_100_chars`다. 하나의 특징보다 여러 철자·기능어 신호에 분산돼 있었다. 대시(—) 사용은 B의 EDA와 SVM 계수에서도 Claude·GLM을 가리키는 특징이었다. 상관된 특징끼리 중요도가 나뉠 수 있어 중요도만으로 원인을 단정하지 않는다.

---

## 5. Qwen + LoRA (보고서 5.6절)

### 5.1 이론
**LoRA:** 사전학습 가중치 $W_0$는 얼리고, 변화량을 저랭크 행렬 두 개의 곱 $\Delta W = BA$ ($B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times k}$, $r\ll d$)로 제한해 그것만 학습한다. 출력은 $W_0x + \frac{\alpha}{r}BAx$다. 행렬 하나당 학습 파라미터가 $d\times k$에서 $r(d+k)$로 줄고, $r$에 정비례한다. $B$를 0으로 초기화해 학습 시작 시점에는 원래 모델과 같다.

이 문제에서 LoRA를 고른 이유는 세 가지다. (1) train이 1,889개뿐이라 7.5억 개를 모두 바꾸면 외워 버릴 위험이 크다. (2) T4 한 장(16GB)으로 학습해야 했다(실제 최대 5.4GB). (3) 사전학습에서 얻은 언어 지식은 유지하고 과제 쪽으로만 조정한다.

**문장 표현:** 마지막 층 hidden state를 토큰 평균(mean pooling)해 글마다 1024차원 벡터 $H$를 만든다. 선행 연구(Sun 외, 2025)에서 단어 순서를 섞어도 작성 모델 분류가 거의 유지됐다는 결과를 근거로, 마지막 토큰 하나보다 글 전체 단어를 고르게 반영하는 평균을 택했다.

**질문 중심화:** 같은 질문 응답 18개를 한 배치로 넣고 $[H ;\, H - \bar H_{\text{질문}}]$ (2048차원)을 분류기에 넣는다. 정답은 쓰지 않는다.

**R-Drop:** 같은 입력을 dropout이 다른 두 번의 순전파로 예측하고, 두 분포의 대칭 KL을 손실에 더한다($\alpha=1.0$). 예측이 dropout에 흔들리지 않게 하는 규제다.

**계층형 헤드:** $p(\text{모델}) = p(\text{개발사}) \times p(\text{모델}\mid\text{개발사})$로 나누고, 개발사 교차 엔트로피에 가중치 0.5를 준 보조 손실을 더한다. 오류 대부분이 같은 개발사 형제 모델 사이에서 생겨서 시도했다.

### 5.2 설정
| 항목 | 값 | 근거 |
| --- | --- | --- |
| 본체 | `Qwen/Qwen3.5-0.8B` (24층: Gated DeltaNet 18 + attention 6, hidden 1024, 약 7.5억) | D 설계, T4 한 장 |
| LoRA | r 16, α 32, dropout 0.05 | 흔히 쓰는 시작값 (비교 안 함) |
| 대상 모듈 | `q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj` | attention·DeltaNet 투영 층 |
| 학습 파라미터 | 4,915,200개 (0.649%) + 분류 헤드 | |
| 최대 길이 | 384 토큰 | 잘린 글 0% |
| 배치 | 질문 1개의 응답 18개 (1 epoch = 105 스텝) | 중심화에 같은 질문 응답이 함께 있어야 함 |
| 최적화 | AdamW, 학습률 LoRA 2e-4 / 헤드 1e-3, weight decay 0.01 | 새로 만든 헤드는 빠르게, 본체는 조금만 (비교 안 함) |
| 스케줄 | warmup 10% + cosine, gradient clip 1.0 | 흔한 안전장치 (비교 안 함) |
| epoch | **3 고정** | val 최고 epoch을 고르지 않음. 3 epoch에서 train BA 0.98로 학습은 충분 |
| 정밀도·메모리 | fp32 가중치 + fp16 autocast, gradient checkpointing | T4 메모리 |
| 학습 시간 | 1회 약 66~72분 (T4) | |

LoRA r·학습률·epoch 수는 비교 실험을 하지 않았다. 과적합과 직접 관련된 설정(규제, 증강, R-Drop)과 기법(중심화, 계층형 헤드)만 한 번에 하나씩 비교했다.

### 5.3 설정 탐색 (한 번에 한 가지씩)

![C-3](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_qwen_ablation.png?raw=true)

*그림 C-3. Qwen 설정별 val BA(seed 42, epoch 3)와 train BA. 빨간 막대는 채택하지 않은 과적합 대응(V1 규제 강화, V2 문장 자르기 증강). 출처: [C-qwen-lora](experiments/C-qwen-lora.md) 3.3절.*

| ID | 바꾼 것 | 질문 묶음 | val BA | 개발사 BA | train BA | 판단 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Q1 | 동결 본체 + 헤드 | – | 0.237 | 0.467 | 1.000 | 출발점 |
| Q1b | Q1 + 질문 중심화 | ✓ | 0.437 | 0.650 | 미기록 | 동결 상태에서도 +20%p |
| Q2 | + LoRA | – | 0.328 | 0.554 | 0.866 | 채택, **응답 단독 최종** |
| Q3 | Q2 + 질문 중심화 | ✓ | 0.482 | 0.682 | 0.984 | 채택 (+15.4%p) |
| V1 | Q3 + 규제 강화 (label smoothing 0.1, LoRA dropout 0.1, wd 0.05) | ✓ | 0.472 | 0.635 | 0.993 | 미채택 |
| V2 | Q3 + 문장 자르기 증강 | ✓ | 0.470 | 0.671 | 0.950 | 미채택 |
| V3 | Q3 + R-Drop | ✓ | 0.492 | 0.686 | 0.985 | 채택 (+1.0%p) |
| Q4 | V3 + 계층형 헤드 | ✓ | 0.500 | 0.715 | 0.977 | seed 1개로는 +0.8%p라 보류 → seed 3개에서 채택 |

- **Q2 → Q3는 중심화만 다르다.** 학습 배치(질문 1개의 응답 18개), LoRA, 학습률, epoch, seed가 같고 분류기 입력에 $H-\bar H$를 이어 붙인 것만 다르다. 이 때문에 분류기 입력 차원도 1024 → 2048로 커졌다. seed 42 한 번의 비교다.
- **과적합:** train 0.98 대 val 0.48. 규제 강화와 증강은 오히려 val을 낮췄고 R-Drop만 소폭 올렸다. 규제는 필요한 패턴까지 막고, 문장 자르기는 글 전체의 문체 흐름을 깨는 것으로 해석했다(검증하지 않은 가설).

![C-4](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_qwen_epochs.png?raw=true)

*그림 C-4. epoch별 val BA(seed 42). Q3·Q4는 epoch 2가 가장 높았고 V3는 epoch 3이 가장 높았다. 설정마다 최고 epoch이 달라, val로 고르지 않고 미리 정한 epoch 3으로 모두 비교했다.*

### 5.4 seed 반복

![C-5](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_qwen_seeds.png?raw=true)

*그림 C-5. V3와 Q4의 seed별 val BA. seed 42 하나로는 Q4가 +0.8%p라 채택 기준(+1%p)에 못 미쳤지만, seed 3개 평균으로는 +1.9%p였다. seed 1개로 내린 결론이 바뀐 실제 사례다.*

| 모델 | seed 42 | seed 43 | seed 44 | 평균 ± 표준편차 | 개발사 BA | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 | 0.492 | 0.480 | 0.482 | 0.485 ± 0.007 | 0.684 | 0.176 |
| Q4 | 0.500 | 0.492 | 0.518 | 0.503 ± 0.013 | 0.701 | 0.171 |
| V3_s + Q4_s (팀 앙상블에 쓴 C 모델) | | | | 0.513 ± 0.030 | 0.694 | 0.120 |

개발사 BA·ECE는 seed별 값의 평균이다(`results/c_report/c_val_seedwise_summary.csv`).

### 5.5 결과
- **질문 묶음 (V3×3 + Q4×3):** val 0.548(seed 파일 6개를 모두 평균), test **0.568** [0.522, 0.611], test 개발사 BA 0.696. 단일 모델 계열 중 val·test 모두 가장 높다.
- **응답 단독 (Q2):** val 0.328, test 0.377 [0.336, 0.420].
- **앙상블 효과:** V3 seed 42 단독 0.492 → V3×3 + Q4×3 0.548 (+5.6%p). seed 평균으로 약 +2%p, 구조가 다른 V3·Q4를 합쳐 약 +3%p가 더해졌다.
- **비용:** 설정 하나당 T4 약 70분, 최종 6개 모델 약 7시간. XGBoost는 CPU로 seed 3개에 약 1.5분이었다. 질문 묶음 test 기준 Qwen이 XGBoost보다 +16.9%p 높다.

---

## 6. 팀 앙상블과 test 1회 채점 (보고서 7절)

전체 내용은 [팀 앙상블 결과](experiments/team-ensemble.md)에 있다. 보고서에 쓸 요점은 다음과 같다.

1. **사전 고정:** 후보(개인 모델 / 고전·심화·전체 평균 / 상위 3개), 파일 이름·원본 커밋, 결합 방법, 선택 규칙을 test 전에 질문함 Q-13에 기록했다(main `d35a372`). 채점 코드도 test 전에 커밋했다(`seorin` `f9f3c14`).
2. **교차 확인:** C와 D가 같은 파일로 각자 계산해 val 값이 소수 넷째 자리까지 같음을 확인했다. 이 과정에서 C 쪽 DeBERTa seed 42 파일 오류(같은 이름의 11월 파일)를 test 전에 고쳤다.
3. **결과:** 질문 묶음 상위 3개(Qwen·LR·DeBERTa) test **0.560** [0.522, 0.599], 응답 단독 상위 3개(ModernBERT·LR·Qwen Q2) **0.418** [0.370, 0.471].
4. **확률 평균 vs 순위 평균 (Q-13 확정 구성, val, seed별):** 질문 묶음 전체 평균 0.526 → 0.466, 응답 단독 전체 평균 0.379 → 0.364. 확률 크기 정보를 버리는 손해가 보정 불균형을 고치는 이득보다 커서, 단순 확률 평균을 유지했다(`results/c_report/c_rank_vs_prob_val.csv`).

![C-6](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_company_team_test.png?raw=true)

*그림 C-6. 최종 팀 앙상블(질문 묶음 상위 3개)의 test 개발사 혼동행렬. ZAI → Anthropic(23/46), Moonshot → OpenAI(12/23), Qwen → OpenAI(9/23)이 주요 오류다. 이미 1회 채점한 결과를 분석한 것이며 선택에는 쓰지 않았다.*

---

## 7. 오류 분석 (C 모델)

![C-7](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_company_xgb_val.png?raw=true)
![C-8](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_company_qwen_val.png?raw=true)

*그림 C-7·C-8. val 개발사 혼동행렬. 왼쪽 XGBoost, 오른쪽 Qwen(V3×3+Q4×3). ZAI → Anthropic이 XGBoost 27/44에서 Qwen 20/44로 줄었지만 여전히 가장 큰 오류다. Google·OpenAI는 거의 다 맞힌다.*

![C-9](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/c061ab4/results/c_report/fig_cm_model_qwen_val.png?raw=true)

*그림 C-9. Qwen(V3×3+Q4×3) val 18개 모델 혼동행렬(클래스당 22개). 오류가 대각선 주변의 같은 개발사 블록에 몰린다.*

- **형제 모델:** gemini-3.7-flash → gemini-3.8-flash가 XGBoost에서 가장 많이 혼동된 쌍(10/22)이고, Qwen 최종 앙상블에서도 많이 섞였다(6/22). Qwen에서 가장 많은 쌍은 gpt-5.6-terra → gpt-5.6-luna(7/22)로, gpt-5.6 형제 셋이 서로 자주 섞였다(출처: C 결과 문서 4.1절).
- **개발사 간:** ZAI(GLM)가 Anthropic으로, 모델이 1개뿐인 Moonshot·Qwen이 OpenAI로 끌려간다. B의 관찰(아포스트로피·대시 습관이 GLM과 Claude에서 비슷함)과 같은 방향이다.
- **대표 사례:** kimi-k3 → gpt-5.5 (확률 0.78), gemini-3.7-flash → gemini-3.8-flash (0.79), claude-fable-5 → glm-5.3-flash (XGBoost 0.85). 원인은 관찰에 따른 가설이다.

---

## 8. 한계 (C 몫)

- XGBoost 조기 종료에 val을 써서 val 점수가 약간 낙관적일 수 있다. 5-fold 교차검증(트리 300개 고정)으로 중심화 효과만 따로 재확인했다.
- XGBoost 응답 단독 설정은 test 예측 파일이 없어 응답 단독 트랙 앙상블에서 빠졌다.
- Qwen의 LoRA r·학습률·epoch 수는 비교하지 않았다. Q2 → Q3 비교는 seed 42 한 번이며, 중심화와 함께 분류기 입력 차원(1024 → 2048)도 바뀌었다.
- 질문 중심화는 같은 질문의 응답 묶음이 함께 있을 때만 쓸 수 있다.
- 형제 모델 구분이 남는다. 최종 앙상블 test 형제 정확도 0.654.

---

## 9. 코드 흐름과 근거 (보고서 9절)

| 파일 (`seorin` 브랜치) | 역할 | 실행 |
| --- | --- | --- |
| `eval/evaluate.py` (main 공통) | 지표, 예측 파일 검사, 질문 단위 bootstrap, test 보호 | 다른 코드에서 불러 씀 |
| `experiments/run_xgb_official.py` | XGBoost 설정 탐색(단계 1~5) | ⚠️ 개인 경로·`official_eval` 모듈 기준 원본 |
| `experiments/cv.py`, `bfeat.py` | train 내부 질문 단위 5-fold | ⚠️ 같은 원본 |
| `notebooks/kaggle_version2/llmnametagging.ipynb` | Qwen V3·Q4 seed 43·44 학습 (`train_run`) | Kaggle T4 |
| `notebooks/kaggle_session_2026-11-18/llmnametagging.ipynb` | XGBoost 최종 재학습(셀 B), Qwen 어댑터로 val 재확인·test 예측(셀 C) | Kaggle T4 |
| `notebooks/kaggle_session_2026-11-18_xgb_seed/llmnametagging.ipynb` | XGBoost seed별 val·test 예측 (Q-10 결정 4) | Kaggle T4 세션 |
| `experiments/team_ensemble.py` | 팀 앙상블·test 1회 채점 | `python experiments/team_ensemble.py --val-only` → 인자 없이 test |
| `experiments/c_report_figures.py` | 이 문서의 그림 9개·보조 수치 | `python experiments/c_report_figures.py` |

**Qwen 학습 코드 흐름 (`train_run`):** 질문 하나의 응답 18개 → 토크나이저(384) → Qwen + LoRA → mean pooling $H$ → $[H; H-\bar H]$ → 헤드(일반형/계층형) → 교차 엔트로피(+R-Drop, +개발사 보조 손실) → LoRA·헤드만 업데이트. 예측(`predict`)도 질문별로 묶어서 한다.

**XGBoost 흐름:** 글 → 문체 32 + 기능어 99 + 문자 SVD 100 (train에만 fit) → 질문 평균 빼기 → `XGBClassifier` (val 조기 종료) → seed 3개 확률.

---

## 10. 통합 담당자 확인 메모 (제출 본문에서 제외)

D 초안(`haram` `2b7a90a`)과 Q-13·채점 결과를 대조해 찾은 수정 필요 사항이다.

| # | 초안 위치 | 지금 | 바꿀 내용 | 근거 |
| --- | --- | --- | --- | --- |
| 1 | 초록 | 개선폭 "+0.039에서 +0.175" | **"+0.039에서 +0.154"** (Qwen은 중심화만 다른 Q2 → Q3) | 6절 관찰 1과 맞춤 |
| 2 | 6절 "표에 쓴 설정" | Linear SVM `combined_C10` | **`combined_C0.1`** (표 값 0.301과 일치, test 파일 있음) | Q-13 |
| 3 | 6절 "표에 쓴 설정" | Qwen LoRA `Q4_hier` | **`V3`+`Q4_hier` (seed마다 평균)** (표 값 0.513과 일치) | Q-10 결정 3, Q-13 |
| 4 | 7절 "순위 평균" | 0.531 → 0.471, 0.382 → 0.370 | **0.526 → 0.466, 0.379 → 0.364** | 기존 값은 C를 Q4만, SVM을 C10으로 넣은 구성 (6절 4번) |
| 5 | 한계 | "응답 단독 트랙의 성능(최고 0.3822)" | **"응답 단독 트랙 최종 val 0.385, test 0.418"** | 0.3822는 SVM C10 구성의 전체 평균 |
| 6 | 9절 저장소 구조 | `evaluate.py` | **`eval/evaluate.py`** (공통 평가 코드 위치) | main 저장소 |
| 7 | 5.5 XGBoost `[작성 필요]` | 응답 단독 예측 파일 없음 | 이 문서 4.4절: val 0.258 → 0.380 비교로 채움, test 비교는 없음을 명시 | C-xgboost 3.3절 |
| 8 | 5.6 Qwen 결과 표 | Q2·Q3·V3·Q4만 | Q1·Q1b·V1·V2 포함한 이 문서 5.3절 표로 교체 권장 | C-qwen-lora 3.3절 |
| 9 | 1절 공통 "Python 3.13.16" | | XGBoost seed별 예측·앙상블은 **3.13.18** | 이 문서 1절 |

**제출 코드 확인 필요 (C):** `run_xgb_official.py`·`cv.py`·`bfeat.py`는 개인 경로와 `official_eval` 모듈 기준 원본이라 그대로는 다른 환경에서 실행되지 않는다. `team_ensemble.py`는 예측 파일을 git 커밋에서 읽어서 git 기록 없이 받은 zip에서는 실행되지 않는다. 원본은 고치지 않았다. 제출용 처리 방식(실행 안내만 쓸지, 경로를 바꾼 사본을 따로 둘지)은 팀이 정해야 한다.
