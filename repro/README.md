# C 담당 재현 안내 (XGBoost, 팀 앙상블, test 채점)

담당: 양서린(C) · 작성: 2026-12-15

이 폴더와 `experiments/repro/`는 C가 실행한 원본 코드를 **다른 컴퓨터에서 그대로 재현**할 수 있게 만든 것이다. 원본 코드는 고치지 않았고, 재현용 사본은 파일 경로와 입력을 읽는 위치만 바꿨다. 각 사본 맨 위에 무엇을 바꿨는지 적어 두었다.

## 1. 환경

- Python 3.13 (확인한 버전 3.13.18), CPU만 필요 (시간은 CPU 4코어 기준)
- 설치 (저장소 최상위 폴더에서)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install numpy==2.1.3 pandas==2.3.3 scikit-learn==1.6.1 scipy==1.16.3 xgboost==3.4.1 matplotlib==3.10.0
```

모든 명령은 **저장소 최상위 폴더**에서 실행한다. 데이터는 `data/split/`(A 공통 분할), 문체 특징은 `features/stylometry.py`, 평가는 `eval/evaluate.py`를 쓴다.

## 2. 실행 순서와 기대 결과

| 순서 | 명령 | 하는 일 | 시간 | 기대 결과 |
| --- | --- | --- | --- | --- |
| 1 | `python experiments/repro/xgb_explore.py` | XGBoost 설정 탐색 (단계 1~5) | 약 4분 | val BA 0.202, 0.210, 0.227, 0.235, 0.227, 0.242, 0.237, 0.258, 0.380 |
| 2 | `python experiments/repro/xgb_cv.py` | train 내부 질문 단위 5-fold | 약 3분 | 중심화 없음 0.294 ± 0.025, 중심화 0.344 ± 0.010 |
| 3 | `python experiments/repro/xgb_final.py` | XGBoost 최종 모델 seed별 val·test 예측 | 약 1.5분 | 트리 627 / 621 / 538, val BA 0.3788 / 0.3788 / 0.3813, `preds/val_C_XGB_seed*.csv`, `preds/test_C_XGB_seed*.csv` 6개 |
| 4 | `python experiments/repro/team_ensemble_files.py --val-only` | 팀 앙상블 후보를 val로 선택 (test 안 엶) | 약 10초 | 질문 묶음 `top3 = ['C_Qwen', 'D_LR', 'A_DeBERTa']`, 응답 단독 `top3 = ['B_ModernBERT', 'D_LR', 'C_Qwen_Q2']` |
| 5 | `python experiments/repro/team_ensemble_files.py` | 후보 전체 test 1회 채점 | 약 10초 | 질문 묶음 상위 3개 test BA 0.560, 응답 단독 상위 3개 0.418. `results/team_ensemble/`, `preds/team/` |
| 6 | `python experiments/c_report_figures.py` | 보고서 그림 9개와 보조 수치 | 약 5초 | `results/c_report/` |

- 4~6번은 학습 없이 저장된 확률 파일만 읽는다. 4·5번의 입력 파일 85개는 `repro/inputs/<브랜치>/<경로>`에 모아 두었으며, 각 파일의 원본 커밋과 md5는 `results/team_ensemble/input_manifest.csv`에 있다.
- 3번과 5번은 저장소에 있는 파일을 같은 내용으로 다시 쓴다. 실행 뒤 `git status`에 변경이 없으면 결과가 바이트 단위로 같다는 뜻이다.

## 3. 재현 확인 기록 (2026-12-15)

| 대상 | 결과 |
| --- | --- |
| 1번 탐색 | 9개 설정의 val BA, train BA, 트리 수가 C 결과 문서 3.3절 기록과 모두 같았다 (`results/repro_check/xgb_explore_output.txt`) |
| 2번 5-fold | 0.294 ± 0.025, 0.344 ± 0.010으로 기록과 같았다 (`results/repro_check/xgb_cv_output.txt`) |
| 3번 최종 모델 | seed별 예측 CSV 6개가 저장소 파일과 바이트 단위로 같았다 |
| 4·5번 앙상블 | 결과 CSV 4개와 최종 예측 CSV 4개가 저장소 파일과 바이트 단위로 같았다 |

## 4. 주의

- **XGBoost 조기 종료 지점은 CPU 종류에 따라 달라질 수 있다.** Kaggle에서 가속기를 끈 CPU 전용 세션에서는 트리 수가 660 / 629로 달라진 적이 있다. 이 경우 val BA가 조금 달라질 수 있다.
- **Qwen + LoRA는 GPU가 필요하다.** 학습·예측은 Kaggle 노트북 원본(`notebooks/kaggle_version2/`, `notebooks/kaggle_session_2026-11-18/`)으로 실행했고, LoRA 어댑터는 Kaggle(`yangseorin/c-assets`, 노트북 `yangseorin/llmnametagging` Version 2 출력)에 있다. Qwen의 예측 결과는 `preds/`의 확률 파일로 제공하며, 4·5번 앙상블은 이 파일로 재현된다.
- 원본 코드: `experiments/run_xgb_official.py`, `experiments/cv.py`, `experiments/bfeat.py`, `experiments/team_ensemble.py`(git 커밋에서 입력을 읽음).
