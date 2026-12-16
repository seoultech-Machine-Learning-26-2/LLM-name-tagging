# B 설치와 실행 재현 환경

> 상태: Windows SVM 6개 설정·Colab ModernBERT 중심화 seed 42 설치부터 결과 저장까지 확인 완료 · 담당: 정혜원(B) · 최종 수정: 2026-12-17 · B/Codex

## 1. 검증 범위

Windows 검증은 기존 패키지를 공유하지 않는 새 가상환경에서 설치하고, 실행 원본을 별도 폴더에 그대로 추출해 진행했다. 이는 **동일 컴퓨터의 독립 환경 검증**이다. 이후 12/17에는 별도 Colab T4 런타임에서 ModernBERT를 검증했다(5절). 기존 공식 결과는 덮어쓰지 않았고 test 재채점은 하지 않았다.

| 항목 | 환경·확인 내용 |
| --- | --- |
| 운영체제·Python | Windows, 64비트 Python 3.12.2 |
| 패키지 설치 | 아래 고정 버전 설치 성공, `pip check`: `No broken requirements found.` |
| 코드 | `hyewon`의 `fb697b405a27f2aa5ebaa3c5e950344674a32810`, 원본 수정 없음 |
| SVM | 문체·TF-IDF 각 C=0.1/1/10의 학습·5분할 확률 보정·val 예측 저장 통과. 전체 기본 명령은 결합 C=0.1 확률 보정 중 수동 중단(종료 코드 1), 전체 성공으로 간주하지 않음 |
| ModernBERT | Windows에서는 GPU 미검증. 12/17 새 Colab T4에서 중심화 seed 42의 설치·8에폭 학습·val 예측 저장·결과 검사 완료(5절) |

기존 Colab 학습 환경과 이번 Windows 검증 환경은 다르다. 학습 당시 버전과 공식 성능은 [B 보고서 1절](B-final-report.md#1-실행-환경과-재현-정보)에 구분했다.

실제 완료된 설정의 검증 BA는 다음과 같다. `model_BA`는 보정 후 확률의 최댓값으로 예측한 지표다. 6개 val 예측 파일은 각각 396행×19열(id+18개 확률)이며, dummy를 포함한 지표는 7행이다. 기존 공식 성능을 이번 결과로 교체하지 않는다.

| 입력 | C | 보정 전 BA | 보정 후 BA |
| --- | --- | --- | --- |
| 문체 | 0.1 | 0.277778 | 0.257576 |
| 문체 | 1 | 0.277778 | 0.257576 |
| 문체 | 10 | 0.277778 | 0.255051 |
| TF-IDF | 0.1 | 0.270202 | 0.292929 |
| TF-IDF | 1 | 0.265152 | 0.287879 |
| TF-IDF | 10 | 0.260101 | 0.277778 |

TF-IDF C=0.1의 기존 Colab 보정 전 BA는 0.267677로 이번 값과 약 0.25%p 다르다. 원인을 특정하지 못했으므로 동일 수치 재현은 확인되지 않았다. 실행 로그와 설치 목록은 로컬 `artifacts/repro-b/svm-run.log`, `requirements-freeze.txt`에 보관했다(가상환경·새 결과는 git 제외).

입력 무결성 확인용 SHA-256:

```text
experiments/B_svm.py  0FDB228197932C673910EC306F9E008274FC088207DAE71B3E85072BE3733449
data/split/train.csv 8FF4FB7188DBE830C61FED6989DD278BA10CB1E6F2631A18273F25B1FD74A2CB
data/split/val.csv   1564C3FA3CBE97101E3445D165F64BAD190E68111C710D561C1B8439E29CC8FF
```

## 2. 다른 Windows 컴퓨터에서 SVM 설치

64비트 Python 3.12.2와 Git을 설치한 뒤 **새 작업 폴더**에서 PowerShell을 연다. 기존 프로젝트 폴더나 공식 결과 폴더에서 실행하지 않는다. 다음 명령의 설치 버전은 이번 독립 환경에서 설치한 버전이다.

```powershell
git clone --branch hyewon https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging.git LLM-name-tagging-B-repro
cd LLM-name-tagging-B-repro
git switch --detach fb697b405a27f2aa5ebaa3c5e950344674a32810
py -3.12 --version
py -3.12 -m venv .venv-repro
.\.venv-repro\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: numpy==2.4.6 pandas==2.2.3 scikit-learn==1.6.1 scipy==1.15.3 matplotlib==3.10.9 joblib==1.4.2 threadpoolctl==3.6.0 contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 packaging==26.4 pillow==13.0.0 pyparsing==3.3.3 python-dateutil==4.0.0 pytz==2026.6 tzdata==2026.6
.\.venv-repro\Scripts\python.exe -m pip check
.\.venv-repro\Scripts\python.exe -m pip freeze
```

`py -3.12 --version` 출력이 `Python 3.12.2`인지 확인한다. 각 명령에서 오류가 나면 다음 명령을 진행하지 않는다. 가상환경 활성화 없이 실행 파일의 경로를 직접 사용하므로 PowerShell 실행 정책을 바꿀 필요가 없다.

## 3. 기존 결과를 재사용하지 않고 SVM 실행

원본 SVM은 `metrics.csv`가 있으면 해당 실험을 건너뛴다. 새 clone에도 기존 결과가 포함되므로, 아래처럼 **필요한 원본 파일만 새 실행 폴더로 복사**한다. 코드를 수정하거나 기존 결과를 삭제하지 않는다.

```powershell
New-Item -ItemType Directory b-repro-run
Copy-Item -LiteralPath experiments,features,data -Destination b-repro-run -Recurse
Copy-Item -LiteralPath evaluate.py -Destination b-repro-run
cd b-repro-run
..\.venv-repro\Scripts\python.exe -u -W ignore -m experiments.B_svm
```

기본 명령은 train에서 학습하고 val에서 평가한다. `--test`·`--center`는 이번 설치 검증에 사용하지 않는다. 특히 `--center`는 test 예측 저장까지 수행하므로 단순 설치 확인 명령으로 쓰지 않는다.

실행 완료 시 `results/course/B/svm/metrics.csv`, `run_meta.json`, `feature_compare_fixedC.csv`, 오류 분석 CSV·그림이 생성돼야 한다. `run_meta.json`의 `test_opened`가 `false`인지, `metrics.csv`에 dummy 1개와 SVM 10개 설정이 기록되는지 확인한다. 복사 실행에서는 원본의 Git 조회가 상위 저장소 커밋을 기록하거나 빈 값을 반환할 수 있다. 이번 검증도 상위 main 커밋이 기록되므로 실제 소스 커밋은 위 `fb697b4…`를 별도로 보관한다. 동일한 점수까지 재현되는지는 생성된 지표를 기존 결과와 비교해서 판단하며 설치 성공만으로 동일 성능을 보장하지 않는다.

## 4. ModernBERT: 재현 검증 기준

원본 `notebooks/B_colab.ipynb`는 CUDA GPU를 필수로 요구한다. 기록된 학습 환경은 Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, transformers 5.23.0이다. 이 값은 **학습 당시 기록**이다. 12/17에 확인한 새 Colab 환경과 진행 상태는 5절에 따로 기록했다. Windows SVM 설치 명령을 ModernBERT 검증 명령으로 제시하지 않는다.

GPU 재현 검증의 확인 기준은 다음과 같다. 12/17 검증은 5절의 한 조건에 한정한다.

1. 새 작업 디렉터리와 고정 코드 커밋을 사용한다. 원본 노트북의 Drive 경로 및 `git reset --hard` 셀은 기존 작업을 덮어쓸 수 있으므로 기존 작업 폴더에서 일괄 실행하지 않는다.
2. Python·운영체제·GPU·CUDA·PyTorch·transformers 버전, 전체 `pip freeze`, `pip check` 결과를 저장한다. 원본의 `transformers>=4.48`는 고정 설치가 아니므로 실제 설치된 버전을 확인한다.
3. `answerdotai/ModernBERT-base` revision `8949b909ec900327062f0ebf497f51aef5e6f0c8` 다운로드와 GPU 학습을 확인한다. 무료 GPU의 할당·시간 제한을 확인한다.
4. 원본의 설정을 사용해 train/val 학습을 끝까지 실행하고 종료 코드·`summary.json`·val 지표를 보관한다. 공식 test는 재채점하지 않는다. 이미 결과가 있으면 건너뛰는지 확인한다.

최종 질문 중심화 조건의 원본 CLI는 다음과 같다. **이번 Windows 검증에서는 실행하지 않았다.** 전체 재현은 seed 42·43·44 각각에 대해 필요하다. `--save_test`는 포함하지 않는다.

```bash
python -u -m experiments.B_modernbert --lam 0 --epochs 8 --batch question --center --seed 42
```

검증 완료 범위는 실제 설치·학습·결과 저장을 확인한 조건으로 한정한다. 모든 B 실험·seed와 동일 수치까지 재현됐다고 확대하지 않는다.

## 5. 2026-12-17 Colab GPU 재검증

기존 GitHub 연결 노트북을 열고 새 T4 런타임에 연결했다. 원본의 Drive 마운트·강제 동기화 셀은 실행하지 않았다. 검증용 셀은 별도로 추가했으며 모델 소스는 수정하지 않았다. 새 런타임의 실측 환경은 다음과 같다.

| 항목 | 재검증 환경 |
| --- | --- |
| Python | 3.13.18 |
| 운영체제 | Linux-6.6.159+-x86_64-with-glibc2.39 |
| GPU | Tesla T4, `torch.cuda.is_available() == True` |
| PyTorch | 2.14.1+cu130 |
| transformers | 기본 설치 5.24.1 → `pip install transformers==5.23.0`로 고정 |
| NumPy / pandas / scikit-learn | 2.4.6 / 2.2.3 / 1.6.1 |
| SciPy / matplotlib / joblib | 1.16.3 / 3.10.0 / 1.6.0 |
| 의존성 검사 | 최초 `ipython`의 `jedi` 누락 → `pip install jedi==0.19.2` 후 `pip check` 종료 0, `No broken requirements found.` |

학습 당시 Python 3.13.16 환경 전체를 복원한 것은 아니다. 새 Colab 환경에서 설치부터 원본 학습 실행까지 가능한지 검증하며, 기존 공식 결과와 구분한다.

원본 코드 `fb697b405a27f2aa5ebaa3c5e950344674a32810`을 `/content/B-repro-20261217`에 새로 받았다. `experiments/`, `features/`, `data/`, `evaluate.py`만 하위 `repro-run/`으로 복사해 기존 `summary.json`으로 인한 건너뛰기와 공식 결과 덮어쓰기를 방지했다. 원본 CLI로 seed 42, 8에폭, 질문 배치, 중심화 조건을 실행했으며 `--save_test`는 지정하지 않았다. seed 43·44와 대조 손실 조건은 이번 재검증 범위에 포함하지 않는다.

첫 시도에서는 8에폭 학습 후 `preds/` 폴더가 없어 CSV 저장이 실패했다. 원본 ModernBERT는 이 폴더를 자동 생성하지 않으므로, 새 실행 폴더를 만들 때 **학습 전에 `preds/`를 생성해야 한다.** 폴더를 만든 뒤 원본 CLI를 다시 실행했다. 모델 소스나 평가 코드를 수정한 것은 아니다.

첫 실행은 마지막 에폭 로그 `elapsed_s=433.7`까지 확인했지만 저장 오류로 종료 코드 1이었다. `preds/`를 생성한 뒤 동일 CLI를 재실행했고, **종료 코드 0으로 8에폭 학습·val 예측 저장까지 완료했다.** 브라우저 제어 도구에 일시적인 화면 읽기 오류가 있었지만, 결과 ZIP을 로컬에서 회수해 재검사했고 실행 노트북도 출력 그대로 내려받았다.

| 완료 확인 | 결과 |
| --- | --- |
| CLI 종료 / 에폭 로그 | 종료 0 / 8행 |
| val 예측 | 396행×19열(id+18개 확률), ID 중복 없음·원본 val ID와 일치 |
| 확률 검사 | 유한값·0~1 범위 통과, 확률 합 최대 오차 `1.88201e-7`(로컬 `atol=1e-6` 재검사 통과) |
| test | 예측 파일 0개, summary의 `test_opened=false` |
| val BA / Macro F1 | 0.3686869 / 0.3620416, 저장된 CSV에서 BA 독립 재계산 일치 |
| 선택 epoch / 학습 시간 / 최대 GPU 메모리 | 8 / 435.2초 / 7.31GB |

기존 중심화 seed 42 기록의 val BA 0.391414와 이번 0.368687은 다르다. 이번 결과는 **실행 환경 검증**이며 기존 공식 결과를 교체하거나 새 모델을 선택하는 데 사용하지 않는다. 동일 수치 재현은 확인되지 않았고 원인을 하나로 특정하지 않았다. 경고 없이 실행된다는 뜻도 아니다. 원본의 AMP 사용·학습률 스케줄러 호출·학습 중 FP16 확률 합 관련 경고는 로그에 그대로 보관했다.

실제 실행 자료는 `hyewon/912dd38`에 보관했다.

- [실행 노트북 원본과 출력](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/912dd38/notebooks/B_colab_repro_20261217.ipynb): 기존 21개 셀은 내용·순서를 유지하고 검증 셀 8개를 추가한 실행 기록. 기존 하단의 미실행 Drive 동기화·test 셀도 남아 있으므로 **모두 실행하지 않는다.** 새 재현은 아래 절차를 사용한다.
- [검증 JSON](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/912dd38/results/reproduction/B/20261217/verification.json) · [설치 패키지 전체 목록](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/912dd38/results/reproduction/B/20261217/repro-freeze.txt)
- [다운로드한 결과 ZIP 원본](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/blob/912dd38/results/reproduction/B/20261217/B_repro_20261217.zip) · [지표·예측·실패/재실행 로그](https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging/tree/912dd38/results/reproduction/B/20261217)

새 Colab T4 런타임에서 아래 순서로 준비한다. `/content/B-repro-20261217`이 이미 있으면 기존 결과를 확인한 뒤 다른 새 폴더명을 사용한다. 기존 Drive 작업 폴더에서는 실행하지 않는다.

```python
import sys, subprocess, shutil
from pathlib import Path

root = Path('/content/B-repro-20261217')
assert not root.exists()
subprocess.run([sys.executable, '-m', 'pip', 'install',
                'transformers==5.23.0', 'jedi==0.19.2'], check=True)
subprocess.run(['git', 'clone', '--branch', 'hyewon',
                'https://github.com/seoultech-Machine-Learning-26-2/LLM-name-tagging.git',
                str(root)], check=True)
subprocess.run(['git', '-C', str(root), 'checkout', '--detach',
                'fb697b405a27f2aa5ebaa3c5e950344674a32810'], check=True)
run_dir = root / 'repro-run'
run_dir.mkdir()
for name in ['experiments', 'features', 'data']:
    shutil.copytree(root / name, run_dir / name)
shutil.copy2(root / 'evaluate.py', run_dir / 'evaluate.py')
(run_dir / 'preds').mkdir()
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
subprocess.run([sys.executable, '-u', '-m', 'experiments.B_modernbert',
                '--lam', '0', '--epochs', '8', '--batch', 'question',
                '--center', '--seed', '42'], cwd=run_dir, check=True)
```

위 절차는 이번 검증의 설치·폴더 준비·원본 CLI 실행을 정리한 안내다. 과거 학습 당시의 실행 원본으로 제출하는 코드는 아니며, 이번에 실제 실행한 노트북은 출력과 함께 따로 보관한다.
