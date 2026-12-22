# 농장 위험 소리 알림 — 5초 소리로 50가지 환경음 맞히기 (ESC-50)

인공지능 모델링 2학기 프로젝트 (유형 A. 분류) · 2411 이재준

- **질문:** 농장 마이크가 들은 5초짜리 소리가 50종(동물·자연·사람·집 안·바깥 소리) 중 무엇인지 맞힐 수 있는가?
- **결정자:** 농장 주인. 소리가 위험 소리 6종(개 짖음, 까마귀, 불 타는 소리, 유리 깨짐, 나무 문 삐걱, 천둥)으로 판정돼 알림이 오면 달려가 조치할지 정한다. 위험 소리를 놓치는 쪽이 더 비싼 오류다.
- **방법:** 원래 방법(Piczak 2015: MFCC·ZCR 특성 26개 + k-NN, 랜덤 포레스트, SVM)을 재현해 출발점으로 삼고, 특성 스케일링과 RBF 커널 SVM으로 바꿔 비교한다.
- **지표:** 1순위는 Valid 50종 정확도. 위험 소리 알림의 정밀도·재현율·F1·AUC도 함께 본다.
- **Valid 결과:** SVM RBF + 스케일링 43.50% (원래 SVM 35.00%, 원래 방법 중 최고인 랜덤 포레스트 40.50%). 
- **Test 결과 (한 번):** 44.75%. 같은 조건으로 다시 돌린 원래 랜덤 포레스트 40.25%보다 4.50%p 높고, 논문에 적힌 45.7%보다는 0.95%p 낮다.

## 바로 실행하기

Python 3.13 이상과 git이 있으면 아래 명령을 차례대로 복사해 붙여 넣는다. 처음에는 라이브러리 설치와 데이터 내려받기 때문에 10분쯤 걸리고, 그 뒤 실행(3단계)은 1~2분이다.

> Python 3.13 이상이 필요하다 (librosa 1.1.0 이 3.13 이상만 지원). 버전 확인: `python3 --version`. 없으면 python.org 에서 3.13 을 받는다.

### 1단계. 저장소와 데이터 받기

```bash
git clone https://github.com/jeajune0221/AI_modeling_project.git
cd AI_modeling_project
```

- 소리 파일(wav 2,000개, 약 770MB)이 저장소의 `audio/` 폴더에 들어 있어서, clone 한 번이면 데이터까지 다 받는다. 용량이 커서 처음 받을 때 몇 분 걸린다.
- 정답표는 `meta/esc50.csv` 이고, 데이터 출처·라이선스(CC BY-NC 3.0)는 `ESC-50_LICENSE` 에 있다.
- 뒤의 명령에서 폴더 인자 `.` 는 "지금 폴더(저장소 맨 위)" 라는 뜻이다. 스크립트는 그 안의 `audio/` 와 `meta/esc50.csv` 를 읽는다.

### 2단계. 가상환경 만들고 라이브러리 설치

macOS·리눅스:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

윈도우(PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3단계. 실행 (저장소 맨 위 폴더에서, 위에서부터 차례대로)

```bash
python scripts/make_split.py . data/split.csv
python scripts/extract_features.py . data/features_trainvalid.csv 1 2 3 4
python scripts/preprocess.py
python scripts/explore.py .
python scripts/train.py
python scripts/overfit.py
python scripts/analyze.py
```

| 순서 | 스크립트 | 하는 일 | 걸린 시간(참고) | 만드는 것 |
|---|---|---|---|---|
| 1 | make_split.py | 폴드 번호로 Train(1~3)·Valid(4)·Test(5) 나누기, 크기·정답 비율 출력 | 1초 | data/split.csv |
| 2 | extract_features.py | 폴드 1~4 오디오에서 특성 26개 뽑기 (폴드 5는 안 읽음) | 35~50초 | data/features_trainvalid.csv |
| 3 | preprocess.py | 결측·무음·이상치 확인 (화면 출력만) | 2초 | — |
| 4 | explore.py | 탐색 그래프 2개 (Train만) | 3초 | figures/explore1_by_group.png, explore2_pca.png |
| 5 | train.py | 기준선 2개 + 모델 6개를 같은 Train으로 학습하고 같은 Valid로 채점 | 10초 | scoreboard.csv, figures/scoreboard.png |
| 6 | overfit.py | SVM(RBF)의 C를 바꾼 과적합 실험 | 5초 | results/overfit_svm_c.csv, figures/overfit_svm_c.png |
| 7 | analyze.py | 1위 모델의 임계값, 예산 K, 혼동행렬, 특성 중요도, 자주 헷갈린 쌍 | 15초 | results/ 의 나머지 표, figures/ 의 나머지 그림 |

### 4단계. 보고서와 같은 숫자인지 확인

`scoreboard.csv` 의 위 두 줄이 아래와 같으면 보고서와 같은 숫자가 나온 것이다. random_state=42 로 고정해서 몇 번을 돌려도 같다. (깨끗한 폴더와 새 가상환경에서 위 명령을 그대로 돌려 data/, scoreboard.csv, results/ 의 모든 표가 저장소 파일과 똑같이 나오는 것을 확인했다. 그림 파일은 컴퓨터마다 글자 그리는 방식이 조금 달라 파일 내용은 다를 수 있지만 그림 속 숫자는 같다.)

| 순위 | 모델 | valid_accuracy | valid_alert_recall |
|---|---|---|---|
| 1 | SVM RBF + 스케일링 (내 방법) | 0.435 | 0.6042 |
| 2 | 랜덤 포레스트 (원래 방법) | 0.405 | 0.5833 |

## 시연 (소리 하나 맞혀 보기)

3단계 명령(특히 `make_split`, `extract_features`)이 끝난 뒤, 소리를 넣으면 모델이 맞히고 위험 소리면 알림을 보내는 모습을 볼 수 있다.

```bash
python scripts/demo_predict.py                    # Valid(폴드 4) 소리 5개를 골라 맞히기 (약 5초)
python scripts/demo_predict.py audio/4-159426-A-9.wav   # 고른 wav 한 개 맞히기
python scripts/demo_predict.py --play             # 맥이면 소리를 먼저 들려 준다
```

- 모델은 순위표 1위(SVM RBF + 스케일링)를 Train(폴드 1~3)으로 학습한 것이다. 한 번 실행할 때마다 새로 학습하며 모델 파일은 저장하지 않는다.
- 출력: 모델의 답, 알림 여부, '위험 소리일 확률', 가능성 높은 3개, 정답과 비교. 정확도가 43.5%라서 틀리는 소리도 많이 나온다. 이게 실제 성능이다.
- 파일 이름이 `5-` 로 시작하는 폴드 5(Test) 소리는 넣을 수 없다. Test 는 final_test.py 에서만 쓴다.

## 최종 판정 (Test, 딱 한 번)

2026-12-23에 아래 명령으로 한 번 채점했다. 최종 모델과 기준값 0.20은 Valid 결과로 정하고 채점 전에 커밋했다.

```bash
python scripts/final_test.py . 최종판정 "SVM RBF + 스케일링 (내 방법)"
```

| 모델 (폴드 1~4로 학습, 폴드 5로 채점) | Test 정확도 | 위험 소리 알림 정밀도 / 재현율 |
|---|---|---|
| SVM RBF + 스케일링 (내 방법) | 44.75% | 66.67% / 58.33% (기준값 0.20으로 알리면 49.33% / 77.08%) |
| 랜덤 포레스트 (원래 방법) | 40.25% | 56.25% / 56.25% |

- 이 프로젝트에서 폴드 5 오디오를 읽는 곳은 이 파일뿐이다. `results/test_result.csv` 가 있으면 다시 돌지 않는다.
- 같은 숫자가 나오는지 확인하려면 `results/test_result.csv` 를 지우고 같은 명령을 돌린다(오디오부터 다시 하려면 `data/test/` 도 지운다). 모델이나 기준값을 바꿔 가며 여러 번 재면 안 된다.
- 결과: results/test_result.csv, results/test_confusion_matrix.csv, figures/confusion_matrix.png, data/test/features_test.csv

## 바꾸고 다시 돌리기

| 바꿀 것 | 고칠 곳 | 다시 돌릴 스크립트 |
|---|---|---|
| 위험 소리 6종 | scripts/train.py 의 `IMPORTANT` (ESC-50 클래스 이름 그대로) | train.py → analyze.py |
| 사람 규칙 기준선 | scripts/train.py 의 `HumanRule` | train.py → analyze.py |
| 예산 K (하루 알림 횟수) | scripts/analyze.py 의 `K_BUDGET` | analyze.py |
| SVM 의 C | scripts/train.py 의 `BEST_C` (overfit.py 결과를 보고) | train.py → analyze.py |
| 최종 임계값 | scripts/final_test.py 의 `ALERT_THRESHOLD` (Valid 결과로만 정한다. Test 를 채점한 뒤에는 바꾸지 않는다) | — |

## 결과 파일 읽는 법

| 파일 | 내용 |
|---|---|
| scoreboard.csv | 순위표. `train_accuracy`·`valid_accuracy` 정확도, `valid_macro_f1` 50종 macro-F1, `valid_important_recall` 위험 소리 48클립 중 종류까지 맞힌 비율, `valid_alert_precision`·`recall`·`f1`·`auc` 위험 소리 알림(모델이 답한 종류가 6종 중 하나) 기준 |
| results/overfit_svm_c.csv | C 별 Train·Valid 정확도 |
| results/threshold_important.csv | 알림 기준값별 알림 수, 정밀도, 재현율 |
| results/budget_k.csv | 위험 소리일 확률이 높은 K개 중 진짜 위험 소리 수(hits), 무작위 기대값, 배수(lift) |
| results/valid_danger_confusion.csv | 위험 소리/나머지 2×2 혼동행렬 |
| results/valid_important_recall.csv | 위험 소리 종류별로 맞힌 비율 |
| results/valid_confusions.csv | 자주 헷갈린 쌍 상위 15개 |
| results/permutation_importance.csv | 특성 중요도 (섞었을 때 정확도가 떨어진 정도) |
| results/test_result.csv | Test 성적. `test_alert_*` 는 모델이 답한 종류 기준, `test_threshold_*` 는 기준값 0.20 기준 알림 |
| results/test_confusion_matrix.csv | 최종 모델의 50종 혼동행렬 (Test) |

## 안 될 때

- `python: command not found` → 가상환경을 켰는지 확인한다(2단계). 안 켰으면 macOS 에서는 `python3` 로 쓴다.
- `pip install` 이 버전을 못 찾는다 → Python 이 3.13 이상인지 확인한다. 3.12 이하에서는 librosa 1.1.0 이 설치되지 않는다.
- `meta/esc50.csv` 나 `audio/…wav` 를 못 찾는다 → 저장소 맨 위 폴더에서 명령을 실행했는지 확인한다(`ls` 했을 때 `audio` 와 `meta` 가 보여야 한다).
- 그림의 한글이 네모로 나온다 → 한글 글꼴이 없는 리눅스라면 `sudo apt install fonts-noto-cjk` 뒤 다시 실행한다. macOS(AppleGothic)와 윈도우(맑은 고딕)는 그대로 된다.

## 폴더

| 경로 | 내용 |
|---|---|
| CLAUDE.md | Claude 작업 규칙 |
| TOPIC_CARD.md | 주제 카드: 질문, 결정자, 비용, 지표 |
| DATA_CARD.md | 데이터 카드: 분할, 특성, 결측·이상치, 누수 |
| ai_log.md | AI 활용 기록 |
| STATUS.md | 진행 상황, 변경 이력 |
| REPORT_DRAFT.md | 보고서 초안 (본문은 노션 보고서) |
| STEPS.md | 학생이 할 일 안내 |
| scoreboard.csv | 모델 순위표 (Valid) |
| scripts/ | 코드 (위 실행 순서). demo_predict.py 는 시연용 |
| audio/ | ESC-50 소리 파일 2,000개 (폴드 번호가 파일 이름 맨 앞). 폴드 5는 최종 판정 전까지 열지 않음 |
| meta/ | 정답표 esc50.csv |
| data/ | 분할표와 특성 파일 |
| results/ | 실험 결과 표 |
| figures/ | 그림 |

## 환경

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, librosa 1.1.0, soundfile 0.14.0, matplotlib 3.11.2 (requirements.txt). 버전이 다르면 숫자가 조금 달라질 수 있다.

## 데이터와 참고

- ESC-50: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," ACM Multimedia 2015. https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0)
- 원래 방법 코드: https://github.com/karoldvl/paper-2015-esc-dataset
