# STATUS (2026-12-23 02:05)

## 전체 목표
ESC-50 환경음 50종 분류 프로젝트(유형 A)를 6차시 규칙대로 끝내고 보고서·저장소·발표를 낸다.
원래 방법(Piczak 2015 기준선)을 우리 분할에서 다시 돌려 출발점으로 삼고, 바꾼 점으로 정확도를 얼마나 올렸는지 보인다.
문제 상황: 농장 주인이 마이크 알림(위험 소리 6종)을 받고 달려갈지 정한다 (12/21 22:30부터).

## 세부 목표
질문·비용 정의 → 분할·전처리 → 기준선 2개(아무것도 안 함, 사람 규칙) + 모델 4개 이상(로지스틱 포함) → 과적합·지표·해석 → Test 1회 → 보고서

## 사용 기술
- Python 3.13, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, librosa 1.1.0, soundfile 0.14.0, matplotlib 3.11.2 (requirements.txt. librosa 1.1.0 때문에 Python 3.13 이상 필요. 수업 환경 버전과 같은지 확인 필요)
- 데이터: ESC-50 (CC BY-NC 3.0)
- 원래 방법(참고): github.com/karoldvl/paper-2015-esc-dataset 노트북
  - 특성: 44.1kHz, 프레임 간격 512, MFCC 13개 중 0번을 뺀 12개의 평균·표준편차 + ZCR 평균·표준편차 = 26개
  - 모델: k-NN(k=8), 랜덤 포레스트(나무 500개), SVM(선형, C=0.1), 스케일링 없음
  - 평가: 폴드 5개를 돌아가며 평가한 평균 (결과 파일: k-NN 32.2%, 랜덤 포레스트 45.0%, SVM 39.5%)
  - 폴드별 (k-NN / 랜덤 포레스트 / SVM): 폴드 4 = 34.7 / 46.5 / 40.5%, 폴드 5 = 30.0 / 45.7 / 39.7% (폴드 1~4로 학습)
- 위험 소리 지표 (scripts/train.py 의 alert_scores, danger_proba)
  - 알림 = 모델이 답한 종류가 위험 소리 6종 중 하나. 정밀도 = 알림 중 진짜 위험 소리 비율, 재현율 = 위험 소리 중 알림이 간 비율, F1 = 조화평균
  - AUC = '위험 소리 6종 확률의 합'으로 위험 소리와 나머지를 가르는 능력. SVM 은 CalibratedClassifierCV(ensemble=False, Train 안 5조각)로 확률을 구함. 사람 규칙은 확률이 없어 AUC 없음
  - valid_important_recall = 위험 소리 48클립 중 종류까지 맞힌 비율 (순위가 같을 때만 씀)

## 했던 일 (완료)
- 1차시 (12/19~12/21)
  - 주제: ESC-50 동물 10종으로 시작 → 50종 전체로 변경 (아래 변경 이력)
  - CLAUDE.md, TOPIC_CARD.md 50종 기준으로 작성 (AI가 작성)
  - scripts/make_split.py → data/split.csv: 2,000클립의 파일명·폴드·클래스·원본 번호 (오디오 안 읽음)
- 2차시 (12/21)
  - scripts/extract_features.py를 원래 방법 특성으로 바꿈. ZCR 공식은 1kHz 사인파로 확인 (0.04535 = 2000/44100)
  - 폴드 1~4 다시 추출 → data/features_trainvalid.csv (1,600행 × 31열, 약 35~50초). 폴드 5 오디오는 읽지 않음
  - scripts/preprocess.py: 특성 26개 목록, Train/Valid 나누기, 스케일링 Pipeline, 결측·무음·이상치 확인
  - scripts/explore.py → figures/explore1_by_group.png, figures/explore2_pca.png (Train만)
  - DATA_CARD.md 작성
- 3차시 (12/21, 학생 요청으로 예상 적기 전에 먼저 실행)
  - scripts/train.py: 기준선 2개(아무것도 안 함, 사람 규칙 — AI 임시) + 원래 방법 3개(k-NN k=8, 랜덤 포레스트 500, 선형 SVM C=0.1, 스케일링 없음) + 로지스틱 회귀(스케일링 Pipeline)를 Train으로 학습, Valid로 채점 → scoreboard.csv, figures/scoreboard.png
- 4차시 (12/21, 학생 요청으로 예상 적기 전에 먼저 실행)
  - scripts/overfit.py: SVM(RBF + 스케일링)의 C를 0.01~1000으로 바꿔 Train·Valid 정확도 → Valid 최고 C = 3
  - scripts/train.py에 내 방법 2개 추가 (k-NN + 스케일링, SVM RBF + 스케일링 C=3) → scoreboard.csv 8줄
  - scripts/analyze.py: 1위 모델의 임계값, 특성 중요도, 자주 헷갈린 쌍
  - scripts/plot_style.py: 그림 공통 설정(한글 글꼴·색)
- 5차시 준비 (12/21, Test 는 아직 안 씀)
  - scripts/final_test.py: '최종판정' 인자가 있어야 실행되고, 결과 파일이 있으면 다시 돌지 않음. 같은 코드를 Train→Valid로 시험해 순위표와 같은 숫자 확인
  - REPORT_DRAFT.md, STEPS.md, README.md, requirements.txt, .gitignore
- 농장 시나리오로 바꿈 (12/21 22:30~23:00)
  - 위험 소리 6종(dog, crow, crackling_fire, glass_breaking, door_wood_creaks, thunderstorm)으로 train.py 의 IMPORTANT 변경 → 다시 학습. 정확도·macro-F1·순위는 그대로
  - 순위표에 위험 소리 알림 정밀도·재현율·F1·AUC 열 추가. 1위 SVM RBF + 스케일링: 재현율 60.42%(29/48), 정밀도 59.18%(29/49), AUC 0.845. 직접 세는 다른 코드로 8줄 모두 같은 값 확인
  - analyze.py: 예산 K=3(확률 상위 3개 중 진짜 위험 소리 1개, 무작위 대비 2.78배), 위험/나머지 2×2 혼동행렬, Valid 50종 혼동행렬 그림(figures/confusion_matrix_valid.png) 추가. 알림 그래프 이름표 겹침 고침
  - final_test.py 도 같은 위험 소리 지표를 잼. 혼동행렬 그림 함수는 plot_style.py 로 옮김. Train→Valid 시험에서 순위표와 같은 숫자 확인 (폴드 5 안 읽음)
  - 노션 보고서 '인모 수행': 직접 쓰는 장(1·5·7)과 학생 칸을 빼고 채움. 그림 7개는 자리만 표시
  - README '바로 실행하기' 다시 씀 → 빈 폴더 + 새 가상환경에서 그대로 실행해 표가 모두 같음(md5) 확인, 79초
  - make_split.py, extract_features.py: 저장할 폴더가 없으면 만들게 고침 (빈 폴더 실행에서 찾은 문제)
  - TOPIC_CARD.md, CLAUDE.md, DATA_CARD.md, REPORT_DRAFT.md, STEPS.md 를 농장 시나리오에 맞춤

- 오디오와 시연 (12/21 23:20~23:40)
  - audio/ 2,000개와 meta/esc50.csv 를 저장소에 넣고 GitHub 에 올림. scripts/demo_predict.py 추가
- 노션 보고서 빈칸 채움 (12/23 01:40)
  - 학생이 직접 넣은 것: 그림 7개, 3장 '내 예상 순위' 8칸(결과를 본 뒤)
  - AI가 채운 것: 목표 재현율 75%, 최종 임계값 0.20과 이유, 3장 예상 비교, 5장 특성 해석·틀린 사례 2건·한계, 6장, 부록 빈칸. 실행 전 예상과 학생 검증은 지어내지 않고 '적지 않음', '확인 전'으로 적음
- 5차시 최종 판정 (12/23 02:00, 학생이 '최종 판정: SVM RBF'를 고름)
  - 채점 전에 최종 모델, 기준값 0.20, 학생 예상(46% 이상)을 커밋함 (13b0dd1)
  - final_test.py 한 번 실행: SVM RBF + 스케일링 44.75%(179/400), 같은 조건의 랜덤 포레스트 40.25%(161/400). 논문의 폴드 5 랜덤 포레스트는 45.7%
  - 위험 소리 알림: 모델이 답한 종류 기준 정밀도 66.67%·재현율 58.33%·F1 0.622·AUC 0.877. 기준값 0.20 기준 정밀도 49.33%(37/75)·재현율 77.08%(37/48)로 목표 75%를 넘음
  - 결과 파일: results/test_result.csv, results/test_confusion_matrix.csv, figures/confusion_matrix.png, data/test/features_test.csv
  - 노션 4장·요약에 결과를 넣고, 학생이 고른 제안과 적은 회고를 문장으로 다듬어 5·7장에 넣음

## 하고 있는 일
- 학생 몫 (STEPS.md 순서): AI 숫자 3개 직접 확인 → 사람 규칙 정하기(지금은 AI 임시) → 1장·5장을 내 말로 고치기

## 할 일
- 노션 정리(제출일, 양식 안내 문장, 맨 아래 중복 그림) → PDF 5~7쪽
- 6차시 짝 저장소 교차 재현, 발표

## 문제점 및 해결방안
- 분할 경계를 넘는 원본 녹음 2개(클립 5개, Valid–Test 사이): 유지하고 보고서에 한계로 적음
- 원래 방법 점수는 폴드 5개 평균(Train 1,600)이고 Valid 단계의 우리 학습은 Train 1,200: 같은 조건 비교는 final_test.py(폴드 1~4로 학습, 폴드 5로 채점)와 논문 폴드 5 결과로 함 → 12/23 결과: 같은 조건에서도 랜덤 포레스트가 논문보다 5.45%p 낮음(40.25% / 45.7%). 클립 수만으로는 설명되지 않아 보고서 3장 설명을 고침 (소리 파일이 OGG → 5초 WAV 로 바뀐 것, librosa 버전 차이일 수 있음)
- 원래와 다른 환경(.ogg → .wav, 2015년 librosa → 1.1.0): 특성이 아주 조금 다를 수 있음. 원래 방법 3개의 순위는 논문과 같음
- 무음이 절반 넘는 클립 174개(짧은 소리를 5초로 채운 부분): 유지. 개선 아이디어 후보
- 수업 환경 라이브러리 버전 확인 필요. librosa 1.1.0 은 Python 3.13 이상만 지원
- 모델 파일 저장 안 함: 랜덤 포레스트가 206 MB → train.py 로 약 10초면 다시 만듦 (random_state=42)
- SVC probability 옵션 폐지 예정 → 확률이 필요한 곳만 CalibratedClassifierCV(ensemble=False)
- ESC-50 자체의 클래스별 가공 차이(주로 대역 제한)로 누수 가능성 → 고칠 수 없는 한계로 보고서에 적음
- 3·4차시를 학생 예상 전에 먼저 돌렸고 12/21 16:45 Valid 결과 공개 → 3·4차시 예상은 '결과 본 뒤'로 표시. 결과 보기 전 예상이 가능한 건 Test 뿐
- 사람 규칙(AI 임시)의 '나머지 → 개'가 위험 소리(개)와 겹쳐 알림이 329번 나감(재현율 93.75%, 정밀도 13.68%) → 학생이 직접 규칙을 정하면 바뀜
- 노션에 그림을 바로 올리는 연결(api.notion.com)이 이 작업 환경에서 막힘 → 그림 자리만 표시. GitHub에 올린 뒤 공개 주소로 넣거나 학생이 끌어 넣기 → 그림 7개는 학생이 직접 넣음, Test 혼동행렬은 GitHub 주소로 넣음
- 하루 종일 켜 두면 예산 K = 3 을 지킬 수 없음 (기준값 0.20 에서 평범한 소리의 10.8% 에 헛알림 → 5초마다 판정하면 하루 1,800번 넘음) → 보고서 5장 한계에 적음
- 그림 파일은 컴퓨터마다 글자 그리는 방식이 달라 md5가 다를 수 있음 (표 숫자는 같음)
- AI가 GitHub 저장소가 '올라간 상태'라고 잘못 말함 → 확인해 보니 비어 있음. 앞으로 커밋 수를 확인한 뒤 말함

## 파라미터 변경 이력
| 날짜 | 항목 | 이전 → 새 값 | 이유 | 영향받은 파일 |
|---|---|---|---|---|
| 12/21 | 데이터 범위 | 동물 10종(400클립) → 50종 전체(2,000클립) | 원래 방법과 같은 문제로 비교, Valid 80 → 400클립 | CLAUDE.md, TOPIC_CARD.md, scripts/extract_features.py, scripts/make_split.py(새로), data/split.csv, data/features_trainvalid.csv |
| 12/21 | 1순위 지표 | macro-F1 → 정확도 | 원래 방법과 같은 지표, 클래스 균형(40개씩) | CLAUDE.md, TOPIC_CARD.md |
| 12/21 | 특성 | MFCC 13개(0번 포함) 평균·표준편차, 22,050Hz → MFCC 1~12번 평균·표준편차 + ZCR 평균·표준편차, 44.1kHz | 원래 방법을 재현해 출발점으로 삼으려고 | scripts/extract_features.py, scripts/preprocess.py(새로), scripts/explore.py(새로), data/features_trainvalid.csv |
| 12/21 | SVM(내 방법)의 C | (새로) 3 | overfit.py 에서 Valid 정확도가 가장 높은 값 | scripts/train.py |
| 12/21 | SVM 확률 계산 | SVC(probability=True) → CalibratedClassifierCV(ensemble=False) | scikit-learn 1.9 폐지 예정 경고 | scripts/train.py, scripts/analyze.py |
| 12/21 22:45 | 위험 소리 6종 (IMPORTANT) | siren, glass_breaking, crying_baby, crackling_fire, clock_alarm, door_wood_knock → dog, crow, crackling_fire, glass_breaking, door_wood_creaks, thunderstorm | 결정자를 농장 주인으로 바꿈 (학생 요청) | scripts/train.py, scoreboard.csv(valid_important_recall), results/threshold_important.csv, results/valid_important_recall.csv, figures/threshold_important.png, TOPIC_CARD.md, README.md, CLAUDE.md, DATA_CARD.md, REPORT_DRAFT.md |
| 12/21 22:45 | 위험 소리 알림 지표 | (새로) valid_alert_precision·recall·f1·auc, test_alert_* | 보고서 3장 표(정밀도·재현율·F1·AUC) | scripts/train.py, scripts/final_test.py, scoreboard.csv |
| 12/21 22:45 | 예산 K | (새로) K_BUDGET = 3 | 학생이 1장에서 정한 하루 알림 횟수 | scripts/analyze.py, results/budget_k.csv |
| 12/21 22:45 | 혼동행렬 그림 함수 | final_test.py 안 → plot_style.py 의 plot_confusion | analyze.py(Valid)와 final_test.py(Test)가 같이 씀 | scripts/plot_style.py, scripts/final_test.py, scripts/analyze.py |
| 12/21 22:45 | 알림 그래프 x축·이름표 | x축 0~1.08, 이름표는 선 끝 → x축은 알림이 있는 기준값 + 0.1까지, 이름표는 첫 점 옆 | 이름표가 0%에서 겹쳐 잘못 읽힘 | scripts/analyze.py, figures/threshold_important.png |
| 12/21 23:20 | 오디오 위치 | 저장소 밖 `../ESC-50` (git clone) → 저장소 안 `audio/`(wav 2,000개)와 `meta/esc50.csv`, `ESC-50_LICENSE` | 학생 요청: clone 한 번에 데이터까지 받게 함 | README.md(명령 폴더 인자 `../ESC-50` → `.`), .gitignore(`ESC-50/` 줄 삭제), STEPS.md, scripts/*.py 사용법 주석 (코드 동작은 그대로) |
| 12/21 23:40 | 시연 스크립트 | (새로) scripts/demo_predict.py: wav 하나 → 특성 26개 → 순위표 1위 모델(SVM RBF + 스케일링, Train만 학습) → 답·위험 알림·상위 3개 | 학생 요청(시연). 기존 함수(clip_features, scaled, IMPORTANT, BEST_C)만 불러 쓰고 새 모델·라이브러리 없음. 폴드 5(5-로 시작) 파일은 막음 | scripts/demo_predict.py, README.md |
| 12/23 01:45 | 위험 소리 재현율 목표 | ○○% (비어 있음) → 75% | 위험 소리 4번 중 3번은 잡기. Valid 결과를 본 뒤 정한 값 | 노션 1장, REPORT_DRAFT.md, TOPIC_CARD.md |
| 12/23 02:00 | 최종 임계값 (ALERT_THRESHOLD) | (새로) 0.20 | 정밀도 33.3% 이상(알림 3번 중 1번은 진짜) 가운데 Valid 재현율이 가장 높은 값. Test 채점 전에 고정 | scripts/final_test.py (test_threshold_alerts·precision·recall 열 추가), 노션 4장 |
