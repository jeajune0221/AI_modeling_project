# 시연용: 소리(wav) 하나를 넣으면 모델이 무슨 소리인지 맞히고, 위험 소리면 알림을 보낸다.
# 사용법 (저장소 맨 위 폴더에서):
#   python scripts/demo_predict.py                      # Valid(폴드 4) 소리 5개를 골라(무작위, 42 고정) 맞혀 보기
#   python scripts/demo_predict.py audio/4-xxxx.wav     # 고른 wav 한 개 맞히기
#   python scripts/demo_predict.py --play               # 맥에서는 소리를 먼저 들려 준다 (afplay, 새 라이브러리 아님)
# 흐름: wav → 특성 26개(extract_features.py 의 clip_features) → 모델(순위표 1위: SVM RBF + 스케일링) → 답과 알림 여부
# 모델은 Train(폴드 1~3)으로만 학습한다. 규칙: Test(폴드 5, 파일 이름이 5- 로 시작)는 최종 판정 전에는 넣을 수 없다.
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 스크립트를 불러오기 위한 줄
from extract_features import load_clip, clip_features
from preprocess import FEATURE_COLS, load_trainvalid, scaled
from train import IMPORTANT, BEST_C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 저장소 맨 위 폴더 (어디서 실행해도 같게)


def predict_clip(path, model, cal):
    """wav 하나 → (모델의 답, 위험 소리일 확률, 가능성 높은 3개)"""
    _, raw = load_clip(path)
    x = pd.DataFrame([clip_features(raw)], columns=FEATURE_COLS)   # 학습 때와 같은 열 이름·순서
    answer = model.predict(x)[0]                                   # 순위표와 같은 방식: 모델이 고른 종류
    proba = pd.Series(cal.predict_proba(x)[0], index=cal.classes_)  # 점수를 확률로 바꾼 값 (1등이 모델의 답과 다를 수도 있음)
    return answer, proba[IMPORTANT].sum(), proba.sort_values(ascending=False).head(3)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--play']
    play = '--play' in sys.argv[1:]

    for a in args:   # 폴드 5 파일은 열기 전에 막는다 (CLAUDE.md 규칙)
        if os.path.basename(a).startswith('5-'):
            sys.exit('폴드 5(Test) 소리는 최종 판정 전에는 쓸 수 없습니다. 폴드 1~4 파일을 고르세요.')
        if not os.path.exists(a):   # 파일 이름을 잘못 쓴 경우: 긴 오류 대신 안내
            sys.exit(f'파일이 없습니다: {a}  (저장소 맨 위 폴더에서 audio/4-....wav 처럼 쓰세요)')

    train, valid = load_trainvalid(os.path.join(ROOT, 'data/features_trainvalid.csv'))
    model = scaled(SVC(kernel='rbf', C=BEST_C)).fit(train[FEATURE_COLS], train.category)
    cal = CalibratedClassifierCV(clone(model), ensemble=False).fit(train[FEATURE_COLS], train.category)

    meta = pd.read_csv(os.path.join(ROOT, 'meta/esc50.csv')).set_index('filename').category
    if args:
        paths = args
    else:
        pick = np.random.RandomState(42).choice(len(valid), 5, replace=False)
        paths = [os.path.join(ROOT, 'audio', f) for f in valid.filename.iloc[pick]]

    for p in paths:
        name = os.path.basename(p)
        truth = meta.get(name, '모름(ESC-50 밖의 파일)')
        if play:
            if shutil.which('afplay'):
                subprocess.run(['afplay', p])
            else:
                print('(이 컴퓨터에는 afplay 가 없어 소리는 건너뜁니다. 파일을 직접 틀어 보세요)')
        answer, p_danger, top3 = predict_clip(p, model, cal)
        alert = '알림: 위험 소리! 달려가기' if answer in IMPORTANT else '알림 없음'
        print(f'소리: {name}  (정답: {truth})')
        print(f'  모델의 답: {answer}  →  {alert}   (위험 소리일 확률 {p_danger:.0%})')
        print('  가능성 높은 3개:', ', '.join(f'{c} {v:.0%}' for c, v in top3.items()))
        print('  결과:', '맞힘' if answer == truth else '틀림')
