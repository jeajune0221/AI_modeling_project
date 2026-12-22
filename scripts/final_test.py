# 5차시 최종 판정: Test(폴드 5)를 딱 한 번 쓴다. 이 프로젝트에서 폴드 5 오디오를 읽는 곳은 이 파일뿐이다.
# 사용법: python scripts/final_test.py <audio·meta 가 든 폴더, 저장소 맨 위면 .> 최종판정 "<최종 모델 이름>"
#   - 최종 모델 이름은 scoreboard.csv 의 '모델' 열에 있는 이름을 그대로 쓴다 (최종 모델은 학생이 고른다)
#   - 최종 모델을 Train+Valid(폴드 1~4, 1,600클립)로 다시 학습하고 Test(폴드 5, 400클립)로 한 번 채점한다.
#     원래 방법 논문의 폴드 5 결과도 폴드 1~4로 학습한 것이라 같은 조건으로 비교할 수 있다.
#   - 비교용으로 '랜덤 포레스트 (원래 방법)'도 같은 조건으로 함께 잰다 (최종 모델을 고르는 데는 쓰지 않는다)
#   - 위험 소리 지표는 순위표(train.py)와 같은 함수로 잰다: 종류까지 맞힌 비율, 알림 정밀도·재현율·F1·AUC
#   - 최종 모델은 최종 임계값(ALERT_THRESHOLD)으로 알림을 보냈을 때의 알림 수·정밀도·재현율도 함께 잰다
#   - results/test_result.csv 가 이미 있으면 실행하지 않는다 (Test 는 한 번만)
#   - 결과: data/test/features_test.csv, results/test_result.csv, results/test_confusion_matrix.csv, figures/confusion_matrix.png
import os
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 스크립트를 불러오기 위한 줄
from extract_features import extract
from preprocess import FEATURE_COLS, load_trainvalid
from train import IMPORTANT, MODELS, alert_scores, danger_proba
import plot_style as ps

REFERENCE = '랜덤 포레스트 (원래 방법)'   # 비교용 원래 방법
ALERT_THRESHOLD = 0.20   # 최종 임계값 (보고서 4장, Valid 로 정함): '위험 소리일 확률'이 이 값 이상이면 알림
RESULT = 'results/test_result.csv'
TEST_FEATURES = 'data/test/features_test.csv'


def evaluate(train, test, final_name):
    """train 으로 학습하고 test 로 한 번 채점한다. 결과 표와 최종 모델의 혼동행렬(행: 정답, 열: 예측)을 돌려준다."""
    found = {n: m for _, n, _, m in MODELS}
    labels = sorted(train.category.unique())
    rows, cm = [], None
    for role, name in [('최종 모델', final_name), ('비교: 원래 방법', REFERENCE)]:
        if role != '최종 모델' and name == final_name:
            continue   # 최종 모델이 곧 비교 모델이면 한 번만 잰다
        model = clone(found[name]).fit(train[FEATURE_COLS], train.category)
        pred = model.predict(test[FEATURE_COLS])
        y = test.category.values
        imp = np.isin(y, IMPORTANT)
        p = danger_proba(model, train[FEATURE_COLS], train.category, test[FEATURE_COLS])
        a = alert_scores(y, pred, p)
        rows.append({'역할': role, '모델': name,
                     'test_accuracy': accuracy_score(y, pred),
                     'test_macro_f1': f1_score(y, pred, average='macro', zero_division=0),
                     'test_important_recall': float(np.mean(pred[imp] == y[imp])),   # 위험 소리 중 종류까지 맞힌 비율
                     'test_alert_precision': a['precision'], 'test_alert_recall': a['recall'],
                     'test_alert_f1': a['f1'], 'test_alert_auc': a['auc']})
        if role == '최종 모델':
            cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels)
            if p is not None:   # 확률을 내지 않는 모델(사람 규칙)은 임계값을 쓸 수 없다
                alert = p >= ALERT_THRESHOLD
                rows[-1].update({'alert_threshold': ALERT_THRESHOLD, 'test_threshold_alerts': int(alert.sum()),
                                 'test_threshold_precision': imp[alert].mean(),   # 알림 중 진짜 위험 소리 비율
                                 'test_threshold_recall': alert[imp].mean()})     # 위험 소리 중 알림이 간 비율
    return pd.DataFrame(rows), cm


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[2] != '최종판정':
        sys.exit('사용법: python scripts/final_test.py <audio·meta 가 든 폴더, 저장소 맨 위면 .> 최종판정 "<최종 모델 이름>"')
    root, final_name = sys.argv[1], sys.argv[3]
    names = [n for _, n, _, _ in MODELS]
    if final_name not in names:
        sys.exit(f'모델 이름이 없습니다: {final_name}\n고를 수 있는 이름: {names}')
    if os.path.exists(RESULT):
        sys.exit(f'{RESULT} 가 이미 있습니다. Test 는 한 번만 씁니다.')

    if os.path.exists(TEST_FEATURES):                    # 특성만 뽑고 멈춘 적이 있으면 그 파일을 다시 쓴다
        test = pd.read_csv(TEST_FEATURES)
    else:
        test = extract(root, [5], allow_test=True)       # 여기서 폴드 5 오디오를 읽는다
        os.makedirs('data/test', exist_ok=True)
        test.to_csv(TEST_FEATURES, index=False)

    train, valid = load_trainvalid()
    result, cm = evaluate(pd.concat([train, valid]), test, final_name)   # 폴드 1~4로 다시 학습
    os.makedirs('results', exist_ok=True)
    result.round(4).to_csv(RESULT, index=False)
    cm.to_csv('results/test_confusion_matrix.csv')

    meta = pd.read_csv(f'{root}/meta/esc50.csv')
    order = list(meta.groupby('category').target.first().sort_values().index)   # ESC-50 정답 번호 순서
    os.makedirs('figures', exist_ok=True)
    ps.plot_confusion(cm, order, 'figures/confusion_matrix.png', f'혼동행렬: {final_name} (Test 400클립)')
    print(result.round(4).to_string(index=False))
    print('저장:', TEST_FEATURES, RESULT, 'results/test_confusion_matrix.csv', 'figures/confusion_matrix.png')
