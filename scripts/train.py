# 3차시: 기준선 2개 + 모델을 같은 Train 으로 학습하고 같은 Valid 로 채점해 scoreboard.csv 에 남긴다.
# 사용법: python scripts/train.py
#   - 결과: scoreboard.csv (Valid 정확도 순위표), figures/scoreboard.png (순위표 막대그래프)
#   - Test(폴드 5)는 읽지 않는다 (load_trainvalid 가 폴드 1~4만 허락한다)
#   - 원래 방법 3개(k-NN, 랜덤 포레스트, SVM)는 Piczak 2015 노트북 설정 그대로, 스케일링 없이 쓴다
#   - 로지스틱 회귀와 '내 방법'은 스케일링 Pipeline 안에서 학습한다 (기준값은 Train 으로만)
#   - '내 방법' 2개는 4차시에 추가: 특성 스케일링, SVM 을 RBF 커널로 바꾸고 C 는 overfit.py 결과로 고름
#   - 위험 소리 알림 지표(정밀도·재현율·F1·AUC)도 함께 남긴다: 모델이 답한 종류가 위험 소리 6종 중 하나면 '알림'
import os
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 스크립트를 불러오기 위한 줄
from preprocess import FEATURE_COLS, load_trainvalid, scaled
import plot_style as ps
import matplotlib.pyplot as plt

# 농장 위험 소리 6종 (보고서 1장 문제 정의, TOPIC_CARD.md). 놓치면 더 비싼 오류라 따로 본다.
#   위험한 동물: dog(개 짖음), crow(까마귀) / 위험한 상황: crackling_fire(불 타는 소리), glass_breaking(유리 깨짐),
#   door_wood_creaks(나무 문 삐걱), thunderstorm(천둥·폭풍). 바꾸면 train.py → analyze.py 순서로 다시 실행한다.
IMPORTANT = ['dog', 'crow', 'crackling_fire', 'glass_breaking', 'door_wood_creaks', 'thunderstorm']
BEST_C = 3   # overfit.py 에서 Valid 정확도가 가장 높았던 C (results/overfit_svm_c.csv)


class HumanRule:
    """사람이 만든 규칙 기준선. ※ AI가 넣어 둔 임시 규칙이다 — 학생이 직접 정해서 바꿀 것.
    Train 의 클래스별 중앙값을 보고 정함: ZCR 평균은 귀뚜라미(0.179), MFCC 1번 평균은 비행기(230)가 가장 높다."""

    def fit(self, X, y):
        return self   # 규칙이라 데이터에서 배우는 것이 없다

    def predict(self, X):
        return np.where(X['zcr_mean'] > 0.16, 'crickets',           # 부호가 아주 자주 바뀌는 소리 → 귀뚜라미
               np.where(X['mfcc1_mean'] > 200, 'airplane', 'dog'))  # MFCC 1번 평균이 아주 높으면 비행기, 나머지는 개


MODELS = [  # (종류, 이름, 설정, 모델)
    ('기준선', '아무것도 안 함', '가장 많은 클래스 하나만 찍기', DummyClassifier(strategy='most_frequent')),
    ('기준선', '사람 규칙 (AI 임시)', 'ZCR 평균 > 0.16 → 귀뚜라미, MFCC1 평균 > 200 → 비행기, 나머지 → 개', HumanRule()),
    ('모델', 'k-NN (원래 방법)', 'k=8, 스케일링 없음', KNeighborsClassifier(n_neighbors=8)),
    ('모델', '랜덤 포레스트 (원래 방법)', '나무 500개, 스케일링 없음', RandomForestClassifier(n_estimators=500, random_state=42)),
    ('모델', 'SVM (원래 방법)', '선형 커널, C=0.1, 스케일링 없음', SVC(kernel='linear', C=0.1, random_state=42)),
    ('모델', '로지스틱 회귀', '스케일링 + 기본 설정(C=1.0)', scaled(LogisticRegression(max_iter=5000))),
    ('내 방법', 'k-NN + 스케일링 (내 방법)', 'k=8, 특성 스케일링 추가', scaled(KNeighborsClassifier(n_neighbors=8))),
    ('내 방법', 'SVM RBF + 스케일링 (내 방법)', f'RBF 커널, C={BEST_C}, 특성 스케일링 추가',
     scaled(SVC(kernel='rbf', C=BEST_C))),
]


def danger_proba(model, X_train, y_train, X):
    """'위험 소리 6종 중 하나일 확률' = 6종 확률의 합. model 은 이미 학습된 모델이다.
    확률을 내는 모델은 그 확률을 쓰고, SVM 처럼 점수만 내는 모델은 Train 안의 5조각 교차검증으로
    점수를 확률로 바꾸는 법을 배운다(CalibratedClassifierCV, scikit-learn 1.9 권장 방식).
    확률도 점수도 내지 않는 모델(사람 규칙)은 None 을 돌려준다."""
    if hasattr(model, 'predict_proba'):
        prob_model = model
    elif hasattr(model, 'decision_function'):
        prob_model = CalibratedClassifierCV(clone(model), ensemble=False).fit(X_train, y_train)
    else:
        return None
    proba = prob_model.predict_proba(X)
    cols = [list(prob_model.classes_).index(c) for c in IMPORTANT]
    return proba[:, cols].sum(axis=1)


def alert_scores(y_true, y_pred, p_danger):
    """위험 소리 알림 성적. 모델이 답한 종류가 위험 소리 6종 중 하나면 '알림'으로 본다.
    정밀도 = 알림 중 진짜 위험 소리 비율, 재현율 = 진짜 위험 소리 중 알림이 간 비율, F1 = 둘의 조화평균,
    AUC = '위험 소리일 확률' 순서로 위험 소리와 나머지를 얼마나 잘 가르는지 (0.5 = 무작위, 1 = 완벽).
    확률이 없으면(p_danger 가 None) AUC 는 비워 둔다."""
    truth = np.isin(y_true, IMPORTANT).astype(int)
    alert = np.isin(y_pred, IMPORTANT).astype(int)
    return {'precision': precision_score(truth, alert, zero_division=0),   # 알림을 한 번도 안 보내면 0
            'recall': recall_score(truth, alert),
            'f1': f1_score(truth, alert, zero_division=0),
            'auc': roc_auc_score(truth, p_danger) if p_danger is not None else np.nan}


if __name__ == '__main__':
    train, valid = load_trainvalid()
    Xtr, ytr, Xva, yva = train[FEATURE_COLS], train.category, valid[FEATURE_COLS], valid.category
    assert set(IMPORTANT) <= set(ytr), '위험 소리 이름이 데이터의 클래스 이름과 다릅니다 (철자 확인)'
    imp = yva.isin(IMPORTANT).values   # Valid 에서 위험 소리인 클립 (6종 × 8 = 48개)

    rows = []
    for kind, name, setting, model in MODELS:
        model.fit(Xtr, ytr)                           # 학습은 Train 으로만
        ptr, pva = model.predict(Xtr), model.predict(Xva)
        a = alert_scores(yva.values, pva, danger_proba(model, Xtr, ytr, Xva))
        rows.append({'종류': kind, '모델': name, '설정': setting,
                     'train_accuracy': accuracy_score(ytr, ptr),
                     'valid_accuracy': accuracy_score(yva, pva),
                     'valid_macro_f1': f1_score(yva, pva, average='macro', zero_division=0),
                     'valid_important_recall': float(np.mean(pva[imp] == yva.values[imp])),  # 위험 소리 48클립 중 종류까지 맞힌 비율
                     'valid_alert_precision': a['precision'], 'valid_alert_recall': a['recall'],
                     'valid_alert_f1': a['f1'], 'valid_alert_auc': a['auc']})
        print('완료:', name)

    # 순위: 1순위 Valid 정확도, 같으면 위험 소리를 종류까지 맞힌 비율
    board = (pd.DataFrame(rows)
             .sort_values(['valid_accuracy', 'valid_important_recall'], ascending=False)
             .reset_index(drop=True))
    board.insert(0, '순위', board.index + 1)
    board.round(4).to_csv('scoreboard.csv', index=False)

    # 순위표 막대그래프 (필수 그림). 1위가 맨 위. 기준선은 연한 회색, 원래 방법·로지스틱은 진한 회색, 내 방법은 파랑
    ps.apply()
    colors = {'기준선': ps.GRAY, '모델': ps.GRAY_DARK, '내 방법': ps.BLUE}
    y = np.arange(len(board))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.barh(y, board.valid_accuracy * 100, height=0.6, color=board['종류'].map(colors))
    ax.set_yticks(y, board['모델'], color=ps.INK)
    ax.set_xlabel('Valid 정확도 (%)')
    ax.grid(axis='x', color=ps.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()],
              labels=['기준선', '원래 방법·로지스틱', '내 방법'], frameon=False, loc='lower right')
    ax.set_title('순위표 (Valid 400클립)', loc='left')
    fig.tight_layout()
    os.makedirs('figures', exist_ok=True)
    fig.savefig('figures/scoreboard.png', dpi=150)
    print('저장: scoreboard.csv, figures/scoreboard.png')
