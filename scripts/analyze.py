# 4차시 분석: 최종 후보 모델 하나를 Train 으로 학습하고 Valid 로 자세히 본다.
# 사용법: python scripts/analyze.py ["모델 이름"]   (이름을 안 주면 scoreboard.csv 1위 모델)
#   1) 임계값: '위험 소리 6종 중 하나일 확률'의 합이 기준값을 넘으면 알림을 보낸다고 하고,
#      기준값을 옮겨 가며 알림의 정밀도·재현율을 본다 → results/threshold_important.csv, figures/threshold_important.png
#      (SVM 은 확률을 바로 내지 않아서 CalibratedClassifierCV 로 확률을 구한다. train.py 의 danger_proba)
#   2) 예산 K: 위험 소리일 확률이 가장 높은 K개에만 알림을 보내면 그중 진짜 위험 소리가 몇 개인지,
#      무작위로 K개 골랐을 때보다 몇 배인지 → results/budget_k.csv
#   3) 혼동행렬: 위험 소리/나머지 2×2 (모델이 답한 종류 기준) → results/valid_danger_confusion.csv,
#      50종 전체 → figures/confusion_matrix_valid.png
#   4) 특성 중요도(퍼뮤테이션): Valid 에서 특성 하나를 마구 섞었을 때 정확도가 얼마나 떨어지는지
#      → results/permutation_importance.csv, figures/importance.png
#   5) 자주 헷갈린 클래스 쌍 상위 15개, 위험 소리 6종의 클래스별 '종류까지 맞힌 비율'
#      → results/valid_confusions.csv, results/valid_important_recall.csv
import os
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 스크립트를 불러오기 위한 줄
from preprocess import FEATURE_COLS, load_trainvalid
from train import IMPORTANT, MODELS, danger_proba
import plot_style as ps
import matplotlib.pyplot as plt

K_BUDGET = 3   # 예산 K: 농장 주인이 하루에 달려갈 수 있는 횟수 (보고서 1장에서 학생이 정한 값)

if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else pd.read_csv('scoreboard.csv')['모델'].iloc[0]
    found = {n: m for _, n, _, m in MODELS}
    if name not in found:
        sys.exit(f'모델 이름이 없습니다: {name}\n고를 수 있는 이름: {list(found)}')

    train, valid = load_trainvalid()
    Xtr, ytr, Xva, yva = train[FEATURE_COLS], train.category, valid[FEATURE_COLS], valid.category
    model = clone(found[name]).fit(Xtr, ytr)          # 학습은 Train 으로만
    pred = model.predict(Xva)
    truth = yva.isin(IMPORTANT).values                # 진짜 위험 소리인 클립 48개
    os.makedirs('results', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    ps.apply()
    print('분석할 모델:', name)

    # 1) 임계값: 위험 소리 알림의 정밀도(알림 중 진짜 위험 소리 비율)와 재현율(위험 소리 중 알림이 간 비율)
    p_imp = danger_proba(model, Xtr, ytr, Xva)        # 6종 중 하나일 확률 (확률을 못 내는 모델이면 None)
    if p_imp is not None:
        rows = []
        for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
            alert = p_imp >= t
            hit = int((alert & truth).sum())
            rows.append({'threshold': t, 'alerts': int(alert.sum()),
                         'precision': hit / alert.sum() if alert.sum() else np.nan,
                         'recall': hit / truth.sum()})
        th = pd.DataFrame(rows)
        th.round(4).to_csv('results/threshold_important.csv', index=False)

        fig, ax = plt.subplots(figsize=(7.5, 4))
        for col, color, label, dy in [('precision', ps.BLUE, '정밀도', -14), ('recall', ps.ORANGE, '재현율', 10)]:
            ok = th[col].notna()
            ax.plot(th.threshold[ok], th[col][ok] * 100, color=color, linewidth=2, marker='o', markersize=4)
            ax.annotate(label, (th.threshold[ok].iloc[0], th[col][ok].iloc[0] * 100), xytext=(6, dy),
                        textcoords='offset points', va='center', color=ps.INK)   # 이름표는 첫 점 옆 (선 끝은 0에서 겹침)
        ax.set_xlim(0, th.threshold[th.alerts > 0].max() + 0.1)   # 알림이 하나도 없는 기준값 구간은 잘라서 보여 줌 (표에는 다 있음)
        ax.set_ylim(0, 105)
        ax.set_xlabel('알림 기준값 (위험 소리일 확률이 이 값 이상이면 알림)')
        ax.set_ylabel('%')
        ax.grid(color=ps.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f'위험 소리 알림의 정밀도·재현율 (Valid, 위험 소리 {truth.sum()}클립)', loc='left')
        fig.tight_layout()
        fig.savefig('figures/threshold_important.png', dpi=150)
        print('저장: results/threshold_important.csv, figures/threshold_important.png')

        # 2) 예산 K: 확률이 높은 순서로 K개만 알림. 무작위로 K개 고르면 평균 K × (48/400)개가 위험 소리다
        rank = np.argsort(-p_imp, kind='stable')      # 위험 소리일 확률이 높은 클립부터
        base = truth.mean()
        rows = []
        for k in sorted({K_BUDGET, int(truth.sum())}):   # 학생이 정한 K, 그리고 위험 소리 수(48)만큼 보냈을 때
            hits = int(truth[rank[:k]].sum())
            rows.append({'K': k, 'hits': hits, 'random_expected': round(k * base, 2),
                         'lift': round(hits / k / base, 2)})
        pd.DataFrame(rows).to_csv('results/budget_k.csv', index=False)
        print('저장: results/budget_k.csv')
    else:
        print('이 모델은 확률을 내지 않아 임계값·예산 K 분석을 건너뜁니다.')

    # 3) 혼동행렬. 2×2: 모델이 답한 종류가 위험 소리 6종 중 하나면 '알림'
    alert = np.isin(pred, IMPORTANT)
    cm2 = pd.DataFrame([[int((alert & truth).sum()), int((~alert & truth).sum())],
                        [int((alert & ~truth).sum()), int((~alert & ~truth).sum())]],
                       index=['정답: 위험 소리', '정답: 나머지'], columns=['예측: 위험 소리(알림)', '예측: 나머지'])
    cm2.to_csv('results/valid_danger_confusion.csv')
    # 50종 전체. 클래스 순서는 ESC-50 정답 번호 순서(파일 이름 끝 숫자)로, 같은 대분류끼리 모인다. 순서에만 쓰고 특성으로는 안 쓴다
    order = list(valid.assign(target=valid.filename.str.extract(r'-(\d+)\.wav$', expand=False).astype(int))
                 .groupby('category').target.first().sort_values().index)
    cm = pd.DataFrame(confusion_matrix(yva, pred, labels=order), index=order, columns=order)
    ps.plot_confusion(cm, order, 'figures/confusion_matrix_valid.png', f'혼동행렬: {name} (Valid 400클립)')
    print('저장: results/valid_danger_confusion.csv, figures/confusion_matrix_valid.png')

    # 4) 퍼뮤테이션 특성 중요도 (Valid 에서, 10번 반복 평균)
    pi = permutation_importance(model, Xva, yva, n_repeats=10, random_state=42, scoring='accuracy')
    imp = (pd.DataFrame({'feature': FEATURE_COLS, 'accuracy_drop': pi.importances_mean, 'std': pi.importances_std})
           .sort_values('accuracy_drop', ascending=False))
    imp.round(4).to_csv('results/permutation_importance.csv', index=False)
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(top.feature, top.accuracy_drop * 100, xerr=top['std'] * 100, height=0.6, color=ps.BLUE,
            error_kw=dict(ecolor=ps.INK2, elinewidth=1, capsize=0))
    ax.set_yticks(range(len(top)), top.feature, color=ps.INK)
    ax.set_xlabel('섞었을 때 Valid 정확도가 떨어진 정도 (%p, 10번 평균 ± 표준편차)')
    ax.grid(axis='x', color=ps.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title('특성 중요도 상위 10개 (퍼뮤테이션)', loc='left')
    fig.tight_layout()
    fig.savefig('figures/importance.png', dpi=150)
    print('저장: results/permutation_importance.csv, figures/importance.png')

    # 5) 자주 헷갈린 쌍, 위험 소리 클래스별 '종류까지 맞힌 비율'
    pairs = pd.DataFrame({'정답': yva.values, '예측': pred})
    pairs = pairs[pairs['정답'] != pairs['예측']].value_counts().head(15).rename('개수').reset_index()
    pairs.to_csv('results/valid_confusions.csv', index=False)
    rec = pd.DataFrame([{'class': c, 'n': int((yva == c).sum()), 'recall': float(np.mean(pred[(yva == c).values] == c))}
                        for c in IMPORTANT])
    rec.round(4).to_csv('results/valid_important_recall.csv', index=False)
    print('저장: results/valid_confusions.csv, results/valid_important_recall.csv')
