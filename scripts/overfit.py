# 4차시 과적합 실험: SVM(RBF 커널 + 스케일링)의 C 하나만 바꿔 가며 Train·Valid 정확도를 나란히 본다.
# 사용법: python scripts/overfit.py
#   - 결과: results/overfit_svm_c.csv, figures/overfit_svm_c.png
#   - C가 클수록 Train 을 더 딱 맞추려고 한다 → Train 정확도는 오르지만 Valid 는 어느 순간부터 안 오르거나 떨어진다(과적합)
#   - Valid 정확도가 가장 높은 C 를 train.py 의 'SVM RBF + 스케일링 (내 방법)'에 쓴다 (같으면 작은 C)
import os
import sys
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 스크립트를 불러오기 위한 줄
from preprocess import FEATURE_COLS, load_trainvalid, scaled
import plot_style as ps
import matplotlib.pyplot as plt

C_VALUES = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]

if __name__ == '__main__':
    train, valid = load_trainvalid()
    Xtr, ytr, Xva, yva = train[FEATURE_COLS], train.category, valid[FEATURE_COLS], valid.category

    rows = []
    for c in C_VALUES:
        model = scaled(SVC(kernel='rbf', C=c)).fit(Xtr, ytr)   # 스케일링 기준값은 Train 으로만
        rows.append({'C': c,
                     'train_accuracy': accuracy_score(ytr, model.predict(Xtr)),
                     'valid_accuracy': accuracy_score(yva, model.predict(Xva))})
    res = pd.DataFrame(rows)
    best = res.loc[res.valid_accuracy.idxmax()]   # Valid 최고. 같은 값이 여럿이면 앞쪽(작은 C)
    os.makedirs('results', exist_ok=True)
    res.round(4).to_csv('results/overfit_svm_c.csv', index=False)

    # 그림: 두 선의 오른쪽 끝에 이름을 붙인다
    ps.apply()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for col, color, label in [('train_accuracy', ps.BLUE, 'Train'), ('valid_accuracy', ps.ORANGE, 'Valid')]:
        ax.plot(res.C, res[col] * 100, color=color, linewidth=2, marker='o', markersize=5)
        ax.annotate(label, (res.C.iloc[-1], res[col].iloc[-1] * 100), xytext=(8, 0), textcoords='offset points',
                    va='center', color=ps.INK)
    ax.axvline(best.C, color=ps.AXIS, linewidth=1)
    ax.annotate(f'Valid 최고 C={best.C:g}', (best.C, 5), xytext=(5, 0), textcoords='offset points', color=ps.INK2)
    ax.set_xscale('log')
    ax.set_ylim(0, 105)
    ax.set_xlabel('C (클수록 Train 에 더 딱 맞춤, 로그 눈금)')
    ax.set_ylabel('정확도 (%)')
    ax.grid(color=ps.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title('과적합 실험: SVM(RBF + 스케일링)의 C에 따른 정확도', loc='left')
    fig.tight_layout()
    os.makedirs('figures', exist_ok=True)
    fig.savefig('figures/overfit_svm_c.png', dpi=150)
    print(res.round(4).to_string(index=False))
    print('Valid 최고 C:', best.C)
