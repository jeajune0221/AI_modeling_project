# 탐색 그래프 2개 (2차시 산출물). Train(폴드 1~3, 1,200클립)만 쓴다.
# 사용법: python scripts/explore.py <audio·meta 가 든 폴더, 저장소 맨 위면 .>
#   figures/explore1_by_group.png : 대분류 5개별 ZCR 평균, MFCC 1번 계수 평균의 분포 (상자그림)
#   figures/explore2_pca.png      : 특성 26개를 2차원으로 줄인 산점도 (PCA). 칸마다 대분류 하나만 파란색
import os
import sys
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 스크립트를 불러오기 위한 줄
from preprocess import FEATURE_COLS, load_trainvalid, scaled
from plot_style import BLUE, BLUE_LIGHT, BLUE_DARK, GRAY, GRID, INK, apply
import matplotlib.pyplot as plt

GROUPS = ['동물', '자연·물', '사람', '집 안', '바깥·도시']   # ESC-50 정답 번호 0~9, 10~19, 20~29, 30~39, 40~49
apply()   # 한글 글꼴, 축·글자색

root = sys.argv[1]
meta = pd.read_csv(f'{root}/meta/esc50.csv')
group_of = (meta.groupby('category').target.first() // 10).map(dict(enumerate(GROUPS)))
train, _ = load_trainvalid()                                   # Valid 는 그래프에 쓰지 않는다
train = train.assign(group=train.category.map(group_of))
os.makedirs('figures', exist_ok=True)

# 그래프 1: 대분류별 상자그림 (상자 = 가운데 50%, 굵은 선 = 중앙값, 점 = 멀리 떨어진 값)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, col, label in [(axes[0], 'zcr_mean', 'ZCR 평균 (이웃 샘플의 부호가 바뀐 비율)'),
                       (axes[1], 'mfcc1_mean', 'MFCC 1번 계수 평균')]:
    ax.boxplot([train.loc[train.group == g, col] for g in GROUPS], widths=0.5, patch_artist=True,
               boxprops=dict(facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=1.2),
               medianprops=dict(color=BLUE_DARK, linewidth=2),
               whiskerprops=dict(color=BLUE, linewidth=1.2), capprops=dict(color=BLUE, linewidth=1.2),
               flierprops=dict(marker='o', markersize=3, markerfacecolor=BLUE, markeredgecolor='none', alpha=0.5))
    ax.set_xticks(range(1, len(GROUPS) + 1), GROUPS)
    ax.set_ylabel(label)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle('대분류별 특성 분포 (Train 1,200클립, 대분류마다 240클립)', color=INK)
fig.tight_layout()
fig.savefig('figures/explore1_by_group.png', dpi=150)

# 그래프 2: PCA 2차원. 스케일링 기준값과 PCA 모두 Train 으로만 fit 한다
pca = PCA(n_components=2, random_state=42)
xy = scaled(pca).fit_transform(train[FEATURE_COLS])
ev = pca.explained_variance_ratio_ * 100
fig, axes = plt.subplots(1, 5, figsize=(16, 3.9), sharex=True, sharey=True)
for ax, g in zip(axes, GROUPS):
    on = (train.group == g).values
    ax.scatter(xy[~on, 0], xy[~on, 1], s=8, color=GRAY, linewidths=0)
    ax.scatter(xy[on, 0], xy[on, 1], s=18, color=BLUE, edgecolors='white', linewidths=0.6)
    ax.set_title(g)
    ax.set_xlabel(f'PC1 (분산의 {ev[0]:.1f}%)')
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel(f'PC2 (분산의 {ev[1]:.1f}%)')
fig.suptitle('특성 26개를 2차원으로 줄인 모습 (PCA, Train 1,200클립) · 파란색: 그 대분류, 회색: 나머지', color=INK)
fig.tight_layout()
fig.savefig('figures/explore2_pca.png', dpi=150)
print('저장: figures/explore1_by_group.png, figures/explore2_pca.png | PCA 설명 비율(%):', ev.round(1))
