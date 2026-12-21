# 그림 공통 설정: 한글 글꼴과 색. 모든 그림 스크립트가 같은 모양을 쓰도록 한곳에 모았다.
import logging
import matplotlib
matplotlib.use('Agg')   # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt

BLUE, BLUE_LIGHT, BLUE_DARK = '#257de0', '#cce3fd', '#1757ac'   # 강조색(파랑)과 그 밝은·진한 단계
ORANGE = '#f47230'                                             # 선이 두 개일 때 두 번째 색
GRAY_DARK, GRAY, GRID, AXIS = '#8f8f8f', '#d4d4d4', '#e7e7e7', '#c2c2c2'
INK, INK2 = '#191919', '#666666'                               # 글자색 (진한·연한)


def apply():
    """한글 글꼴과 축·글자색을 설정한다. 그림을 그리기 전에 한 번 부른다."""
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # 없는 글꼴 경고 숨김
    plt.rcParams.update({
        'font.family': ['AppleGothic', 'Malgun Gothic', 'NanumGothic', 'Noto Sans CJK KR', 'DejaVu Sans'],  # 맥·윈도우·리눅스 한글 글꼴
        'axes.unicode_minus': False,
        'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
        'xtick.color': INK2, 'ytick.color': INK2,
        'axes.spines.top': False, 'axes.spines.right': False,
    })


def plot_confusion(cm, order, path, title):
    """혼동행렬 그림 (행: 정답, 열: 예측). analyze.py(Valid)와 final_test.py(Test)가 같이 쓴다.
    order 는 클래스를 놓을 순서 (ESC-50 정답 번호 순서면 같은 대분류끼리 모인다)."""
    cm = cm.loc[order, order]
    apply()
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm.values, cmap='Blues', vmin=0)   # 한 가지 색, 진할수록 클립이 많음
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=6)
    ax.set_yticks(range(len(order)), order, fontsize=6)
    ax.set_xlabel('예측')
    ax.set_ylabel('정답')
    ax.set_title(title, loc='left')
    fig.colorbar(im, ax=ax, shrink=0.6, label='클립 수')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
