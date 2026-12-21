# 전처리 규칙 (2차시 산출물)
# 1) 특성은 FEATURE_COLS 26개만 쓴다. META_COLS 는 특성이 아니다.
#    - category: 정답 자체 / filename: 끝 숫자가 정답 번호 / src_file, fold: 녹음·분할 정보 / silence_ratio: 확인용
# 2) 분할은 폴드 번호로 한다: Train = 폴드 1~3, Valid = 폴드 4. Test(폴드 5)는 최종 판정 때만 따로 만든다.
# 3) 스케일링 기준값(평균·표준편차)은 Pipeline 안에서 Train 으로만 구한다 (fit 은 Train 에만 한다).
# 실행하면(python scripts/preprocess.py) 결측·무음·이상치 확인 숫자와 스케일링 기준값 비교용 숫자를 출력한다.
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

META_COLS = ['filename', 'fold', 'category', 'src_file', 'silence_ratio']
FEATURE_COLS = ([f'mfcc{i}_mean' for i in range(1, 13)]    # MFCC 1~12번 계수의 평균 (0번은 원래 방법처럼 뺌)
                + [f'mfcc{i}_std' for i in range(1, 13)]   # MFCC 1~12번 계수의 표준편차
                + ['zcr_mean', 'zcr_std'])                 # ZCR(이웃 샘플의 부호가 바뀐 비율)의 평균·표준편차


def load_trainvalid(path='data/features_trainvalid.csv'):
    """특성 파일을 읽어 Train(폴드 1~3), Valid(폴드 4) 표 두 개로 나눈다."""
    d = pd.read_csv(path)
    assert list(d.columns) == META_COLS + FEATURE_COLS, '열 구성이 예상과 다릅니다'
    assert set(d.fold) <= {1, 2, 3, 4}, '폴드 5(Test)가 섞여 있습니다'
    assert not d.isna().any().any(), '결측값이 있습니다'
    return d[d.fold.isin([1, 2, 3])], d[d.fold == 4]


def scaled(model):
    """스케일링 + 모델을 Pipeline 하나로 묶는다. fit(Train) 하면 Train 으로만 평균·표준편차를 구한다."""
    return Pipeline([('scale', StandardScaler()), ('model', model)])


if __name__ == '__main__':
    train, valid = load_trainvalid()
    print('Train:', train.shape, '| Valid:', valid.shape, '| 결측: 0개 (load_trainvalid 에서 검사)')

    # 무음: 값이 정확히 0인 샘플이 절반 넘는 클립
    for name, d in [('Train', train), ('Valid', valid)]:
        s = d[d.silence_ratio > 0.5]
        print(f'{name} 무음이 절반 넘는 클립: {len(s)}개 / 많은 클래스:', s.category.value_counts().head(5).to_dict())

    # 이상치: Train 평균·표준편차로 z점수를 구해, |z| > 5 (평균에서 표준편차 5배 넘게 떨어진 값)가 있는 클립
    mu, sd = train[FEATURE_COLS].mean(), train[FEATURE_COLS].std(ddof=0)
    for name, d in [('Train', train), ('Valid', valid)]:
        far = ((d[FEATURE_COLS] - mu) / sd).abs() > 5
        out = d[far.any(axis=1)]
        cnt = far.sum()
        print(f'{name} |z|>5 값이 있는 클립: {len(out)}개 / 많은 특성:', cnt[cnt > 0].sort_values(ascending=False).head(5).to_dict(),
              '/ 많은 클래스:', out.category.value_counts().head(5).to_dict())

    # 스케일링 기준값 비교용 숫자 (학생이 직접 비교): 처음 3개 특성의 평균
    sc = StandardScaler().fit(train[FEATURE_COLS])   # Pipeline 첫 단계가 Train 으로 fit 할 때와 같은 계산
    print('스케일러 평균    :', sc.mean_[:3].round(3))
    print('Train 평균       :', train[FEATURE_COLS].mean().values[:3].round(3))
    print('Train+Valid 평균 :', pd.concat([train, valid])[FEATURE_COLS].mean().values[:3].round(3))
