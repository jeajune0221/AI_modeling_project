# ESC-50 메타데이터로 분할표(data/split.csv)를 만들고, 데이터 크기·열·정답 비율을 출력한다.
# 사용법: python scripts/make_split.py <audio·meta 가 든 폴더, 저장소 맨 위면 .> <출력 CSV>
# 오디오는 읽지 않는다 (파일명·폴드·클래스·원본 번호만 사용).
import os
import sys
import pandas as pd

root, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)   # 저장할 폴더(data/)가 없으면 만든다
meta = pd.read_csv(f'{root}/meta/esc50.csv')
print('원본 메타데이터 크기:', meta.shape, '| 열:', list(meta.columns))

split = meta[['filename', 'fold', 'category', 'src_file']].copy()
# CLAUDE.md 분할 규칙: Train = 폴드 1~3, Valid = 폴드 4, Test = 폴드 5
split['split'] = split.fold.map({1: 'train', 2: 'train', 3: 'train', 4: 'valid', 5: 'test'})
split.to_csv(out, index=False)

print('클래스 수:', split.category.nunique())
print('클래스당 클립 수:', sorted(split.category.value_counts().unique().tolist()))
print('분할별 클립 수:', split.split.value_counts().to_dict())

# 같은 원본 녹음(src_file)이 Train/Valid/Test 경계를 넘는지 확인 (누수 가능성)
n_split = split.groupby('src_file').split.nunique()
cross = n_split[n_split > 1].index
print('분할 경계를 넘는 원본 녹음:', len(cross), '개 / 해당 클립:', int(split.src_file.isin(cross).sum()), '개')
