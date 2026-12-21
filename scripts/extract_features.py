# ESC-50 50종 -> 원래 방법(Piczak 2015) 특성 26개 CSV
# 원래 방법 코드: github.com/karoldvl/paper-2015-esc-dataset 의 노트북 (Clip 클래스, create_set 함수)
#   - 44.1kHz, 프레임 간격 512, 멜 스펙트로그램(FFT 2048, 멜 128개) -> 로그 -> MFCC 13개
#   - MFCC 0번을 뺀 12개의 평균·표준편차 + ZCR 평균·표준편차 = 26개
# 사용법: python scripts/extract_features.py <audio·meta 가 든 폴더, 저장소 맨 위면 .> <출력 CSV> <폴드 번호들, 예: 1 2 3 4>
# 규칙: Test(폴드 5)는 최종 판정 전까지 읽지 않는다 -> 폴드 5가 인자로 들어오면 중단한다. 폴드 5는 final_test.py 에서만 읽는다.
import os
import sys
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 같은 폴더의 preprocess.py 를 불러오기 위한 줄
from preprocess import FEATURE_COLS

RATE = 44100           # ESC-50 녹음은 모두 44.1kHz
FRAME = 512            # 프레임 간격(샘플 수)
N_SAMPLES = RATE * 5   # 5초 = 220,500샘플


def load_clip(path):
    """16비트 정수로 읽어 5초에 맞추고, 원래 코드와 같은 식으로 실수로 바꾼다."""
    x, sr = sf.read(path, dtype='int16')
    assert sr == RATE and x.ndim == 1
    x = np.pad(x[:N_SAMPLES], (0, max(0, N_SAMPLES - len(x))))   # 5초보다 짧으면 뒤를 0(무음)으로 채움
    raw = (x + 0.5) / (0x7FFF + 0.5)                             # 원래 코드의 변환: 값이 0이 되는 샘플이 없음
    return x, raw


def mfcc_frames(raw):
    """프레임마다 MFCC 13개를 구한다. 결과 모양: (프레임 수, 13)"""
    # pad_mode='reflect': librosa 0.9 전까지의 기본값. 0.9부터 기본값이 0으로 채우기('constant')로 바뀌어서 원래 코드에 맞춰 직접 정함
    mel = librosa.feature.melspectrogram(y=raw, sr=RATE, n_fft=2048, hop_length=FRAME, n_mels=128, pad_mode='reflect')
    log_mel = librosa.power_to_db(mel)   # 원래 코드의 librosa.logamplitude 와 같은 계산 (함수 이름만 바뀜)
    return librosa.feature.mfcc(S=log_mel, n_mfcc=13).T


def zcr_frames(raw):
    """512샘플씩 끊어서, 이웃한 두 샘플의 부호가 바뀐 비율(ZCR)을 프레임마다 구한다."""
    n_frames = int(np.ceil(N_SAMPLES / FRAME))   # 431개 (마지막 프레임은 340샘플)
    return np.array([np.mean(0.5 * np.abs(np.diff(np.sign(raw[i * FRAME:(i + 1) * FRAME]))))
                     for i in range(n_frames)])


def clip_features(raw):
    """프레임별 값을 클립 하나당 숫자 26개로 요약한다 (MFCC 0번은 원래 코드처럼 뺀다)."""
    m, z = mfcc_frames(raw), zcr_frames(raw)
    return np.concatenate([m.mean(axis=0)[1:], m.std(axis=0)[1:], [z.mean(), z.std()]])


def extract(root, folds, allow_test=False):
    """고른 폴드의 클립마다 특성 26개와 확인용 열을 뽑아 표로 돌려준다.
    폴드 5(Test)는 allow_test=True 일 때만 읽는다 — final_test.py 만 그렇게 부른다."""
    if 5 in folds and not allow_test:
        sys.exit("폴드 5(Test)는 최종 판정 전에는 읽지 않습니다.")  # CLAUDE.md 규칙

    meta = pd.read_csv(f'{root}/meta/esc50.csv')
    meta = meta[meta.fold.isin(folds)].reset_index(drop=True)   # 50종 전체 중 고른 폴드만

    rows, silence = [], []
    for r in meta.itertuples():
        x, raw = load_clip(f'{root}/audio/{r.filename}')
        rows.append(clip_features(raw))
        silence.append(np.mean(x == 0))   # 확인용: 값이 정확히 0인 샘플 비율(디지털 무음). 특성으로 쓰지 않음

    return pd.concat([meta[['filename', 'fold', 'category', 'src_file']],
                      pd.DataFrame({'silence_ratio': silence}),
                      pd.DataFrame(rows, columns=FEATURE_COLS)], axis=1)


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    res = extract(root, [int(f) for f in sys.argv[3:]])
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)   # 저장할 폴더(data/)가 없으면 만든다
    res.to_csv(out, index=False)
    print(res.shape, 'NaN:', int(res.isna().sum().sum()))
