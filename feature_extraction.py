"""
COVID-19 음성 데이터 특징 추출 스크립트
WAV 파일에서 음향 특징(MFCC, Spectral, ZCR 등)을 추출하여 CSV로 저장
"""
import os
import warnings
import numpy as np
import pandas as pd
import librosa

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")
CSV_PATH = os.path.join(RAW_DIR, "20200413.csv")
AUDIO_DIR = os.path.join(RAW_DIR, "20200413")

SR = 22050  # 샘플링 레이트
N_MFCC = 13  # MFCC 계수 수
AUDIO_TYPES = [
    "breathing-deep", "breathing-shallow",
    "cough-heavy", "cough-shallow",
    "counting-fast", "counting-normal",
    "vowel-a", "vowel-e", "vowel-o",
]


def extract_features_from_audio(file_path, sr=SR):
    """단일 WAV 파일에서 음향 특징 추출"""
    try:
        y, sr = librosa.load(file_path, sr=sr)
    except Exception:
        return None

    if y is None or len(y) < sr * 0.1:  # 0.1초 미만이면 스킵
        return None

    # 정규화
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    features = {}

    # 1) MFCC (13차) + Delta + Delta-Delta
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    for i, (m, d1, d2) in enumerate(zip(mfcc, mfcc_delta, mfcc_delta2)):
        features[f"mfcc_{i+1}_mean"] = np.mean(m)
        features[f"mfcc_{i+1}_std"] = np.std(m)
        features[f"mfcc_delta_{i+1}_mean"] = np.mean(d1)
        features[f"mfcc_delta_{i+1}_std"] = np.std(d1)
        features[f"mfcc_delta2_{i+1}_mean"] = np.mean(d2)
        features[f"mfcc_delta2_{i+1}_std"] = np.std(d2)

    # 2) Spectral Centroid
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features["spectral_centroid_mean"] = np.mean(spec_cent)
    features["spectral_centroid_std"] = np.std(spec_cent)

    # 3) Spectral Bandwidth
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features["spectral_bandwidth_mean"] = np.mean(spec_bw)
    features["spectral_bandwidth_std"] = np.std(spec_bw)

    # 4) Spectral Rolloff
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features["spectral_rolloff_mean"] = np.mean(spec_rolloff)
    features["spectral_rolloff_std"] = np.std(spec_rolloff)

    # 5) Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    # 6) RMS Energy
    rms = librosa.feature.rms(y=y)[0]
    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    # 7) Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = np.mean(chroma)
    features["chroma_std"] = np.std(chroma)

    return features


def extract_all_features():
    """전체 참여자의 음향 특징을 추출하여 DataFrame 반환"""
    metadata = pd.read_csv(CSV_PATH)
    all_rows = []
    total = len(metadata)

    for idx, row in metadata.iterrows():
        pid = row["id"]
        participant_dir = os.path.join(AUDIO_DIR, pid)

        if not os.path.isdir(participant_dir):
            print(f"  [{idx+1}/{total}] SKIP {pid} - 폴더 없음")
            continue

        print(f"  [{idx+1}/{total}] 처리 중: {pid}")
        combined = {"id": pid}

        for audio_type in AUDIO_TYPES:
            wav_path = os.path.join(participant_dir, f"{audio_type}.wav")
            if not os.path.exists(wav_path):
                continue

            feats = extract_features_from_audio(wav_path)
            if feats is None:
                continue

            # 접두어 붙여서 구분
            prefix = audio_type.replace("-", "_")
            for k, v in feats.items():
                combined[f"{prefix}__{k}"] = v

        # 메타데이터 추가
        combined["age"] = row.get("a", None)
        combined["gender"] = 1 if row.get("g") == "male" else 0
        combined["covid_status"] = row.get("covid_status", "unknown")

        # 기저질환
        for col in ["diabetes", "asthma", "smoker", "ht", "fever"]:
            val = row.get(col, None)
            if pd.isna(val) or val == "":
                combined[col] = 0
            else:
                combined[col] = 1

        all_rows.append(combined)

    df = pd.DataFrame(all_rows)
    return df


def main():
    print("=" * 60)
    print("COVID-19 음성 데이터 특징 추출 시작")
    print("=" * 60)

    df = extract_all_features()

    os.makedirs(FEATURES_DIR, exist_ok=True)
    out_path = os.path.join(FEATURES_DIR, "features.csv")
    df.to_csv(out_path, index=False)

    print("=" * 60)
    print(f"완료! {len(df)}명의 특징 추출 → {out_path}")
    print(f"특징 수: {len([c for c in df.columns if c not in ['id', 'covid_status']])}개")
    print(f"클래스 분포:\n{df['covid_status'].value_counts().to_string()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
