"""
CSV → SQLite DB 변환 스크립트
20200413.csv → covid_audio.db (participants 테이블)
"""
import os
import sqlite3
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "raw", "20200413.csv")
DB_PATH = os.path.join(BASE_DIR, "covid_audio.db")


def build_db():
    df = pd.read_csv(CSV_PATH)

    # 컬럼명을 의미있는 이름으로 변환
    column_map = {
        "id": "participant_id",
        "l_c": "country",
        "a": "age",
        "record_date": "record_date",
        "covid_status": "covid_status",
        "iF": "informed_consent",
        "ep": "participation_consent",
        "g": "gender",
        "l_s": "state_province",
        "dT": "data_type",
        "l_l": "city",
        "diabetes": "diabetes",
        "asthma": "asthma",
        "smoker": "smoker",
        "ht": "hypertension",
        "fever": "fever",
    }
    df = df.rename(columns=column_map)

    # 불리언/결측값 정리
    for col in ["diabetes", "asthma", "smoker", "hypertension", "fever"]:
        df[col] = df[col].apply(lambda x: 1 if x is True or x == "True" or x == True else 0)

    df["city"] = df["city"].fillna("")
    df["informed_consent"] = df["informed_consent"].astype(str)
    df["participation_consent"] = df["participation_consent"].fillna("").astype(str)

    # 음성 파일 수 계산
    audio_dir = os.path.join(BASE_DIR, "data", "raw", "20200413")
    audio_counts = []
    for _, row in df.iterrows():
        pid = row["participant_id"]
        pdir = os.path.join(audio_dir, pid)
        if os.path.isdir(pdir):
            wav_count = len([f for f in os.listdir(pdir) if f.endswith(".wav")])
            audio_counts.append(wav_count)
        else:
            audio_counts.append(0)
    df["audio_file_count"] = audio_counts

    # 나이대 추가
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 120],
        labels=["25세이하", "26-35세", "36-45세", "46-55세", "56세이상"],
    )
    df["age_group"] = df["age_group"].astype(str)

    # 기저질환 수 합산
    df["comorbidity_count"] = df[["diabetes", "asthma", "smoker", "hypertension", "fever"]].sum(axis=1).astype(int)

    # SQLite 저장
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("participants", conn, if_exists="replace", index=False)

    # 확인
    count = pd.read_sql("SELECT COUNT(*) as cnt FROM participants", conn).iloc[0, 0]
    print(f"DB 생성 완료: {DB_PATH}")
    print(f"총 {count}행 저장")
    print(f"컬럼: {list(df.columns)}")
    conn.close()


if __name__ == "__main__":
    build_db()
