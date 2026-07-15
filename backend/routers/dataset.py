import numpy as np
from fastapi import APIRouter

from services import ml_assets

router = APIRouter(prefix="/api/dataset", tags=["dataset"])

COMORBIDITY_COLS = ["diabetes", "asthma", "smoker", "ht", "fever"]


@router.get("/summary")
def dataset_summary():
    df = ml_assets.load_features()
    if df is None:
        return {"available": False}

    class_counts = df["covid_status"].value_counts()

    counts, edges = np.histogram(df["age"].dropna(), bins=15)
    age_histogram = {
        "bins": [round(float(e), 1) for e in edges],
        "counts": [int(c) for c in counts],
    }

    gender_counts = df["gender"].map({1: "남성", 0: "여성"}).value_counts()

    comorbidity_cols = [c for c in COMORBIDITY_COLS if c in df.columns]
    comorbidity_distribution = {c: int(df[c].sum()) for c in comorbidity_cols}

    return {
        "available": True,
        "participant_count": len(df),
        "feature_count": len(df.columns) - 2,
        "class_count": int(df["covid_status"].nunique()),
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "age_histogram": age_histogram,
        "gender_distribution": {str(k): int(v) for k, v in gender_counts.items()},
        "comorbidity_distribution": comorbidity_distribution,
    }


@router.get("/split")
def dataset_split():
    train_count, test_count = ml_assets.load_train_test_counts()
    if train_count is None or test_count is None:
        return {"available": False}
    return {"available": True, "train_count": train_count, "test_count": test_count}
