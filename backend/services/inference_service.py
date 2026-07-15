import os
import sys
import tempfile

import numpy as np
import pandas as pd

import config

sys.path.insert(0, config.BASE_DIR)
from feature_extraction import extract_features_from_audio, AUDIO_TYPES  # noqa: E402

from services import ml_assets  # noqa: E402

class AssetsUnavailableError(Exception):
    pass


def _get_assets():
    assets = ml_assets.load_model_assets()
    if assets is None:
        raise AssetsUnavailableError("모델이 로드되지 않았습니다. 먼저 모델 학습을 실행하세요.")
    return assets


def _get_target_column() -> str:
    """현재 활성 모델 세트가 학습된 타깃 컬럼. 메타데이터가 없는(레거시) 경우
    기존 고정 파이프라인이 항상 covid_status로 학습했으므로 그걸 기본값으로 폴백."""
    metadata = ml_assets.load_model_metadata()
    if metadata:
        return metadata.get("target_column", "covid_status")
    return "covid_status"


def _predict_vector(assets, model_name: str, feature_row: dict):
    if model_name not in assets["models"]:
        raise ValueError(f"모델 '{model_name}'을(를) 찾을 수 없습니다.")

    feature_cols = assets["feature_columns"]
    row = [feature_row.get(col, 0) for col in feature_cols]
    X_new = np.array(row, dtype=float).reshape(1, -1)
    X_new = assets["scaler"].transform(X_new)

    model = assets["models"][model_name]
    le = assets["label_encoder"]
    pred = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0]
    pred_label = str(le.inverse_transform([pred])[0])

    probabilities = {str(cls): float(p) for cls, p in zip(le.classes_, proba)}
    return pred_label, probabilities


def predict_participant(model_name: str, participant_id: str):
    assets = _get_assets()
    df = ml_assets.load_features()
    if df is None:
        raise AssetsUnavailableError("특징 데이터(features.csv)가 없습니다.")

    matches = df[df["id"] == participant_id]
    if matches.empty:
        raise ValueError(f"참여자 '{participant_id}'를 찾을 수 없습니다.")

    row_data = matches.iloc[0].fillna(0)
    target_column = _get_target_column()
    actual_label = str(row_data.get(target_column, "unknown"))

    pred_label, probabilities = _predict_vector(assets, model_name, row_data.to_dict())

    info_cols = ["age", "gender", "diabetes", "asthma", "smoker", "ht", "fever"]
    participant_info = {c: float(row_data.get(c, 0)) for c in info_cols if c in row_data}

    return {
        "predicted_label": pred_label,
        "actual_label": actual_label,
        "correct": pred_label == actual_label,
        "probabilities": probabilities,
        "participant_info": participant_info,
    }


def predict_csv(model_name: str, input_df: pd.DataFrame):
    assets = _get_assets()
    input_df = input_df.fillna(0)

    target_column = _get_target_column()
    results = []
    correct_count = 0
    has_actual = target_column in input_df.columns
    prediction_distribution: dict[str, int] = {}

    for _, row in input_df.iterrows():
        pred_label, probabilities = _predict_vector(assets, model_name, row.to_dict())
        actual = str(row.get(target_column)) if has_actual else None
        match = (pred_label == actual) if has_actual else None
        if match:
            correct_count += 1
        prediction_distribution[pred_label] = prediction_distribution.get(pred_label, 0) + 1

        results.append({
            "id": str(row.get("id", len(results))),
            "predicted": pred_label,
            "actual": actual,
            "match": match,
            "probabilities": probabilities,
        })

    accuracy = (correct_count / len(results)) if has_actual and results else None

    return {
        "row_count": len(results),
        "accuracy": accuracy,
        "results": results,
        "prediction_distribution": prediction_distribution,
    }


def _downsample(y, target_points=1000):
    if len(y) <= target_points:
        return y.tolist()
    step = max(1, len(y) // target_points)
    return y[::step].tolist()


def predict_wav(model_name: str, files: dict, demographics: dict):
    import librosa

    assets = _get_assets()
    combined = {}
    waveforms = {}

    for audio_type, file_bytes in files.items():
        if audio_type not in AUDIO_TYPES:
            continue
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            feats = extract_features_from_audio(tmp_path)
            if feats:
                prefix = audio_type.replace("-", "_")
                for k, v in feats.items():
                    combined[f"{prefix}__{k}"] = v
            try:
                y, sr = librosa.load(tmp_path, sr=22050)
                waveforms[audio_type] = {"sr": sr, "samples": [round(float(v), 5) for v in _downsample(y)]}
            except Exception:
                pass
        finally:
            os.unlink(tmp_path)

    if not combined:
        raise ValueError("업로드된 음성에서 특징을 추출하지 못했습니다.")

    combined["age"] = demographics.get("age", 30)
    combined["gender"] = 1 if demographics.get("gender") == "male" else 0
    combined["diabetes"] = int(demographics.get("diabetes", False))
    combined["asthma"] = int(demographics.get("asthma", False))
    combined["smoker"] = int(demographics.get("smoker", False))
    combined["ht"] = int(demographics.get("ht", False))
    combined["fever"] = int(demographics.get("fever", False))

    pred_label, probabilities = _predict_vector(assets, model_name, combined)

    nonzero_features = {k: float(v) for k, v in combined.items() if v != 0}

    return {
        "predicted_label": str(pred_label),
        "probabilities": probabilities,
        "extracted_features_nonzero": nonzero_features,
        "waveforms": waveforms,
    }


def participant_ids():
    df = ml_assets.load_features()
    if df is None:
        return []
    return df["id"].tolist()
